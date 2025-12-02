from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import silu
import math

from src.embedding import LocalPatchPositionalEncoding, CalendarEmbedding

from physicsnemo.models.diffusion import (
    Conv2d,
    GroupNorm,
    Linear,
    PositionalEmbedding,
    AttentionOp,
)
from physicsnemo.models.meta import ModelMetaData
from physicsnemo.models.module import Module
from physicsnemo.models.diffusion import weight_init
import einops

@dataclass
class MetaData(ModelMetaData):
    name: str = "DhariwalUNet"
    # Optimization
    jit: bool = False
    cuda_graphs: bool = False
    amp_cpu: bool = False
    amp_gpu: bool = True
    torch_fx: bool = False
    # Data type
    bf16: bool = True
    # Inference
    onnx: bool = False
    # Physics informed
    func_torch: bool = False
    auto_grad: bool = False


class GroupNorm(torch.nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = torch.nn.functional.group_norm(
            x,
            num_groups=self.num_groups,
            weight=self.weight.to(x.dtype),
            bias=self.bias.to(x.dtype),
            eps=self.eps,
        )
        return x

class GroupNormVideo(torch.nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        B, T, _, _, _ = x.shape
        x = x.flatten(0,1)
        x = torch.nn.functional.group_norm(
            x,
            num_groups=self.num_groups,
            weight=self.weight.to(x.dtype),
            bias=self.bias.to(x.dtype),
            eps=self.eps,
        )
        return x.unflatten(0, (B, T))

class TemporalAttention(torch.nn.Module):
    def __init__(
        self, *, out_channels: int, seq_length: int, eps, num_heads: int
    ) -> None:
        super().__init__()
        self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
        self.qkv = torch.nn.Conv2d(
            in_channels=out_channels, out_channels=out_channels * 3, kernel_size=1
        )
        self.proj = torch.nn.Conv2d(
            in_channels=out_channels, out_channels=out_channels, kernel_size=1
        )
        torch.nn.init.normal_(self.proj.weight.data).mul_(1e-5)
        self.positional_embedding = torch.nn.Parameter(
            torch.empty(num_heads, 2 * seq_length)
        )
        torch.nn.init.normal_(self.positional_embedding.data).mul_(1e-5)
        self.num_heads = num_heads
        self.seq_length = seq_length

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        qkv = self.qkv(self.norm2(x))

        q, k, v = einops.rearrange(
            qkv, "b (n heads c) t x -> n (b x) heads t c", n=3, heads=self.num_heads
        )
        # q - q time dim
        # k - k time dim
        attn = torch.einsum("b h q c, b h k c -> b h q k", q, k / np.sqrt(k.shape[-1]))

        i = torch.arange(self.seq_length)
        pairwise_distance = i.unsqueeze(1) - i + self.seq_length - 1
        relative_embedding = self.positional_embedding[:, pairwise_distance]

        w = attn + relative_embedding
        w = w.softmax(-1)
        out = torch.einsum("bhqk,bhkc->b h c q", w, v)
        out = einops.rearrange(out, "(b x) h c t -> b (h c) t x", x=x.shape[-1])
        return self.proj(out).to(dtype)

# apply spatial convolution to video data by folding time into batch dim
class Conv2dVideo(torch.nn.Module):
    """
    A custom 2D convolutional layer implementation with support for up-sampling,
    down-sampling, and custom weight and bias initializations. The layer's weights
    and biases canbe initialized using custom initialization strategies like
    "kaiming_normal", and can be further scaled by factors `init_weight` and
    `init_bias`.

    Parameters
    ----------
    in_channels : int
        Number of channels in the input image.
    out_channels : int
        Number of channels produced by the convolution.
    kernel : int
        Size of the convolving kernel.
    bias : bool, optional
        The biases of the layer. If set to `None`, the layer will not learn an
        additive bias. By default True.
    up : bool, optional
        Whether to perform up-sampling. By default False.
    down : bool, optional
        Whether to perform down-sampling. By default False.
    resample_filter : List[int], optional
        Filter to be used for resampling. By default [1, 1].
    fused_resample : bool, optional
        If True, performs fused up-sampling and convolution or fused down-sampling
        and convolution. By default False.
    init_mode : str, optional (default="kaiming_normal")
        init_mode : str, optional (default="kaiming_normal")
        The mode/type of initialization to use for weights and biases. Supported modes
        are:
        - "xavier_uniform": Xavier (Glorot) uniform initialization.
        - "xavier_normal": Xavier (Glorot) normal initialization.
        - "kaiming_uniform": Kaiming (He) uniform initialization.
        - "kaiming_normal": Kaiming (He) normal initialization.
        By default "kaiming_normal".
    init_weight : float, optional
        A scaling factor to multiply with the initialized weights. By default 1.0.
    init_bias : float, optional
        A scaling factor to multiply with the initialized biases. By default 0.0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        bias: bool = True,
        up: bool = False,
        down: bool = False,
        resample_filter: List[int] = [1, 1],
        fused_resample: bool = False,
        init_mode: str = "kaiming_normal",
        init_weight: float = 1.0,
        init_bias: float = 0.0,
    ):
        if up and down:
            raise ValueError("Both 'up' and 'down' cannot be true at the same time.")

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample
        init_kwargs = dict(
            mode=init_mode,
            fan_in=in_channels * kernel * kernel,
            fan_out=out_channels * kernel * kernel,
        )
        self.weight = (
            torch.nn.Parameter(
                weight_init([out_channels, in_channels, kernel, kernel], **init_kwargs)
                * init_weight
            )
            if kernel
            else None
        )
        self.bias = (
            torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias)
            if kernel and bias
            else None
        )
        f = torch.as_tensor(resample_filter, dtype=torch.float32)
        f = f.ger(f).unsqueeze(0).unsqueeze(1) / f.sum().square()
        self.register_buffer("resample_filter", f if up or down else None)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.flatten(0, 1) # fold time into batches
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = (
            self.resample_filter.to(x.dtype)
            if self.resample_filter is not None
            else None
        )
        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0

        if self.fused_resample and self.up and w is not None:
            x = torch.nn.functional.conv_transpose2d(
                x,
                f.mul(4).tile([self.in_channels, 1, 1, 1]),
                groups=self.in_channels,
                stride=2,
                padding=max(f_pad - w_pad, 0),
            )
            x = torch.nn.functional.conv2d(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = torch.nn.functional.conv2d(x, w, padding=w_pad + f_pad)
            x = torch.nn.functional.conv2d(
                x,
                f.tile([self.out_channels, 1, 1, 1]),
                groups=self.out_channels,
                stride=2,
            )
        else:
            if self.up:
                x = torch.nn.functional.conv_transpose2d(
                    x,
                    f.mul(4).tile([self.in_channels, 1, 1, 1]),
                    groups=self.in_channels,
                    stride=2,
                    padding=f_pad,
                )
            if self.down:
                x = torch.nn.functional.conv2d(
                    x,
                    f.tile([self.in_channels, 1, 1, 1]),
                    groups=self.in_channels,
                    stride=2,
                    padding=f_pad,
                )
            if w is not None:
                x = torch.nn.functional.conv2d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1))
        
        return x.unflatten(0, (B, T)) # unfold time from batches

class UNetBlockVideo(torch.nn.Module):
    """
    Unified U-Net block with optional up/downsampling and self-attention. Represents
    the union of all features employed by the DDPM++, NCSN++, and ADM architectures.

    Parameters:
    -----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    emb_channels : int
        Number of embedding channels.
    up : bool, optional
        If True, applies upsampling in the forward pass. By default False.
    down : bool, optional
        If True, applies downsampling in the forward pass. By default False.
    attention : bool, optional
        If True, enables the self-attention mechanism in the block. By default False.
    num_heads : int, optional
        Number of attention heads. If None, defaults to `out_channels // 64`.
    channels_per_head : int, optional
        Number of channels per attention head. By default 64.
    dropout : float, optional
        Dropout probability. By default 0.0.
    skip_scale : float, optional
        Scale factor applied to skip connections. By default 1.0.
    eps : float, optional
        Epsilon value used for normalization layers. By default 1e-5.
    resample_filter : List[int], optional
        Filter for resampling layers. By default [1, 1].
    resample_proj : bool, optional
        If True, resampling projection is enabled. By default False.
    adaptive_scale : bool, optional
        If True, uses adaptive scaling in the forward pass. By default True.
    init : dict, optional
        Initialization parameters for convolutional and linear layers.
    init_zero : dict, optional
        Initialization parameters with zero weights for certain layers. By default
        {'init_weight': 0}.
    init_attn : dict, optional
        Initialization parameters specific to attention mechanism layers.
        Defaults to 'init' if not provided.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_channels: int,
        up: bool = False,
        down: bool = False,
        attention: bool = False,
        num_heads: int = None,
        channels_per_head: int = 64,
        dropout: float = 0.0,
        skip_scale: float = 1.0,
        eps: float = 1e-5,
        resample_filter: List[int] = [1, 1],
        resample_proj: bool = False,
        adaptive_scale: bool = True,
        init: Dict[str, Any] = dict(),
        init_zero: Dict[str, Any] = dict(init_weight=0),
        init_attn: Any = None,
        temporal_attention = False,
        time_length = 1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = (
            0
            if not attention
            else num_heads
            if num_heads is not None
            else out_channels // channels_per_head
        )
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale
        self.temporal_attention = temporal_attention
        self.time_length = time_length
        self.channels_per_head = channels_per_head

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel=3,
            up=up,
            down=down,
            resample_filter=resample_filter,
            **init,
        )
        self.affine = Linear(
            in_features=emb_channels,
            out_features=out_channels * (2 if adaptive_scale else 1),
            **init_zero, # changed to zero init Oct 21 '25
        )
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv2d(
            in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero
        )

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel=kernel,
                up=up,
                down=down,
                resample_filter=resample_filter,
                **init,
            )

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv2d(
                in_channels=out_channels,
                out_channels=out_channels * 3,
                kernel=1,
                **(init_attn if init_attn is not None else init),
            )
            self.proj = Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel=1,
                **init_zero,
            )
        if self.temporal_attention:
            self.TimeAttention = TemporalAttention(out_channels = out_channels, 
                                                   seq_length = self.time_length, 
                                                   num_heads = out_channels // self.channels_per_head, 
                                                   eps = eps)

    def forward(self, x, emb):
        torch.cuda.nvtx.range_push("UNetBlock")
        B, T, C, H, W = x.shape
        x = x.flatten(0, 1) # fold time into batches
        emb = emb.flatten(0, 1)
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        if self.adaptive_scale:
            scale, shift = params.chunk(chunks=2, dim=1)
            x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = silu(self.norm1(x.add_(params)))

        x = self.conv1(
            torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        )
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = (
                self.qkv(self.norm2(x))
                .reshape(
                    x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1
                )
                .unbind(2)
            )
            w = AttentionOp.apply(q, k)
            a = torch.einsum("nqk,nck->ncq", w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale

        x = x.unflatten(0, (B, T)) # unfold time from batches

        if self.temporal_attention:
            x = x.flatten(-2, -1).permute(0, 2, 1, 3) # flatten space dim and swap t and c [b, c, t, h*w]
            x = self.TimeAttention(x) # apply temporal attention
            x = x.permute(0, 2, 1, 3).unflatten(-1, (H, W)) # return to [b,t,c,h,w]
        
        torch.cuda.nvtx.range_pop()
        return x

class DhariwalUNetVideo(Module):
    """
    Reimplementation of the ADM architecture, a U-Net variant, with optional
    self-attention.

    This model supports conditional and unconditional setups, as well as several
    options for various internal architectural choices such as encoder and decoder
    type, embedding type, etc., making it flexible and adaptable to different tasks
    and configurations.

    Parameters
    -----------
    img_resolution : int
        The resolution of the input/output image.
    in_channels : int
        Number of channels in the input image.
    out_channels : int
        Number of channels in the output image.
    label_dim : int, optional
        Number of class labels; 0 indicates an unconditional model. By default 0.
    augment_dim : int, optional
        Dimensionality of augmentation labels; 0 means no augmentation. By default 0.
    model_channels : int, optional
        Base multiplier for the number of channels across the network, by default 192.
    channel_mult : List[int], optional
        Per-resolution multipliers for the number of channels. By default [1,2,3,4].
    channel_mult_emb : int, optional
        Multiplier for the dimensionality of the embedding vector. By default 4.
    num_blocks : int, optional
        Number of residual blocks per resolution. By default 3.
    attn_resolutions : List[int], optional
        Resolutions at which self-attention layers are applied. By default [32, 16, 8].
    dropout : float, optional
        Dropout probability applied to intermediate activations. By default 0.10.
    label_dropout : float, optional
       Dropout probability of class labels for classifier-free guidance. By default 0.0.

    Reference
    ----------
    Reference: Dhariwal, P. and Nichol, A., 2021. Diffusion models beat gans on image
    synthesis. Advances in neural information processing systems, 34, pp.8780-8794.

    Note
    -----
    Equivalent to the original implementation by Dhariwal and Nichol, available at
    https://github.com/openai/guided-diffusion

    Example
    --------
    >>> model = DhariwalUNet(img_resolution=16, in_channels=2, out_channels=2)
    >>> noise_labels = torch.randn([1])
    >>> class_labels = torch.randint(0, 1, (1, 1))
    >>> input_image = torch.ones([1, 2, 16, 16])
    >>> output_image = model(input_image, noise_labels, class_labels)
    """

    def __init__(
        self,
        img_resolution: int,
        in_channels: int,
        out_channels: int,
        label_dim: int = 0,
        augment_dim: int = 0,
        model_channels: int = 192,
        channel_mult: List[int] = [1, 2, 3, 4],
        channel_mult_emb: int = 4,
        num_blocks: int = 3,
        attn_resolutions: List[int] = [32, 16, 8],
        temporal_attn_resolutions: List[int] = [32, 16, 8],
        dropout: float = 0.10,
        label_dropout: float = 0.0,
        time_length = 1,
        add_positional_encoding = False,
        pos_enc_freq_bands = 6,
        add_calendar_embedding = False,
        calendar_embed_channels = 6, # final calendar embed channels will be 4x this value!
    ):
        super().__init__(meta=MetaData())
        self.label_dropout = label_dropout
        emb_channels = model_channels * channel_mult_emb
        init = dict(
            init_mode="kaiming_uniform",
            init_weight=np.sqrt(1 / 3),
            init_bias=np.sqrt(1 / 3),
        )
        init_zero = dict(init_mode="kaiming_uniform", init_weight=0, init_bias=0)
        block_kwargs = dict(
            emb_channels=emb_channels,
            channels_per_head=64,
            dropout=dropout,
            init=init,
            init_zero=init_zero,
            time_length = time_length
        )

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=model_channels)

        c_in_first_block = in_channels


        if add_positional_encoding:
            self.position_encoding = LocalPatchPositionalEncoding(num_bands = pos_enc_freq_bands)(
                H = img_resolution, 
                W = img_resolution
            )
            c_in_first_block += pos_enc_freq_bands * 4 + 2
        else:
            self.position_encoding = None

        if add_calendar_embedding:
            self.calendar_embedding = CalendarEmbedding(embed_channels = calendar_embed_channels)
            c_in_first_block += calendar_embed_channels * 4
        else:
            self.calendar_embedding = None
            
        
        self.map_augment = (
            Linear(
                in_features=augment_dim,
                out_features=model_channels,
                bias=False,
                **init_zero,
            )
            if augment_dim
            else None
        )
        self.map_layer0 = Linear(
            in_features=model_channels, out_features=emb_channels, **init
        )
        self.map_layer1 = Linear(
            in_features=emb_channels, out_features=emb_channels, **init
        )
        self.map_label = (
            Linear(
                in_features=label_dim,
                out_features=emb_channels,
                bias=False,
                init_mode="kaiming_normal",
                init_weight=np.sqrt(label_dim),
            )
            if label_dim
            else None
        )

        self.time_length = time_length

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            if level == 0:
                cin = c_in_first_block
                cout = model_channels * mult
                self.enc[f"{res}x{res}_conv"] = Conv2dVideo(
                    in_channels=cin, out_channels=cout, kernel=3, **init
                )
            else:
                self.enc[f"{res}x{res}_down"] = UNetBlockVideo(
                    in_channels=cout, out_channels=cout, down=True, **block_kwargs
                )
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                self.enc[f"{res}x{res}_block{idx}"] = UNetBlockVideo(
                    in_channels=cin,
                    out_channels=cout,
                    attention=(res in attn_resolutions),
                    temporal_attention=(res in temporal_attn_resolutions),
                    **block_kwargs,
                )
        skips = [block.out_channels for block in self.enc.values()]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f"{res}x{res}_in0"] = UNetBlockVideo(
                    in_channels=cout, out_channels=cout, attention=True, temporal_attention = True, **block_kwargs
                )
                self.dec[f"{res}x{res}_in1"] = UNetBlockVideo(
                    in_channels=cout, out_channels=cout, **block_kwargs
                )
            else:
                self.dec[f"{res}x{res}_up"] = UNetBlockVideo(
                    in_channels=cout, out_channels=cout, up=True, **block_kwargs
                )
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                self.dec[f"{res}x{res}_block{idx}"] = UNetBlockVideo(
                    in_channels=cin,
                    out_channels=cout,
                    attention=(res in attn_resolutions),
                    temporal_attention=(res in temporal_attn_resolutions),
                    **block_kwargs,
                )
        self.out_norm = GroupNormVideo(num_channels=cout)
        self.out_conv = Conv2dVideo(
            in_channels=cout, out_channels=out_channels, kernel=3, **init_zero
        )

    def forward(self, x, noise_labels, class_labels, day_of_year, second_of_day, lon, augment_labels=None):
        
        # Mapping.

        if self.position_encoding is not None:
            if self.position_encoding.device != x.device:
                self.position_encoding = self.position_encoding.to(x.device)
                

        B, T, _, _, _ = x.shape
        noise_labels = noise_labels.flatten(0, 1) # fold time into batches for embedding
        if self.map_label is not None:
            class_labels = class_labels.flatten(0, 1)
        if self.map_augment is not None:
            augment_labels = augment_labels.flatten(0, 1)
        emb = self.map_noise(noise_labels)
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = self.map_layer1(emb)
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (
                    torch.rand([B * T, 1], device=x.device) >= self.label_dropout
                ).to(tmp.dtype)
            emb = emb + self.map_label(tmp)
        emb = silu(emb)

        emb = emb.unflatten(0, (B, T)) # unfold time from batch dim

        

        # Encoder.
        skips = []

        if self.position_encoding is not None:
            x = torch.cat([x, self.position_encoding.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)], dim=2)

        if self.calendar_embedding is not None:
            cal_emb = self.calendar_embedding(day_of_year, second_of_day, lon)
            x = torch.cat([x, cal_emb], dim = 2)

        for block in self.enc.values():
            x = block(x, emb) if isinstance(block, UNetBlockVideo) else block(x)
            skips.append(x)

        # Decoder.
        for block in self.dec.values():
            if x.shape[2] != block.in_channels:
                x = torch.cat([x, skips.pop()], dim=2)
            x = block(x, emb)
        x = self.out_conv(silu(self.out_norm(x)))
        return x





# class DiTBlock(torch.nn.Module):
#     """A lightweight DiT-style transformer block with FiLM conditioning.

#     Applies LayerNorm -> MHA -> residual -> MLP with optional FiLM applied
#     to token embeddings using a noise embedding.
#     """

#     def __init__(self, dim, num_heads, mlp_ratio=4, emb_channels=256, dropout=0.0):
#         super().__init__()
#         self.norm1 = torch.nn.LayerNorm(dim)
#         self.attn = torch.nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
#         self.norm2 = torch.nn.LayerNorm(dim)
#         hidden = int(dim * mlp_ratio)
#         self.mlp = torch.nn.Sequential(
#             torch.nn.Linear(dim, hidden),
#             torch.nn.GELU(),
#             torch.nn.Linear(hidden, dim),
#         )
#         # FiLM projection: map conditioning embedding to scale and shift for tokens
#         self.film = torch.nn.Linear(emb_channels, dim * 2)

#     def forward(self, x, cond):
#         # x: [B, N, D], cond: [B, emb_channels]
#         # For FP16 / AMP safety, compute in float32 then cast back to original dtype
#         dtype = x.dtype
#         x = x.float()
#         B, N, D = x.shape
#         # FiLM parameters (computed in float)
#         if cond is not None:
#             p = self.film(cond.float())  # [B, 2D]
#             p = p.unsqueeze(1)  # [B,1,2D]


def load_image_weights_into_video(
    image_ckpt_path: str,
    video_model: torch.nn.Module,
    coverage_threshold: float = 0.9,
    temporal_substrs: List[str] = ("Temporal", "TimeAttention", "temporal"),
    dump_mapping_path: str = None,
) -> Dict[str, Any]:
    """Robustly load an image-model checkpoint and copy matching tensors into
    the `video_model`.

    Behaviour:
    - Tries multiple loading strategies (torch.load with and without
      `weights_only`, pickle.load, tar inspection) to support legacy archives.
    - Normalises common state-dict container keys (`state_dict`, `model_state_dict`, ...).
    - Matches by exact key (with common prefix stripping) and by suffix when
      appropriate. Chooses the longest / most specific candidate when
      ambiguous.
    - Computes a coverage metric measured as the fraction of *elements* (tensor
      numel) copied for all non-temporal parameters. This allows you to verify
      that the spatial backbone (~100M params) was copied.
    - Optionally dumps a small mapping summary to `dump_mapping_path` for audit.

    Returns a dict with keys: `copied_map` (ckpt_key -> model_key),
    `coverage` (float), `copied_elements`, `total_target_elements`,
    `missing_model_keys`, `unmatched_ckpt_keys`, `ambiguous`.
    """
    # 1) Load checkpoint with several fallbacks
    ckpt = None
    try:
        ckpt = torch.load(image_ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        try:
            ckpt = torch.load(image_ckpt_path, map_location="cpu")
        except Exception:
            ckpt = None
    except Exception:
        ckpt = None

    if ckpt is None or not isinstance(ckpt, dict):
        try:
            import pickle

            with open(image_ckpt_path, "rb") as f:
                ckpt = pickle.load(f)
        except Exception:
            ckpt = None

    if ckpt is None or not isinstance(ckpt, dict):
        try:
            import tarfile, tempfile, os

            if tarfile.is_tarfile(image_ckpt_path):
                with tarfile.open(image_ckpt_path, "r") as tar:
                    members = tar.getmembers()
                    candidates = [
                        m for m in members if ("state" in m.name or m.name.endswith(".pt") or m.name.endswith(".pth") or m.name.endswith(".pkl"))
                    ]
                    for m in candidates:
                        try:
                            tmpdir = tempfile.mkdtemp()
                            tar.extract(m, path=tmpdir)
                            candidate_path = os.path.join(tmpdir, m.name)
                            try:
                                ckpt = torch.load(candidate_path, map_location="cpu", weights_only=False)
                            except TypeError:
                                ckpt = torch.load(candidate_path, map_location="cpu")
                            if isinstance(ckpt, dict):
                                break
                        except Exception:
                            ckpt = None
        except Exception:
            ckpt = None

    if ckpt is None:
        raise RuntimeError(f"Unable to load checkpoint from {image_ckpt_path}; tried torch.load/pickle/tar fallbacks")

    # Extract state-dict from common container keys
    sd = None
    if isinstance(ckpt, dict):
        for candidate in ("state_dict", "model_state_dict", "state_dict_ema", "net", "model"):
            if candidate in ckpt and isinstance(ckpt[candidate], dict):
                sd = ckpt[candidate]
                break
        if sd is None:
            # If the dict looks like a state_dict (all tensor values), use it
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sd = ckpt
            else:
                # last resort: search for the largest dict-valued entry
                dict_items = {k: v for k, v in ckpt.items() if isinstance(v, dict)}
                if dict_items:
                    # choose the largest dict by number of tensor entries
                    sd = max(dict_items.values(), key=lambda d: sum(1 for vv in d.values() if isinstance(vv, torch.Tensor)))
    else:
        sd = ckpt

    if sd is None:
        raise RuntimeError(f"Could not find a tensor-mapped state_dict inside checkpoint {image_ckpt_path}")

    model_sd = video_model.state_dict()

    # Compute target element count: all model params except temporal ones
    def is_temporal_name(n: str) -> bool:
        return any(s in n for s in temporal_substrs)

    total_target_elements = 0
    for mk, mt in model_sd.items():
        if not is_temporal_name(mk):
            total_target_elements += mt.numel()

    # Prepare suffix index for fuzzy matching
    suffix_index = {}
    for mk in model_sd.keys():
        parts = mk.split(".")
        for l in range(1, min(6, len(parts) + 1)):
            suffix = ".".join(parts[-l:])
            suffix_index.setdefault(suffix, []).append(mk)

    copied_map = {}
    ambiguous = []
    unmatched_ckpt_keys = []
    copied_elements = 0

    def try_variants(key: str):
        variants = [key]
        if key.startswith("module."):
            variants.append(key[len("module."):])
        for p in ("model.", "net.", "backbone.", "unet."):
            if key.startswith(p):
                variants.append(key[len(p):])
        return variants

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        placed = False
        for cand in try_variants(k):
            if cand in model_sd and v.shape == model_sd[cand].shape:
                model_sd[cand].copy_(v)
                copied_map[k] = cand
                copied_elements += v.numel()
                placed = True
                break
        if placed:
            continue

        # suffix matching
        parts = k.split(".")
        candidates = []
        for l in range(len(parts), 0, -1):
            suffix = ".".join(parts[-l:])
            for mk in suffix_index.get(suffix, []):
                if model_sd[mk].shape == v.shape:
                    candidates.append(mk)
            if candidates:
                break

        if len(candidates) == 1:
            mk = candidates[0]
            model_sd[mk].copy_(v)
            copied_map[k] = mk
            copied_elements += v.numel()
            placed = True
        elif len(candidates) > 1:
            mk = max(candidates, key=lambda x: len(x))
            model_sd[mk].copy_(v)
            copied_map[k] = mk
            copied_elements += v.numel()
            ambiguous.append((k, candidates))
            placed = True
        else:
            unmatched_ckpt_keys.append(k)

    # Load into model (non-strict) to ensure buffers updated
    video_model.load_state_dict(model_sd)

    coverage = float(copied_elements) / float(total_target_elements) if total_target_elements > 0 else 0.0

    result = {
        "copied_map": copied_map,
        "coverage": coverage,
        "copied_elements": copied_elements,
        "total_target_elements": total_target_elements,
        "missing_model_keys": [],
        "unmatched_ckpt_keys": unmatched_ckpt_keys,
        "ambiguous": ambiguous,
    }

    print(result)

    # Optionally write a small mapping summary for auditing
    if dump_mapping_path is not None:
        try:
            import json

            short_map = {k: v for k, v in list(copied_map.items())[:200]}
            with open(dump_mapping_path, "w") as f:
                json.dump(
                    {
                        "coverage": coverage,
                        "copied_elements": copied_elements,
                        "total_target_elements": total_target_elements,
                        "copied_map_sample": short_map,
                        "ambiguous": ambiguous[:50],
                        "unmatched_ckpt_keys_sample": unmatched_ckpt_keys[:200],
                    },
                    f,
                    indent=2,
                )
        except Exception:
            pass

    return result


def freeze_backbone_blacklist_unfreeze_temporal(model: torch.nn.Module, temporal_substrs: List[str] = ("Temporal", "TimeAttention", "temporal")) -> None:
    """Blacklist-style freeze: set all parameters `requires_grad=False`, then
    unfreeze only those whose parameter name contains any of the strings in
    `temporal_substrs`.

    Use this after a successful copy from an image checkpoint so that only
    temporal-attention layers remain trainable.
    """
    for name, p in model.named_parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if any(s in name for s in temporal_substrs):
            p.requires_grad = True


def unfreeze_all(model: torch.nn.Module) -> None:
    """Unfreeze all parameters in `model` (set requires_grad=True)."""
    for _, p in model.named_parameters():
        p.requires_grad = True


def unfreeze_all(model: torch.nn.Module) -> None:
    """Unfreeze all parameters in `model` (set requires_grad=True)."""
    for _, p in model.named_parameters():
        p.requires_grad = True

#             scale, shift = p.chunk(2, dim=-1)
#         else:
#             scale = shift = None

#         # Attention block
#         y = self.norm1(x)
#         if scale is not None:
#             y = y * (1.0 + scale) + shift
#         y_attn, _ = self.attn(y, y, y)
#         x = x + y_attn

#         # MLP block
#         x = x + self.mlp(self.norm2(x))
#         return x.to(dtype)


# class DiTVideoModel(Module):
#     """DiT-based video model with FiLM conditioning on noise embedding.

#     Interface matches `DhariwalUNetVideo`: forward(x, noise_labels, class_labels,
#     day_of_year, second_of_day, lon, augment_labels=None)

#     Implementation notes:
#     - Time is treated as additional channels (frames concatenated in channel dim).
#     - Noise embeddings are averaged across time and used to FiLM-condition transformer
#       blocks via per-block linear projections.
#     - Uses patchify + transformer encoder blocks and a ConvTranspose2d decoder
#       to return to original spatial resolution and per-frame channels.
#     """

#     def __init__(
#         self,
#         img_resolution: int,
#         in_channels: int,
#         out_channels: int,
#         label_dim: int = 0,
#         augment_dim: int = 0,
#         dropout: float = 0.10,
#         label_dropout: float = 0.0,
#         time_length = 1,
#         add_positional_encoding = False,
#         pos_enc_freq_bands = 6,
#         add_calendar_embedding = False,
#         calendar_embed_channels = 6,
#         # DiT-specific
#         patch_size: int = 2,
#         embed_dim: int = 512,
#         depth: int = 6,
#         num_heads: int = 8,
#         mlp_ratio: int = 4,
#         # conditioning dimension (idiomatic for DiT)
#         cond_dim: int = 512,
#     ):
#         super().__init__(meta=MetaData())
#         self.label_dropout = label_dropout
#         # Use explicit conditioning dimension rather than UNet-derived emb size
#         emb_channels = cond_dim

#         # Keep similar mapping layers as DhariwalUNetVideo
#         init = dict(
#             init_mode="kaiming_uniform",
#             init_weight=np.sqrt(1 / 3),
#             init_bias=np.sqrt(1 / 3),
#         )
#         init_zero = dict(init_mode="kaiming_uniform", init_weight=0, init_bias=0)

#         self.map_noise = PositionalEmbedding(num_channels=emb_channels)
#         self.map_layer0 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
#         self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
#         self.map_label = (
#             Linear(
#                 in_features=label_dim,
#                 out_features=emb_channels,
#                 bias=False,
#                 init_mode="kaiming_normal",
#                 init_weight=np.sqrt(label_dim) if label_dim else 0.0,
#             )
#             if label_dim
#             else None
#         )

#         self.time_length = time_length

#         # positional / calendar embeddings handled similarly to UNet
#         c_in_first_block = in_channels
#         if add_positional_encoding:
#             self.position_encoding = LocalPatchPositionalEncoding(num_bands = pos_enc_freq_bands)(
#                 H = img_resolution,
#                 W = img_resolution,
#             )
#             c_in_first_block += pos_enc_freq_bands * 4 + 2
#         else:
#             self.position_encoding = None

#         if add_calendar_embedding:
#             self.calendar_embedding = CalendarEmbedding(embed_channels = calendar_embed_channels)
#             c_in_first_block += calendar_embed_channels * 4
#         else:
#             self.calendar_embedding = None

#         self.map_augment = (
#             Linear(
#                 in_features=augment_dim,
#                 out_features=emb_channels,
#                 bias=False,
#                 **init_zero,
#             )
#             if augment_dim
#             else None
#         )

#         # DiT backbone: patchify + transformer
#         # merged input channels will be time concatenated into channels
#         merged_in_ch = c_in_first_block * time_length
#         # patch embedding
#         self.patch_size = patch_size
#         self.patch_embed = torch.nn.Conv2d(merged_in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
#         num_patches = (img_resolution // patch_size) ** 2
#         self.pos_embed = torch.nn.Parameter(torch.zeros(1, num_patches, embed_dim))

#         # Transformer blocks with FiLM conditioning
#         blocks = []
#         for _ in range(depth):
#             blocks.append(DiTBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, emb_channels=emb_channels, dropout=dropout))
#         self.blocks = torch.nn.ModuleList(blocks)

#         # Decoder: project tokens back to image via ConvTranspose2d
#         self.decoder = torch.nn.ConvTranspose2d(embed_dim, out_channels * time_length, kernel_size=patch_size, stride=patch_size)

#     def forward(self, x, noise_labels, class_labels, day_of_year, second_of_day, lon, augment_labels=None):
#         # x: [B, T, C, H, W]
#         B, T, C, H, W = x.shape

#         # Mapping embeddings (same style as DhariwalUNetVideo)
#         noise_labels = noise_labels.flatten(0, 1)
#         if self.map_label is not None:
#             class_labels = class_labels.flatten(0, 1)
#         if self.map_augment is not None and augment_labels is not None:
#             augment_labels = augment_labels.flatten(0, 1)
#         emb = self.map_noise(noise_labels)
#         if self.map_augment is not None and augment_labels is not None:
#             emb = emb + self.map_augment(augment_labels)
#         emb = silu(self.map_layer0(emb))
#         emb = self.map_layer1(emb)
#         if self.map_label is not None:
#             tmp = class_labels
#             if self.training and self.label_dropout:
#                 tmp = tmp * (
#                     torch.rand([B * T, 1], device=x.device) >= self.label_dropout
#                 ).to(tmp.dtype)
#             emb = emb + self.map_label(tmp)
#         emb = silu(emb)
#         emb = emb.unflatten(0, (B, T))

#         # optionally add position and calendar embeddings as extra channels per-frame
#         if self.position_encoding is not None:
#             if self.position_encoding.device != x.device:
#                 self.position_encoding = self.position_encoding.to(x.device)
#             x = torch.cat([x, self.position_encoding.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)], dim=2)
#         if self.calendar_embedding is not None:
#             cal_emb = self.calendar_embedding(day_of_year, second_of_day, lon)
#             x = torch.cat([x, cal_emb], dim=2)

#         # Merge time into channels
#         x = x.permute(0, 2, 1, 3, 4).reshape(B, -1, H, W)

#         # Patch embedding
#         tokens = self.patch_embed(x)  # [B, D, H', W']
#         D, Hp, Wp = tokens.shape[1:]
#         N = Hp * Wp
#         tokens = tokens.flatten(2).transpose(1, 2)  # [B, N, D]
#         tokens = tokens + self.pos_embed

#         # conditioning: average embedding across time
#         cond = emb.mean(dim=1) if emb is not None else None  # [B, emb_channels]

#         # Transformer blocks with FiLM
#         for blk in self.blocks:
#             tokens = blk(tokens, cond)

#         # Unpatch
#         tokens = tokens.transpose(1, 2).reshape(B, D, Hp, Wp)
#         out = self.decoder(tokens)  # [B, out_ch * T, H, W]
#         out = out.reshape(B, self.time_length, -1, H, W)
#         return out

# class SpatioTemporalPatchEmbed(nn.Module):
#     """
#     Extracts spatio-temporal patches:
#     [B, T, C, H, W] -> [B, N_tokens, D]
#     using (t_patch, patch_size, patch_size) Conv3d projection.
#     Returns tokens and the (Tp, Hp, Wp) shape info.
#     """
#     def __init__(self, in_ch, embed_dim, t_patch=1, patch_size=2):
#         super().__init__()
#         assert isinstance(t_patch, int) and isinstance(patch_size, int)
#         self.t_patch = t_patch
#         self.patch_size = patch_size
#         # Conv3d expects input [B, C, T, H, W]
#         self.proj = nn.Conv3d(
#             in_ch,
#             embed_dim,
#             kernel_size=(t_patch, patch_size, patch_size),
#             stride=(t_patch, patch_size, patch_size),
#             bias=True,
#         )

#     def forward(self, x):
#         # x: [B, T, C, H, W]
#         B, T, C, H, W = x.shape
#         assert T % self.t_patch == 0, f"T ({T}) must be divisible by t_patch ({self.t_patch})"
#         # convert to [B, C, T, H, W]
#         x = x.permute(0, 2, 1, 3, 4)
#         y = self.proj(x)  # [B, D, Tp, Hp, Wp]
#         D, Tp, Hp, Wp = y.shape[1:]
#         tokens = y.flatten(2).transpose(1, 2)  # [B, N, D] with N = Tp * Hp * Wp
#         return tokens, (Tp, Hp, Wp)


# class RotaryPositionalEncoding:
#     """
#     Simple rotary positional encoding applicator.
#     Applies RoPE to the first `rot_dim` dims of the embedding.
#     This implementation approximates the usual Q/K rotation by rotating
#     token features directly before producing queries/keys via the MHA.
#     It's simple and usually effective for ViT-style blocks.
#     """
#     def __init__(self, rot_dim):
#         # rot_dim should be even and <= embed dim
#         assert rot_dim % 2 == 0, "rot_dim must be even"
#         self.rot_dim = rot_dim

#     def apply(self, x):
#         # x: [B, N, D]
#         if self.rot_dim == 0:
#             return x
#         B, N, D = x.shape
#         device = x.device
#         d = self.rot_dim // 2
#         # inverse frequencies
#         inv_freq = 1.0 / (10000 ** (torch.arange(0, d, device=device).float() / d))
#         positions = torch.arange(N, device=device).float()  # [N]
#         freqs = torch.einsum("n,d->nd", positions, inv_freq)  # [N, d]
#         sin = freqs.sin()[None, :, :]  # [1, N, d]
#         cos = freqs.cos()[None, :, :]  # [1, N, d]

#         x_rot = x[..., : self.rot_dim]  # [B, N, rot_dim]
#         x_pass = x[..., self.rot_dim :]  # [B, N, D-rot_dim]

#         x1 = x_rot[..., :d]
#         x2 = x_rot[..., d:]
#         # apply rotation per standard RoPE formula:
#         x_rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
#         return torch.cat([x_rotated, x_pass], dim=-1)


# class DiTBlock(nn.Module):
#     """Transformer block with LayerNorm -> MHA -> residual -> MLP and FiLM conditioning.
#     Uses rotary positional encoding applied to tokens before attention.
#     """
#     def __init__(self, dim, num_heads, mlp_ratio=4, emb_channels=256, dropout=0.0, rotary_fraction=0.5):
#         super().__init__()
#         self.dim = dim
#         self.norm1 = nn.LayerNorm(dim)
#         self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
#         self.norm2 = nn.LayerNorm(dim)
#         hidden = int(dim * mlp_ratio)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, hidden),
#             nn.GELU(),
#             nn.Linear(hidden, dim),
#         )
#         # FiLM projection: map conditioning embedding to scale and shift for tokens
#         self.film = nn.Linear(emb_channels, dim * 2)
#         # Rotary: choose rot_dim as fraction of dim (rounded to nearest even)
#         rot_dim = int(dim * rotary_fraction)
#         if rot_dim % 2 == 1:
#             rot_dim -= 1
#         rot_dim = max(0, min(rot_dim, dim))
#         self.rotary = RotaryPositionalEncoding(rot_dim)

#     def forward(self, x, cond):
#         # x: [B, N, D], cond: [B, emb_channels]
#         dtype = x.dtype
#         x = x.float()
#         B, N, D = x.shape

#         # FiLM params (float)
#         if cond is not None:
#             p = self.film(cond.float())  # [B, 2D]
#             p = p.unsqueeze(1)  # [B, 1, 2D]
#             scale, shift = p.chunk(2, dim=-1)
#         else:
#             scale = shift = None

#         # Normalise, apply RoPE, optional FiLM, then attention
#         y = self.norm1(x)
#         y = self.rotary.apply(y)
#         if scale is not None:
#             y = y * (1.0 + scale) + shift

#         y_attn, _ = self.attn(y, y, y)
#         x = x + y_attn

#         # MLP block with residual
#         x = x + self.mlp(self.norm2(x))
#         return x.to(dtype)


# class DiTVideoModel(Module):
#     """
#     DiT-based video model updated to:
#     - use SpatioTemporalPatchEmbed (Conv3d) for proper time handling
#     - use Rotary positional encodings inside blocks (no learned pos_embed)
#     - decode by collapsing temporal patch dimension into channels,
#       then using a ConvTranspose2d decoder as before.
#     """
#     def __init__(
#         self,
#         img_resolution: int,
#         in_channels: int,
#         out_channels: int,
#         label_dim: int = 0,
#         augment_dim: int = 0,
#         dropout: float = 0.10,
#         label_dropout: float = 0.0,
#         time_length = 1,
#         add_positional_encoding = False,
#         pos_enc_freq_bands = 6,
#         add_calendar_embedding = False,
#         calendar_embed_channels = 6,
#         # DiT-specific
#         patch_size: int = 2,
#         embed_dim: int = 512,
#         depth: int = 6,
#         num_heads: int = 8,
#         mlp_ratio: int = 4,
#         # conditioning dimension (idiomatic for DiT)
#         cond_dim: int = 512,
#         # temporal patch size (how many frames per temporal patch)
#         t_patch: int = 1,
#         rotary_fraction: float = 0.5,
#     ):
#         super().__init__(meta=MetaData())
#         self.label_dropout = label_dropout
#         emb_channels = cond_dim

#         # Keep similar mapping layers as DhariwalUNetVideo
#         init = dict(
#             init_mode="kaiming_uniform",
#             init_weight=np.sqrt(1 / 3),
#             init_bias=np.sqrt(1 / 3),
#         )
#         init_zero = dict(init_mode="kaiming_uniform", init_weight=0, init_bias=0)

#         self.map_noise = PositionalEmbedding(num_channels=emb_channels)
#         self.map_layer0 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
#         self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
#         self.map_label = (
#             Linear(
#                 in_features=label_dim,
#                 out_features=emb_channels,
#                 bias=False,
#                 init_mode="kaiming_normal",
#                 init_weight=np.sqrt(label_dim) if label_dim else 0.0,
#             )
#             if label_dim
#             else None
#         )

#         self.time_length = time_length

#         # positional / calendar embeddings handled similarly to UNet (these are per-frame extra channels)
#         c_in_first_block = in_channels
#         if add_positional_encoding:
#             self.position_encoding = LocalPatchPositionalEncoding(num_bands = pos_enc_freq_bands)(
#                 H = img_resolution,
#                 W = img_resolution,
#             )
#             c_in_first_block += pos_enc_freq_bands * 4 + 2
#         else:
#             self.position_encoding = None

#         if add_calendar_embedding:
#             self.calendar_embedding = CalendarEmbedding(embed_channels = calendar_embed_channels)
#             c_in_first_block += calendar_embed_channels * 4
#         else:
#             self.calendar_embedding = None

#         self.map_augment = (
#             Linear(
#                 in_features=augment_dim,
#                 out_features=emb_channels,
#                 bias=False,
#                 **init_zero,
#             )
#             if augment_dim
#             else None
#         )

#         # -------------------------
#         # Spatio-temporal patch embedding
#         # -------------------------
#         self.patch_size = patch_size
#         self.t_patch = t_patch
#         # IMPORTANT: the SpatioTemporalPatchEmbed expects per-frame channel count
#         # (i.e., c_in_first_block, not multiplied by time)
#         self.patch_embed = SpatioTemporalPatchEmbed(
#             in_ch=c_in_first_block,
#             embed_dim=embed_dim,
#             t_patch=self.t_patch,
#             patch_size=self.patch_size,
#         )

#         # We'll keep no learned global pos_embed because we use RoPE inside blocks.
#         self.pos_embed = None

#         # Transformer blocks with FiLM conditioning (pass rotary_fraction so blocks know rot_dim)
#         blocks = []
#         for _ in range(depth):
#             blocks.append(
#                 DiTBlock(
#                     dim=embed_dim,
#                     num_heads=num_heads,
#                     mlp_ratio=mlp_ratio,
#                     emb_channels=emb_channels,
#                     dropout=dropout,
#                     rotary_fraction=rotary_fraction,
#                 )
#             )
#         self.blocks = nn.ModuleList(blocks)

#         # Decoder: project tokens back to image via ConvTranspose2d
#         # After transformer, tokens -> [B, D, Tp, Hp, Wp], we collapse Tp into channels -> [B, D*Tp, Hp, Wp]
#         # So decoder in_channels = embed_dim * Tp (Tp depends on input T and t_patch at runtime)
#         # We'll create a small conv that will be re-instantiated at forward if Tp differs; for simplicity
#         # create a ConvTranspose2d expecting the worst-case Tp = time_length (when t_patch=1).
#         # This keeps the API consistent with your previous decoder which outputs out_channels * time_length channels.
#         self.decoder = nn.ConvTranspose2d(embed_dim * max(1, time_length // self.t_patch), out_channels * time_length, kernel_size=patch_size, stride=patch_size)

#     def forward(self, x, noise_labels, class_labels, day_of_year, second_of_day, lon, augment_labels=None):
#         # x: [B, T, C, H, W]
#         B, T, C, H, W = x.shape
#         assert T == self.time_length, f"Input T={T} must equal model.time_length={self.time_length}"
#         assert T % self.t_patch == 0, f"T ({T}) must be divisible by t_patch ({self.t_patch})"

#         # Mapping embeddings (same style as DhariwalUNetVideo)
#         noise_labels = noise_labels.flatten(0, 1)
#         if self.map_label is not None:
#             class_labels = class_labels.flatten(0, 1)
#         if self.map_augment is not None and augment_labels is not None:
#             augment_labels = augment_labels.flatten(0, 1)
#         emb = self.map_noise(noise_labels)
#         if self.map_augment is not None and augment_labels is not None:
#             emb = emb + self.map_augment(augment_labels)
#         emb = silu(self.map_layer0(emb))
#         emb = self.map_layer1(emb)
#         if self.map_label is not None:
#             tmp = class_labels
#             if self.training and self.label_dropout:
#                 tmp = tmp * (
#                     torch.rand([B * T, 1], device=x.device) >= self.label_dropout
#                 ).to(tmp.dtype)
#             emb = emb + self.map_label(tmp)
#         emb = silu(emb)
#         emb = emb.unflatten(0, (B, T))  # -> [B, T, emb_channels]

#         # optionally add position and calendar embeddings as extra channels per-frame
#         if self.position_encoding is not None:
#             if self.position_encoding.device != x.device:
#                 self.position_encoding = self.position_encoding.to(x.device)
#             x = torch.cat([x, self.position_encoding.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)], dim=2)
#         if self.calendar_embedding is not None:
#             cal_emb = self.calendar_embedding(day_of_year, second_of_day, lon)
#             x = torch.cat([x, cal_emb], dim=2)

#         # -------------------------
#         # Spatio-temporal patching -> tokens
#         # -------------------------
#         tokens, (Tp, Hp, Wp) = self.patch_embed(x)  # tokens: [B, N, D] where N = Tp * Hp * Wp

#         # conditioning: average embedding across time (you can replace this with a different
#         # conditioning strategy, e.g., per-frame conditioning tokens if desired)
#         cond = emb.mean(dim=1) if emb is not None else None  # [B, emb_channels]

#         # Transformer blocks with FiLM (RoPE applied inside each block)
#         for blk in self.blocks:
#             tokens = blk(tokens, cond)

#         # -------------------------
#         # Unpatch / decode
#         # -------------------------
#         D = tokens.shape[-1]
#         # tokens -> [B, D, Tp, Hp, Wp]
#         tokens = tokens.transpose(1, 2).reshape(B, D, Tp, Hp, Wp)

#         # collapse temporal patch dim (Tp) into channels so we can use a 2D decoder
#         # tokens2d shape -> [B, D * Tp, Hp, Wp]
#         tokens2d = tokens.permute(0, 1, 3, 4, 2).reshape(B, D * Tp, Hp, Wp)

#         # If decoder was constructed with a fixed temporal factor that doesn't match current Tp,
#         # recreate it on-the-fly (keeps user-facing API simple). This only happens if time_length or t_patch
#         # used at init didn't match runtime values.
#         expected_in_ch = self.decoder.in_channels
#         if expected_in_ch != D * Tp:
#             # Preserve existing decoder weight shapes as best-effort initializer if shapes allow
#             out_ch = self.decoder.out_channels
#             k = self.decoder.kernel_size
#             s = self.decoder.stride
#             self.decoder = nn.ConvTranspose2d(D * Tp, out_ch, kernel_size=k, stride=s)

#         out = self.decoder(tokens2d)  # [B, out_ch * T, H, W]
#         # reshape to [B, T, out_channels, H, W]
#         out = out.reshape(B, self.time_length, -1, H, W)
#         return out

class SpatioTemporalPatchEmbed(nn.Module):
    """
    Extracts spatio-temporal patches:
    [B, T, C, H, W] -> [B, N_tokens, D]
    using (t_patch, patch_size, patch_size) Conv3d projection.
    Returns tokens and the (Tp, Hp, Wp) shape info.
    """
    def __init__(self, in_ch, embed_dim, t_patch=1, patch_size=2):
        super().__init__()
        assert isinstance(t_patch, int) and isinstance(patch_size, int)
        self.t_patch = t_patch
        self.patch_size = patch_size
        # Conv3d expects input [B, C, T, H, W]
        self.proj = nn.Conv3d(
            in_ch,
            embed_dim,
            kernel_size=(t_patch, patch_size, patch_size),
            stride=(t_patch, patch_size, patch_size),
            bias=True,
        )

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        assert T % self.t_patch == 0, f"T ({T}) must be divisible by t_patch ({self.t_patch})"
        # convert to [B, C, T, H, W]
        x = x.permute(0, 2, 1, 3, 4)
        y = self.proj(x)  # [B, D, Tp, Hp, Wp]
        D, Tp, Hp, Wp = y.shape[1:]
        tokens = y.flatten(2).transpose(1, 2)  # [B, N, D] with N = Tp * Hp * Wp
        return tokens, (Tp, Hp, Wp)


class RotaryPositionalEncoding3D:
    """
    3D Rotary positional encoding for spatiotemporal data.
    Applies RoPE using proper 3D coordinates (t, h, w) for each token.
    """
    def __init__(self, rot_dim):
        # rot_dim should be divisible by 6 (2 dims per axis * 3 axes)
        assert rot_dim % 6 == 0, "rot_dim must be divisible by 6 for 3D RoPE"
        self.rot_dim = rot_dim
        self.dims_per_axis = rot_dim // 6  # Each axis gets this many frequency pairs

    def apply(self, x, shape_3d):
        # x: [B, N, D], shape_3d: (Tp, Hp, Wp)
        if self.rot_dim == 0:
            return x
        B, N, D = x.shape
        Tp, Hp, Wp = shape_3d
        assert N == Tp * Hp * Wp, "Token count must match 3D shape"
        
        device = x.device
        d = self.dims_per_axis
        
        # Create 3D position grid
        t_pos = torch.arange(Tp, device=device).float()
        h_pos = torch.arange(Hp, device=device).float()
        w_pos = torch.arange(Wp, device=device).float()
        
        # Inverse frequencies for each axis
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d, device=device).float() / d))
        
        # Generate frequencies for each axis
        t_freqs = torch.einsum("t,d->td", t_pos, inv_freq)  # [Tp, d]
        h_freqs = torch.einsum("h,d->hd", h_pos, inv_freq)  # [Hp, d]
        w_freqs = torch.einsum("w,d->wd", w_pos, inv_freq)  # [Wp, d]
        
        # Create meshgrid and flatten to match token order
        t_grid = t_freqs[:, None, None, :].expand(Tp, Hp, Wp, d).reshape(N, d)
        h_grid = h_freqs[None, :, None, :].expand(Tp, Hp, Wp, d).reshape(N, d)
        w_grid = w_freqs[None, None, :, :].expand(Tp, Hp, Wp, d).reshape(N, d)
        
        # Concatenate all frequencies: [N, 3*d]
        freqs = torch.cat([t_grid, h_grid, w_grid], dim=-1)  # [N, rot_dim//2]
        
        # Compute sin/cos
        sin = freqs.sin()[None, :, :]  # [1, N, rot_dim//2]
        cos = freqs.cos()[None, :, :]  # [1, N, rot_dim//2]
        
        # Split input into rotary and pass-through parts
        x_rot = x[..., :self.rot_dim]  # [B, N, rot_dim]
        x_pass = x[..., self.rot_dim:]  # [B, N, D-rot_dim]
        
        # Split rotary part into pairs
        x1 = x_rot[..., ::2]  # Even indices
        x2 = x_rot[..., 1::2]  # Odd indices
        
        # Apply rotation
        x_rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1).flatten(-2)
        
        return torch.cat([x_rotated, x_pass], dim=-1)


class DiTBlock(nn.Module):
    """Transformer block with LayerNorm -> FiLM -> RoPE -> MHA -> residual -> MLP.
    Uses 3D rotary positional encoding that respects spatiotemporal structure.
    Uses FlashAttention for memory efficiency.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4, emb_channels=256, dropout=0.0, rotary_fraction=0.5):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.norm1 = nn.LayerNorm(dim)
        
        # Replace nn.MultiheadAttention with manual Q, K, V projections for FlashAttention
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_out = nn.Linear(dim, dim, bias=True)
        
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        # FiLM projection: map conditioning embedding to scale and shift for tokens
        self.film = nn.Linear(emb_channels, dim * 2)
        
        # Rotary: choose rot_dim as fraction of dim (must be divisible by 6 for 3D)
        rot_dim = int(dim * rotary_fraction)
        rot_dim = (rot_dim // 6) * 6  # Round down to nearest multiple of 6
        rot_dim = max(0, min(rot_dim, dim))
        self.rotary = RotaryPositionalEncoding3D(rot_dim)

    def forward(self, x, cond, shape_3d):
        # x: [B, N, D], cond: [B, N, emb_channels], shape_3d: (Tp, Hp, Wp)
        dtype = x.dtype
        x = x.float()
        B, N, D = x.shape

        # Normalize first
        y = self.norm1(x)
        
        # Apply FiLM conditioning BEFORE RoPE
        if cond is not None:
            # cond is now [B, N, emb_channels], so we process per-token
            p = self.film(cond.float())  # [B, N, 2D]
            scale, shift = p.chunk(2, dim=-1)  # Each [B, N, D]
            y = y * (1.0 + scale) + shift
        
        # Apply 3D RoPE with proper spatial positions
        y = self.rotary.apply(y, shape_3d)
        
        # FlashAttention path
        # Generate Q, K, V
        qkv = self.qkv(y)  # [B, N, 3*D]
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # Each [B, N, num_heads, head_dim]
        
        # Try to use FlashAttention if available, otherwise fall back to manual attention
        try:
            import torch.nn.functional as F
            # Use scaled_dot_product_attention (PyTorch 2.0+, uses FlashAttention when available)
            # Need shape [B, num_heads, N, head_dim]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            
            y_attn = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
            # Back to [B, N, num_heads, head_dim]
            y_attn = y_attn.transpose(1, 2)
        except (ImportError, AttributeError):
            # Fallback to manual attention (less memory efficient)
            print('Warning, falling back to manual attention rather than flash attention...')
            attn = torch.einsum('bnhd,bmhd->bnmh', q, k) / (self.head_dim ** 0.5)
            attn = torch.softmax(attn, dim=2)
            y_attn = torch.einsum('bnmh,bmhd->bnhd', attn, v)
        
        # Reshape and project output
        y_attn = y_attn.reshape(B, N, D)
        y_attn = self.attn_out(y_attn)
        
        x = x + y_attn

        # MLP block with residual
        x = x + self.mlp(self.norm2(x))
        return x.to(dtype)


class DiTVideoModel(Module):
    """
    DiT-based video model updated to:
    - use SpatioTemporalPatchEmbed (Conv3d) for proper time handling
    - use 3D Rotary positional encodings that respect spatiotemporal structure
    - use per-token temporal conditioning (not averaged)
    - decode by collapsing temporal patch dimension into channels,
      then using a ConvTranspose2d decoder as before.
    """
    def __init__(
        self,
        img_resolution: int,
        in_channels: int,
        out_channels: int,
        label_dim: int = 0,
        augment_dim: int = 0,
        dropout: float = 0.10,
        label_dropout: float = 0.0,
        time_length = 1,
        add_positional_encoding = False,
        pos_enc_freq_bands = 6,
        add_calendar_embedding = False,
        calendar_embed_channels = 6,
        # DiT-specific
        patch_size: int = 2,
        embed_dim: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        # conditioning dimension (idiomatic for DiT)
        cond_dim: int = 512,
        # temporal patch size (how many frames per temporal patch)
        t_patch: int = 1,
        rotary_fraction: float = 0.5,
    ):
        super().__init__(meta=MetaData())
        self.label_dropout = label_dropout
        emb_channels = cond_dim

        # Keep similar mapping layers as DhariwalUNetVideo
        init = dict(
            init_mode="kaiming_uniform",
            init_weight=np.sqrt(1 / 3),
            init_bias=np.sqrt(1 / 3),
        )
        init_zero = dict(init_mode="kaiming_uniform", init_weight=0, init_bias=0)

        self.map_noise = PositionalEmbedding(num_channels=emb_channels)
        self.map_layer0 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
        self.map_label = (
            Linear(
                in_features=label_dim,
                out_features=emb_channels,
                bias=False,
                init_mode="kaiming_normal",
                init_weight=np.sqrt(label_dim) if label_dim else 0.0,
            )
            if label_dim
            else None
        )

        self.time_length = time_length

        # positional / calendar embeddings handled similarly to UNet (these are per-frame extra channels)
        c_in_first_block = in_channels
        if add_positional_encoding:
            self.position_encoding = LocalPatchPositionalEncoding(num_bands = pos_enc_freq_bands)(
                H = img_resolution,
                W = img_resolution,
            )
            c_in_first_block += pos_enc_freq_bands * 4 + 2
        else:
            self.position_encoding = None

        if add_calendar_embedding:
            self.calendar_embedding = CalendarEmbedding(embed_channels = calendar_embed_channels)
            c_in_first_block += calendar_embed_channels * 4
        else:
            self.calendar_embedding = None

        self.map_augment = (
            Linear(
                in_features=augment_dim,
                out_features=emb_channels,
                bias=False,
                **init_zero,
            )
            if augment_dim
            else None
        )

        # -------------------------
        # Spatio-temporal patch embedding
        # -------------------------
        self.patch_size = patch_size
        self.t_patch = t_patch
        self.patch_embed = SpatioTemporalPatchEmbed(
            in_ch=c_in_first_block,
            embed_dim=embed_dim,
            t_patch=self.t_patch,
            patch_size=self.patch_size,
        )

        # Project per-frame conditioning to per-token conditioning
        # This maps from per-frame embeddings to per-temporal-patch embeddings
        self.cond_proj = nn.Linear(emb_channels, emb_channels)

        # Transformer blocks with per-token FiLM conditioning and 3D RoPE
        blocks = []
        for _ in range(depth):
            blocks.append(
                DiTBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    emb_channels=emb_channels,
                    dropout=dropout,
                    rotary_fraction=rotary_fraction,
                )
            )
        self.blocks = nn.ModuleList(blocks)

        # Decoder: proper 3D decoder that respects temporal structure
        # First: project from embed_dim back to a reasonable channel count
        self.decoder_proj = nn.Linear(embed_dim, embed_dim)
        
        # 3D ConvTranspose to unpatch spatiotemporally
        # This properly upsamples in all 3 dimensions
        self.decoder_conv3d = nn.ConvTranspose3d(
            embed_dim,
            out_channels,
            kernel_size=(t_patch, patch_size, patch_size),
            stride=(t_patch, patch_size, patch_size),
            bias=True
        )
        
        # Optional: add a refinement conv to smooth outputs
        self.decoder_refine = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        )

    def forward(self, x, noise_labels, class_labels, day_of_year, second_of_day, lon, augment_labels=None):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        assert T == self.time_length, f"Input T={T} must equal model.time_length={self.time_length}"
        assert T % self.t_patch == 0, f"T ({T}) must be divisible by t_patch ({self.t_patch})"

        # Mapping embeddings (same style as DhariwalUNetVideo)
        noise_labels = noise_labels.flatten(0, 1)
        if self.map_label is not None:
            class_labels = class_labels.flatten(0, 1)
        if self.map_augment is not None and augment_labels is not None:
            augment_labels = augment_labels.flatten(0, 1)
        emb = self.map_noise(noise_labels)
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = self.map_layer1(emb)
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (
                    torch.rand([B * T, 1], device=x.device) >= self.label_dropout
                ).to(tmp.dtype)
            emb = emb + self.map_label(tmp)
        emb = silu(emb)
        emb = emb.unflatten(0, (B, T))  # -> [B, T, emb_channels]

        # optionally add position and calendar embeddings as extra channels per-frame
        if self.position_encoding is not None:
            if self.position_encoding.device != x.device:
                self.position_encoding = self.position_encoding.to(x.device)
            x = torch.cat([x, self.position_encoding.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1, -1)], dim=2)
        if self.calendar_embedding is not None:
            cal_emb = self.calendar_embedding(day_of_year, second_of_day, lon)
            x = torch.cat([x, cal_emb], dim=2)

        # -------------------------
        # Spatio-temporal patching -> tokens
        # -------------------------
        tokens, (Tp, Hp, Wp) = self.patch_embed(x)  # tokens: [B, N, D] where N = Tp * Hp * Wp

        # -------------------------
        # Per-token conditioning (no averaging!)
        # -------------------------
        # emb is [B, T, emb_channels], we need [B, N, emb_channels] where N = Tp * Hp * Wp
        # Each temporal patch corresponds to t_patch frames
        # We'll pool/average embeddings within each temporal patch, then broadcast spatially
        
        # Reshape emb to [B, Tp, t_patch, emb_channels] and average over t_patch
        emb_reshaped = emb.reshape(B, Tp, self.t_patch, -1)
        emb_per_tpatch = emb_reshaped.mean(dim=2)  # [B, Tp, emb_channels]
        
        # Now broadcast spatially: each spatial location (h, w) gets the same temporal conditioning
        # Expand to [B, Tp, Hp, Wp, emb_channels] then flatten to [B, N, emb_channels]
        cond = emb_per_tpatch[:, :, None, None, :].expand(B, Tp, Hp, Wp, -1)
        cond = cond.reshape(B, Tp * Hp * Wp, -1)  # [B, N, emb_channels]
        cond = self.cond_proj(cond)  # Project conditioning

        # -------------------------
        # Transformer blocks with per-token FiLM and 3D RoPE
        # -------------------------
        for blk in self.blocks:
            tokens = blk(tokens, cond, (Tp, Hp, Wp))

        # -------------------------
        # Unpatch / decode with proper 3D operations
        # -------------------------
        D = tokens.shape[-1]
        # tokens -> [B, D, Tp, Hp, Wp]
        tokens = tokens.transpose(1, 2).reshape(B, D, Tp, Hp, Wp)
        
        # Project features
        # Reshape for linear: [B, D, Tp, Hp, Wp] -> [B, Tp, Hp, Wp, D]
        tokens = tokens.permute(0, 2, 3, 4, 1)
        tokens = self.decoder_proj(tokens)
        # Back to [B, D, Tp, Hp, Wp]
        tokens = tokens.permute(0, 4, 1, 2, 3)
        
        # 3D transpose conv: unpatches in all dimensions at once
        # Input: [B, D, Tp, Hp, Wp] -> Output: [B, out_channels, T, H, W]
        out = self.decoder_conv3d(tokens)
        
        # Optional refinement
        out = self.decoder_refine(out)
        
        # Permute to expected output format [B, T, C, H, W]
        out = out.permute(0, 2, 1, 3, 4)
        return out