import torch
import torch.nn as nn
import math

class LocalPatchPositionalEncoding(nn.Module):
    """
    Local patch relative positional encoding.

    Produces a tensor of shape (C_pe, H, W) that can be concatenated to
    an input patch tensor of shape (B, C_in, H, W).

    Args:
        num_bands: number of log-spaced frequency bands per coord (K).
                   total fourier channels per coord = 2 * num_bands (sin+cos).
        max_freq: maximum frequency (in cycles per unit patch). Typical: 2**(K-1).
        include_linear: if True, include raw normalized x,y channels (2 channels).
        learnable: if True, apply a small MLP to the final per-pixel embedding.
        mlp_hidden: hidden dim for the MLP if learnable is True.
        dtype: default dtype for precomputation (torch.float32 recommended).
    """

    def __init__(
        self,
        num_bands: int = 6,
        max_freq: float = None,
        include_linear: bool = True,
        learnable: bool = False,
        mlp_hidden: int = None,
        dtype=torch.float32,
    ):
        super().__init__()
        self.num_bands = int(num_bands)
        self.include_linear = bool(include_linear)
        self.learnable = bool(learnable)
        self.dtype = dtype

        # default max_freq: highest frequency = 2^(num_bands-1) cycles per patch
        if max_freq is None:
            max_freq = 2.0 ** (self.num_bands - 1)
        self.max_freq = float(max_freq)

        self.per_coord_freqs = torch.logspace(
            start=0.0, end=math.log2(self.max_freq), steps=self.num_bands, base=2.0
        )

        # if learnable, a tiny MLP applied per-pixel (shared weights)
        if self.learnable:
            in_dim = 2 * self.num_bands * 2  # sin+cos for x and y
            if self.include_linear:
                in_dim += 2
            hidden = mlp_hidden or max(64, in_dim * 2)
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, in_dim),
            )

    def forward(self, H: int, W: int, device=None, dtype=None) -> torch.Tensor:
        """
        Returns positional encoding tensor of shape (C_pe, H, W).
        C_pe = 2*num_bands*2 (+2 if include_linear)
        """
        if device is None:
            device = next(self.parameters()).device if any(p.requires_grad for p in self.parameters()) else torch.device("cpu")
        dtype = dtype or self.dtype

        pe = _build_grid_pe(H, W, self.per_coord_freqs, self.include_linear, device, dtype)

        # pe currently shape (H, W, C) -> convert to (C, H, W)
        pe = pe.permute(2, 0, 1).contiguous()

        if self.learnable:
            # apply MLP per pixel: flatten spatial dims, apply linear, reshape back
            C, Hc, Wc = pe.shape
            flat = pe.view(C, -1).permute(1, 0)  # (H*W, C)
            out = self.mlp(flat)  # (H*W, C)
            out = out.permute(1, 0).view(C, Hc, Wc)
            pe = out

        return pe

def _build_grid_pe(H: int, W: int, freqs: torch.Tensor, include_linear: bool, device, dtype) -> torch.Tensor:
    """
    Build and cache a grid positional encoding.
    freqs: 1D tensor of frequencies (cycles per patch unit), length K.
    Returns (H, W, C)
    """
    # coords in [-1, 1]
    y = torch.linspace(-1.0, 1.0, steps=H, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, steps=W, device=device, dtype=dtype)

    # shape (H, 1) and (1, W)
    yv = y.view(H, 1)
    xv = x.view(1, W)

    # expand to grids (H, W)
    grid_x = xv.expand(H, W)  # x varies along W
    grid_y = yv.expand(H, W)  # y varies along H

    K = freqs.numel()
    # ensure freqs on device/dtype
    freqs = freqs.to(device=device, dtype=dtype)

    # compute outer products: (H, W, K)
    # multiply coordinates (range [-1,1]) by 2*pi*freq to get radians
    # frequency is cycles per patch (0..max_freq); angular = 2*pi*freq*coord
    ang_x = grid_x.unsqueeze(-1) * (2.0 * math.pi * freqs.view(1, 1, K))
    ang_y = grid_y.unsqueeze(-1) * (2.0 * math.pi * freqs.view(1, 1, K))

    sin_x = torch.sin(ang_x)
    cos_x = torch.cos(ang_x)
    sin_y = torch.sin(ang_y)
    cos_y = torch.cos(ang_y)

    # concat along last dim: [cos_x, sin_x, cos_y, sin_y] -> (H, W, 4K)
    pe_parts = [cos_x, sin_x, cos_y, sin_y]
    pe = torch.cat(pe_parts, dim=-1)

    if include_linear:
        # raw normalized coords as extra 2 channels
        lin = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
        pe = torch.cat([pe, lin], dim=-1)

    return pe  # (H, W, C)


# adapted from cbottle to take 2D grid input rather than healpix
class FrequencyEmbedding(torch.nn.Module):
    """Periodic Embedding.

    Useful for inputs defined on the circle [0, 2pi)
    """

    def __init__(self, num_channels):
        super().__init__()
        self.register_buffer(
            "freqs", torch.arange(1, num_channels + 1), persistent=False
        )

    def forward(self, x):
        freqs = self.freqs[None, :, None, None, None]
        x = x[:, None, :, :,:]
        x = x * (2 * math.pi * freqs).to(x.dtype)
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class CalendarEmbedding(torch.nn.Module):
    """Time embedding assuming 365.25 day years

    Args:
        day_of_year: (n, t)
        second_of_day: (n, t)
    Returns:
        (n, embed_channels * 4, t, x)

    """

    def __init__(self, embed_channels: int):
        super().__init__()
        self.embed_channels = embed_channels
        self.embed_second = FrequencyEmbedding(embed_channels)
        self.embed_day = FrequencyEmbedding(embed_channels)
        self.out_channels = embed_channels * 4

    def forward(self, day_of_year, second_of_day, lon):
        if second_of_day.shape != day_of_year.shape:
            raise ValueError()

        local_time = (
            second_of_day[:, :, None, None] + lon[:, None, :, :] * 86400 / 360
        ) % 86400


        # print(local_time.shape)
        # daily embedding (diurnal cycle)
        a = self.embed_second(local_time / 86400)  # (N, 2C, T, Y, X)

        # yearly embedding (seasonal cycle)
        doy = day_of_year[:, :, None, None]
        b = self.embed_day((doy / 365.25) % 1)     # (N, 2C, T, Y, X)
        b = b.expand(-1, -1, -1, lon.shape[-2], lon.shape[-1])  # (N, 2C, T, Y, X)

        # concatenate along channel dimension
        return torch.cat([a, b], dim=1).permute(0, 2, 1, 3, 4)          # (N, T, 4C, Y, X)