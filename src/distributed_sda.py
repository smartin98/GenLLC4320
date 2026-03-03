import math
import torch
import torch.nn as nn
from typing import *
from torch import Size, Tensor
from tqdm import tqdm
from src.multidiffusion import *
from src.obs import downsample_btchw, temporal_mean_and_gaussian
from torch.cuda.amp import autocast

class eps_edm(nn.Module):
    r"""Converts denoising model trained in the EDM framework (Karras et al. 2022) to the epsilon used in SDA (Rozet & Louppe 2023), following the formula from appendix of Manshausen et al. 2024.

        Arguments:
            D: denoising neural network trained in EDM framework
            shape: The batch shape.
        """
    def __init__(
        self,
        D_small: nn.Module,
        D_large: nn.Module,
        sigma_divide: float,
        shape: Size,
        alpha: str = 'cos',
        eta: float = 1e-3,
    ):
        super().__init__()

        self.D_small = D_small
        self.D_large = D_large
        self.sigma_divide = sigma_divide
        self.shape = shape
        self.dims = tuple(range(-len(shape), 0))
        self.eta = eta

        if alpha == 'lin':
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == 'cos':
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == 'exp':
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError()

        self.register_buffer('device', torch.empty(()))

    def mu(self, t: Tensor) -> Tensor:
        return self.alpha(t)

    def sigma(self, t: Tensor) -> Tensor:
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()

    def forward(self, x: Tensor, t: Tensor, **kwargs) -> Tensor:
        
        B, T, C, H, W = x.shape
        t = t.reshape(t.shape + (1,) * len(self.shape))

        mu = self.mu(t)
        sigma = self.sigma(t)
        sigma_reshape = sigma.unsqueeze(0).repeat(B,T)
        if sigma/mu > self.sigma_divide:
            return (mu / sigma) * (x / mu - self.D_large(x / mu, sigma_reshape / mu, **kwargs))
        else:
            return (mu / sigma) * (x / mu - self.D_small(x / mu, sigma_reshape / mu, **kwargs))
    
class VPSDE(nn.Module):
    r"""Creates a noise scheduler for the variance preserving (VP) SDE.

    .. math::
        \mu(t) & = \alpha(t) \\
        \sigma(t)^2 & = 1 - \alpha(t)^2 + \eta^2

    Arguments:
        eps: A noise estimator :math:`\epsilon_\phi(x, t)`.
        shape: The event shape.
        alpha: The choice of :math:`\alpha(t)`.
        eta: A numerical stability term.
    """

    def __init__(
        self,
        eps: nn.Module,
        shape: Size,
        alpha: str = 'cos',
        eta: float = 1e-3,
    ):
        super().__init__()

        self.eps = eps
        self.shape = shape
        self.dims = tuple(range(-len(shape), 0))
        self.eta = eta

        if alpha == 'lin':
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == 'cos':
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == 'exp':
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError()

        self.register_buffer('device', torch.empty(()))

    def mu(self, t: Tensor) -> Tensor:
        return self.alpha(t)

    def sigma(self, t: Tensor) -> Tensor:
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()

    def forward(self, x: Tensor, t: Tensor, train: bool = False) -> Tensor:
        r"""Samples from the perturbation kernel :math:`p(x(t) | x)`."""

        t = t.reshape(t.shape + (1,) * len(self.shape))

        eps = torch.randn_like(x)
        x = self.mu(t) * x + self.sigma(t) * eps

        if train:
            return x, eps
        else:
            return x

    def sample(
            self,
            shape: Size = (),
            c: Tensor = None,
            steps: int = 64,
            corrections: int = 0,
            tau: float = 1.0,
            rank: int = 0,
            world_size: int = 1,
            **kwargs,
        ) -> Tensor:

        device = self.device.device
        
        x = torch.empty(shape + self.shape, device=device)

        if rank == 0:
            x.copy_(torch.randn_like(x))
        
        if world_size > 1:
            torch.distributed.broadcast(x, src=0)
    
        time = torch.linspace(1, 0, steps + 1).to(self.device)
        dt = 1 / steps

        iterator = tqdm(time[:-1], ncols=88, disable=(rank != 0))

        with torch.no_grad():
            for t in iterator:
                # Predictor
                with autocast(dtype=torch.float16):
                    r = self.mu(t - dt) / self.mu(t)
                    eps = self.eps(x, t, **kwargs)
                    x = r * x + (self.sigma(t - dt) - r * self.sigma(t)) * eps

                if float(t) > 0.5:
                    corrections_t = 10
                else:
                    corrections_t = corrections
        
                # Corrector
                for _ in range(corrections_t):
                    with autocast(dtype=torch.float16):
                        z = torch.zeros_like(x)
                        if rank == 0:
                            z.copy_(torch.randn_like(x))
                        if world_size > 1:
                            torch.distributed.broadcast(z, src=0)
        
                        eps = self.eps(x, t - dt, **kwargs)
                        if float(t) > 0.1:
                            delta = tau / (eps.square().mean(dim=self.dims, keepdim=True) + 1e-6)
                        else:
                            delta = 0.05 / (eps.square().mean(dim=self.dims, keepdim=True) + 1e-6)
                        x = x - (delta * eps + torch.sqrt(2 * delta) * z) * self.sigma(t - dt)

        return x.reshape(shape + self.shape)


class DistPatchedGaussianScore(nn.Module):
    r"""
    Score module for Gaussian inverse problems in a patched multi-diffusion setting,
    with optional patch-parallel distribution across GPUs.

    Returns: -sigma(t) * s(x(t), t | y)  (i.e. epsilon)
    """

    def __init__(
        self,
        y: Tensor,
        std: Union[float, Tensor],
        score_net: nn.Module,
        y_coarse: Optional[Tensor] = None,
        std_coarse: Optional[Union[float, Tensor]] = None,
        gamma: Union[float, Tensor] = 1e-2,
        alpha: str = "cos",
        eta: float = 1e-3,
        world_size: int = 1,
        rank: int = 0,
        t: int = 5,
        h: int = 256,
        w: int = 256,
        s_t: int = 1,
        s_h: int = 1,
        s_w: int = 1,
        batch_per_gpu: int = 1,
        coarse_sigmas: list = [None, None, None, None, None], # downsampling smoothing kernel size for low res SST/SSS/SSH
        coarse_trim: int = None, # trim this many pixels from edge of patch in coarse graining operation to avoid edge effects...
        
    ):
        super().__init__()

        # Persistent buffers
        self.register_buffer("y", y)
        self.register_buffer("std", torch.as_tensor(std))
        self.register_buffer("gamma", torch.as_tensor(gamma))

        if y_coarse is not None:
            self.include_coarse = True
            self.register_buffer("y_coarse", y_coarse)
        else:
            self.include_coarse = False
        if std_coarse is not None:
            self.register_buffer("std_coarse", torch.as_tensor(std_coarse))

        self.score_net = score_net
        self.eta = eta

        self.world_size = world_size
        self.rank = rank

        self.t = t
        self.h = h
        self.w = w
        self.s_t = s_t
        self.s_h = s_h
        self.s_w = s_w
        self.batch_per_gpu = batch_per_gpu
        self.coarse_sigmas = coarse_sigmas
        self.coarse_trim = coarse_trim

        # Noise schedule
        if alpha == "lin":
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == "cos":
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == "exp":
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError(f"Unknown alpha schedule: {alpha}")

        # Cached buffers (initialized lazily)
        self._eps_buf = None
        self.register_buffer(
            "_window",
            hanning_3d(t, h, w, s_t).unsqueeze(0).unsqueeze(2),
            persistent=False,
        )

    # ---------------------------------------------------------------------
    # Noise schedule
    # ---------------------------------------------------------------------

    def mu(self, t: Tensor) -> Tensor:
        return self.alpha(t).clamp_min(1e-5)

    def sigma(self, t: Tensor) -> Tensor:
        return (1 - self.alpha(t) ** 2 + self.eta**2).sqrt()

    # ---------------------------------------------------------------------
    # Distribution helpers
    # ---------------------------------------------------------------------

    def get_rank_range(self, total_patches):
        base = total_patches // self.world_size
        rem  = total_patches % self.world_size

        start = self.rank * base + min(self.rank, rem)
        end   = start + base + (1 if self.rank < rem else 0)
        return start, end

    # ---------------------------------------------------------------------
    # Core posterior score computation
    # ---------------------------------------------------------------------

    def batched_call(
        self,
        x: Tensor,
        t: Tensor,
        day_of_year: Tensor,
        second_of_day: Tensor,
        lon: Tensor,
        mask: Tensor,
        y_obs: Tensor,
        std_obs: Tensor,
        y_coarse = None,
        std_coarse = None,
        mask_coarse = None,
        condition=None,
        class_labels=None,
        force_fp32=False,
    ) -> Tensor:
        """
        x:       [B, t, C, h, w]
        mask:    boolean mask on x_ selecting observed entries
        y_obs:   observed values (already masked)
        std_obs: observation std (already masked)
        """

        mu = self.mu(t)
        sigma = self.sigma(t)

        # Enable gradients only where needed
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)

            eps = self.score_net(
                x,
                t,
                day_of_year = day_of_year,
                second_of_day = second_of_day,
                lon = lon,
                condition = condition,
                class_labels = class_labels,
                force_fp32 = force_fp32,
            )

            x_ = (x - sigma * eps) / mu
            # coarse grain sst to compare to low res SEVIRI data...
            x_comp = temporal_mean_and_gaussian(x_, n_t = 1, sigmas = [None, 3, None, None, None])

            # Likelihood (Gaussian)
            err = y_obs - x_comp[mask]
            var = std_obs**2 + self.gamma * (sigma / mu) ** 2

            if y_coarse is not None:
                x_coarse = temporal_mean_and_gaussian(x_, n_t = x.shape[1], sigmas = self.coarse_sigmas)[:, x.shape[1] // 2, :, :, :]
                #downsample_btchw(x_, self.coarse_bin, mode = 'mean', temporal_mode = 'mean', keep_resolution = True)[:,0,] # returns (B,C,H,W)
                x_coarse = x_coarse[mask_coarse] # select only downsampled channels...
                # Likelihood (Gaussian)
                err_coarse = y_coarse - x_coarse
                var_coarse = std_coarse ** 2 + 10 * self.gamma * (sigma / mu) ** 2

                err = torch.cat([err, err_coarse])
                var = torch.cat([var, var_coarse])

            log_p = -(err**2 / var).sum() * 0.5

        (s,) = torch.autograd.grad(log_p, x)

        return eps - sigma * s

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------

    def forward(
        self,
        x: Tensor,  # [B, T, C, H, W]
        t: Tensor,
        day_of_year: Tensor,
        second_of_day: Tensor,
        lon: Tensor,
        condition=None,
        class_labels=None,
        force_fp32=False,
    ) -> Tensor:

        B, T, C, H, W = x.shape

        # Patchify
        x_p = extract_3d_patches(
            x, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w
        )
        lon_p = extract_patches_from_2dspatial(
            lon, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w, T
        )
        doy_p = extract_time_patches(
            day_of_year, self.t, self.s_t,
            (H - self.h) // self.s_h + 1,
            (W - self.w) // self.s_w + 1,
        )
        sod_p = extract_time_patches(
            second_of_day, self.t, self.s_t,
            (H - self.h) // self.s_h + 1,
            (W - self.w) // self.s_w + 1,
        )

        y_p = extract_3d_patches(
            self.y.expand(B, -1, -1, -1, -1),
            self.t, self.h, self.w,
            self.s_t, self.s_h, self.s_w,
        )
        std_p = extract_3d_patches(
            self.std.expand(B, -1, -1, -1, -1),
            self.t, self.h, self.w,
            self.s_t, self.s_h, self.s_w,
        )

        if self.include_coarse:
            y_p_coarse = extract_3d_patches(
                self.y_coarse.expand(B, -1, -1, -1, -1),
                self.t, self.h, self.w,
                self.s_t, self.s_h, self.s_w,
            )
            std_p_coarse = extract_3d_patches(
                self.std_coarse.expand(B, -1, -1, -1, -1),
                self.t, self.h, self.w,
                self.s_t, self.s_h, self.s_w,
            )
        
        total_patches = x_p.shape[0]
        start, end = self.get_rank_range(total_patches)

        # Local slices
        x_l = x_p[start:end]
        lon_l = lon_p[start:end]
        doy_l = doy_p[start:end]
        sod_l = sod_p[start:end]
        y_l = y_p[start:end]
        std_l = std_p[start:end]
        if self.include_coarse:
            y_l_coarse = y_p_coarse[start:end]
            std_l_coarse = std_p_coarse[start:end]
        class_labels_l = class_labels[start:end]        

        # Process in micro-batches
        eps_chunks = []

        for i in range(0, x_l.shape[0], self.batch_per_gpu):
            x_b = x_l[i : i + self.batch_per_gpu]
            t_b = t.expand(x_b.shape[0])
            doy_b = doy_l[i : i + self.batch_per_gpu]
            sod_b = sod_l[i : i + self.batch_per_gpu]
            lon_b = lon_l[i : i + self.batch_per_gpu]

            y_b = y_l[i : i + self.batch_per_gpu]
            std_b = std_l[i : i + self.batch_per_gpu]
            if self.include_coarse:
                y_b_coarse = y_l_coarse[i : i + self.batch_per_gpu]
                std_b_coarse = std_l_coarse[i : i + self.batch_per_gpu]
                y_b_coarse = y_b_coarse[:,self.t // 2]
                std_b_coarse = std_b_coarse[:,self.t // 2]
                if self.coarse_trim is not None:
                    y_b_coarse[:,:,:self.coarse_trim, :] = 0
                    y_b_coarse[:,:,-self.coarse_trim:, :] = 0
                    y_b_coarse[:,:,:,:self.coarse_trim] = 0
                    y_b_coarse[:,:,:,-self.coarse_trim:] = 0

            class_labels_b = class_labels_l[i : i + self.batch_per_gpu]

            mask = y_b != 0

            if self.include_coarse:
                mask_coarse = y_b_coarse != 0
            
#            if not mask.any():
#                print('No obs in patch!')
#                eps_chunks.append(
#                    self.score_net(
#                        x_b + shifts, t_b, doy_b, sod_b, lon_b,
#                        condition, class_labels, force_fp32, shifts = -shifts
#                    ).detach()
#                )
#                continue

            if self.include_coarse:
                eps_b = self.batched_call(
                    x_b,
                    t_b,
                    day_of_year = doy_b,
                    second_of_day = sod_b,
                    lon = lon_b,
                    mask = mask,
                    y_obs = y_b[mask],
                    std_obs = std_b[mask],
                    y_coarse = y_b_coarse[mask_coarse],
                    std_coarse = std_b_coarse[mask_coarse],
                    mask_coarse = mask_coarse,
                    condition = condition,
                    class_labels = class_labels_b,
                    force_fp32 = force_fp32,
                ).detach()
            else:
                eps_b = self.batched_call(
                    x_b,
                    t_b,
                    day_of_year = doy_b,
                    second_of_day = sod_b,
                    lon = lon_b,
                    mask = mask,
                    y_obs = y_b[mask],
                    std_obs = std_b[mask],
                    condition = condition,
                    class_labels = class_labels_b,
                    force_fp32 = force_fp32,
                ).detach()

            eps_chunks.append(eps_b)

        # eps_local = torch.cat(eps_chunks, dim=0)

        # # -----------------------------------------------------------------
        # # Distributed gather (reuse buffer)
        # # -----------------------------------------------------------------

        # if self._eps_buf is None or self._eps_buf.shape[0] != total_patches:
        #     self._eps_buf = torch.zeros(
        #         (total_patches, *eps_local.shape[1:]),
        #         device=eps_local.device,
        #         dtype=eps_local.dtype,
        #     )

        # self._eps_buf.zero_()
        # self._eps_buf[start:end] = eps_local

        # if self.world_size > 1:
        #     torch.distributed.all_reduce(self._eps_buf, op=torch.distributed.ReduceOp.SUM)

        eps_local = torch.cat(eps_chunks, dim=0)   # (end-start, ...)

        if self._eps_buf is None or self._eps_buf.shape[0] != total_patches:
            self._eps_buf = torch.zeros(
                (total_patches, *eps_local.shape[1:]),
                device=eps_local.device,
                dtype=eps_local.dtype,
            )

        self._eps_buf.zero_()
        self._eps_buf[start:end] = eps_local

        if self.world_size > 1:
            torch.distributed.all_reduce(self._eps_buf, op=torch.distributed.ReduceOp.SUM)

        # -----------------------------------------------------------------
        # Distributed gather (no zero padding, uneven chunks supported)
        # -----------------------------------------------------------------
        
        # if self._eps_buf is None or self._eps_buf.shape[0] != total_patches:
        #     self._eps_buf = torch.empty(
        #         (total_patches, *eps_local.shape[1:]),
        #         device=eps_local.device,
        #         dtype=eps_local.dtype,
        #     )
        
        # if self.world_size > 1:
        #     # compute sizes + offsets (deterministic)
        #     sizes = []
        #     offsets = []
        #     for r in range(self.world_size):
        #         s, e = self.get_rank_range(total_patches)
        #         sizes.append(e - s)
        #         offsets.append(s)
        
        #     # gather variable-sized chunks
        #     gathered = [
        #         torch.empty(
        #             (sizes[r], *eps_local.shape[1:]),
        #             device=eps_local.device,
        #             dtype=eps_local.dtype,
        #         )
        #         for r in range(self.world_size)
        #     ]
        
        #     torch.distributed.all_gather(gathered, eps_local)
        
        #     # assemble into full buffer
        #     for r, g in enumerate(gathered):
        #         self._eps_buf[offsets[r]:offsets[r] + sizes[r]] = g
        # else:
        #     # single rank
        #     self._eps_buf[start:end] = eps_local

        eps = self._eps_buf

        # -----------------------------------------------------------------
        # Unpatchify with cached window
        # -----------------------------------------------------------------

        window = self._window.to(dtype=eps.dtype, device=eps.device)

        eps = fold_3d_patches(
            eps,
            window,
            B,
            C,
            T,
            H,
            W,
            self.t,
            self.h,
            self.w,
            self.s_t,
            self.s_h,
            self.s_w,
        )

        return eps
