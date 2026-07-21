import math
import torch
import torch.nn as nn
from typing import *
from torch import Size, Tensor
from tqdm import tqdm
from src.multidiffusion import *
from src.obs import downsample_btchw, temporal_mean_and_gaussian
from torch.cuda.amp import autocast
import numpy as np
import matplotlib.pyplot as plt
import cmocean
from torch.autograd import Function
import torch.distributed as dist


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
        t_eps: float = None,
        edm_sigma_max: float = None, # specify max edm sigma seen during training to prevent extrapolation by starting at t<1
        debug: bool = False,
    ):
        super().__init__()

        self.eps = eps
        self.shape = shape
        self.dims = tuple(range(-len(shape), 0))
        self.eta = eta
        self.t_eps = t_eps # optionally specify the smallest time step (close to t = 0) to ensure full sigma_edm training regime covered during sampling.
        self.edm_sigma_max = edm_sigma_max
        self.debug = debug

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

        if self.edm_sigma_max is not None:
            mu_target = np.sqrt((1 + self.eta**2) / (1 + (self.edm_sigma_max)**2))
            mu_target = np.clip(mu_target, self.eta, 1.0)

            # Invert cosine schedule: t = acos(sqrt(mu)) / acos(sqrt(eta))
            t_max = np.arccos(np.sqrt(mu_target)) / math.acos(np.sqrt(self.eta))
            t_max = np.clip(t_max, 0.0, 1.0)
        else:
            t_max = 1.0


        time = torch.linspace(t_max, 0, steps + 1).to(self.device)
        dt = 1 / steps

        if self.t_eps is not None:
            time[-1] = self.t_eps # manually add one more time step at small sigma_edm at the end (carefuly to avoid numerical issues...)
        else:
            time = time[:-1]

        iterator = tqdm(time, ncols=88, disable=(rank != 0))
        counter = 0

        # with torch.no_grad():
        for t in iterator:
            # Predictor
            with autocast(dtype=torch.float16):
                with torch.cuda.amp.autocast(enabled=False):
                    r = self.mu(t - dt) / self.mu(t)
                eps = self.eps(x, t, **kwargs)
                x = r * x + (self.sigma(t - dt) - r * self.sigma(t)) * eps

            # if (float(t) > 0.5) or (float(t) < 0.05):
            if (float(t) > 0.6) or (float(t) < 0.3):
                corrections_t = 0
            else:
                corrections_t = corrections
            if self.debug and (rank == 0):
                x_plot = x.detach().cpu().numpy()[0,2,]
                fig, axs = plt.subplots(2,3,figsize = (15,10))
                axs[0,0].pcolormesh(x_plot[0,], cmap = cmocean.cm.curl, clim = (-3,3))
                axs[0,1].pcolormesh(x_plot[1,], cmap = cmocean.cm.thermal, clim = (-3,3))
                axs[0,2].pcolormesh(x_plot[2,], cmap = cmocean.cm.haline, clim = (-3,3))
                axs[1,0].pcolormesh(x_plot[3,], cmap = cmocean.cm.balance, clim = (-3,3))
                axs[1,1].pcolormesh(x_plot[4,], cmap = cmocean.cm.balance, clim = (-3,3))
                fig.suptitle(f't = {float(t)}')
                plt.savefig(f'/nobackup/samart18/GenLLC4320/sampler_debug_plots/plot{counter}.png')
                plt.close('all')

            counter += 1
            if torch.isnan(x).any() and rank == 0: raise RuntimeError(f"NaN detected at t={float(t):.6f}, sigma/mu={float(self.sigma(t)/self.mu(t)):.2e}")
            if float(t) > time[-1]:
                # Corrector
                for _ in range(corrections_t):
                    with autocast(dtype=torch.float16):
                        z = torch.zeros_like(x)
                        if rank == 0:
                            z.copy_(torch.randn_like(x))
                        if world_size > 1:
                            torch.distributed.broadcast(z, src=0)

                        eps = self.eps(x, t - dt, **kwargs)

                        delta = tau / (eps.square().mean(dim=self.dims, keepdim=True) + 1e-6)

                        x = x - (delta * eps + torch.sqrt(2 * delta) * z) * self.sigma(t - dt)

                        if torch.isnan(x).any() and rank == 0: raise RuntimeError(f"NaN detected at t={float(t):.6f}, sigma/mu={float(self.sigma(t)/self.mu(t)):.2e}, corrector stop {_}")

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
        coarse_l3: bool = False,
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
        self.coarse_l3 = coarse_l3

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
            if self.coarse_l3:
                # coarse grain sst to compare to low res SEVIRI data...
                x_comp = temporal_mean_and_gaussian(x_, n_t = 1, sigmas = [None, 3, None, None, None])
                err = y_obs - x_comp[mask]
            else:
                err = y_obs - x_[mask]
            # Likelihood (Gaussian)
            # err = y_obs - x_comp[mask]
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

        if torch.isnan(s).any():
            print(f"s went NaN at t = {t}")

        if torch.isnan(eps).any():
            print(f"eps went NaN at t = {t}")

        return torch.nan_to_num(eps - sigma * s)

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

        single_patch = (T == self.t) and (H == self.h) and (W == self.w)
        
        if not single_patch:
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
            if class_labels is not None:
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
                if class_labels is not None:
                    class_labels_b = class_labels_l[i : i + self.batch_per_gpu]
                else:
                    class_labels_b = None
    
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

            # eps_folded = torch.zeros((B, T, C, H, W),
            #                           dtype=eps.dtype,
            #                           device=eps.device)
            
            # if self.rank == 0:
            #     eps_folded = fold_3d_patches_random_partition(
            #         eps, B, C, T, H, W,
            #         self.t, self.h, self.w,
            #         self.s_t, self.s_h, self.s_w, border = 12,
            #     )
            
            # if self.world_size > 1:
            #     torch.distributed.broadcast(eps_folded, src=0)
            
            # eps = eps_folded

        else: #revert to no patching case if not needed
            mask = self.y != 0

            if self.include_coarse:
                mask_coarse = self.y_coarse[:,self.t // 2] != 0

            if self.include_coarse:
                eps = self.batched_call(
                    x,
                    t,
                    day_of_year = day_of_year,
                    second_of_day = second_of_day,
                    lon = lon,
                    mask = mask,
                    y_obs = self.y[mask],
                    std_obs = self.std[mask],
                    y_coarse = self.y_coarse[:,self.t // 2][mask_coarse],
                    std_coarse = self.std_coarse[:,self.t // 2][mask_coarse],
                    mask_coarse = mask_coarse,
                    condition = condition,
                    class_labels = class_labels,
                    force_fp32 = force_fp32,
                ).detach()
            else:
                eps = self.batched_call(
                    x,
                    t,
                    day_of_year = day_of_year,
                    second_of_day = second_of_day,
                    lon = lon,
                    mask = mask,
                    y_obs = self.y[mask],
                    std_obs = self.std[mask],
                    condition = condition,
                    class_labels = class_labels,
                    force_fp32 = force_fp32,
                ).detach()

        return eps


class SinglePatchGaussianScore(nn.Module):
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
        coarse_l3: bool = False,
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
        self.coarse_l3 = coarse_l3

        # Noise schedule
        if alpha == "lin":
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == "cos":
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == "exp":
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError(f"Unknown alpha schedule: {alpha}")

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
            if self.coarse_l3:
                # coarse grain sst to compare to low res SEVIRI data...
                x_comp = temporal_mean_and_gaussian(x_, n_t = 1, sigmas = [None, 3, None, None, None])
                err = y_obs - x_comp[mask]
            else:
                err = y_obs - x_[mask]
            # Likelihood (Gaussian)
            # err = y_obs - x_comp[mask]
            var = std_obs**2 + self.gamma * (sigma / mu) ** 2

            if y_coarse is not None:
                x_coarse = temporal_mean_and_gaussian(x_, n_t = x.shape[1], sigmas = self.coarse_sigmas)[:, x.shape[1] // 2, :, :, :]
                #downsample_btchw(x_, self.coarse_bin, mode = 'mean', temporal_mode = 'mean', keep_resolution = True)[:,0,] # returns (B,C,H,W)

                x_coarse = x_coarse[mask_coarse] # select only downsampled channels...
                # Likelihood (Gaussian)
                err_coarse = y_coarse - x_coarse
                var_coarse = std_coarse ** 2 + self.gamma * (sigma / mu) ** 2

                err = torch.cat([err, err_coarse])
                var = torch.cat([var, var_coarse])

            log_p = -(err**2 / var).sum() * 0.5

        (s,) = torch.autograd.grad(log_p, x)

        if torch.isnan(s).any():
            print(f"s went NaN at t = {t}")

        if torch.isnan(eps).any():
            print(f"eps went NaN at t = {t}")

        return torch.nan_to_num(eps - sigma * s)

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

        mask = self.y != 0

        if self.include_coarse:
            mask_coarse = self.y_coarse[:,self.t // 2] != 0

        if self.include_coarse:
            eps = self.batched_call(
                x,
                t,
                day_of_year = day_of_year,
                second_of_day = second_of_day,
                lon = lon,
                mask = mask,
                y_obs = self.y[mask],
                std_obs = self.std[mask],
                y_coarse = self.y_coarse[:,self.t // 2][mask_coarse],
                std_coarse = self.std_coarse[:,self.t // 2][mask_coarse],
                mask_coarse = mask_coarse,
                condition = condition,
                class_labels = class_labels,
                force_fp32 = force_fp32,
            ).detach()
        else:
            eps = self.batched_call(
                x,
                t,
                day_of_year = day_of_year,
                second_of_day = second_of_day,
                lon = lon,
                mask = mask,
                y_obs = self.y[mask],
                std_obs = self.std[mask],
                condition = condition,
                class_labels = class_labels,
                force_fp32 = force_fp32,
            ).detach()

        return eps



###########


# import math
# import torch
# import torch.nn as nn
# from typing import *
# from torch import Size, Tensor
# from tqdm import tqdm
# from src.multidiffusion import *
# from src.obs import downsample_btchw, temporal_mean_and_gaussian
# from torch.cuda.amp import autocast
# import numpy as np
# import matplotlib.pyplot as plt
# import cmocean


# EXPERIMENTAL!!!!

import math
import torch
import torch.nn as nn
from typing import *
from torch import Size, Tensor
from torch.autograd import Function
import torch.distributed as dist
from src.multidiffusion import (
    extract_3d_patches,
    fold_3d_patches,
    extract_patches_from_2dspatial,
    extract_time_patches,
    hanning_3d,
)
from src.obs import temporal_mean_and_gaussian


# ---------------------------------------------------------------------------
# PatchedPriorEps
#
# Custom autograd Function that:
#   FORWARD:  runs score_net on each local patch (no_grad), all_reduces
#             eps_buf across ranks, folds into full-domain eps_prior
#   BACKWARD: given d_eps_prior from upstream, recomputes score_net per patch
#             (one at a time — this is the gradient checkpointing), runs
#             .backward() through each patch, scatter-adds into d_x,
#             all_reduces d_x across ranks
#
# Key properties:
#   - Only one patch's activations in memory at any time during backward
#   - Each rank only recomputes its own patches
#   - all_reduce(SUM) on d_x assembles the full Jacobian exactly
#   - eps_prior is globally consistent (all ranks see full folded domain)
# ---------------------------------------------------------------------------

class PatchedPriorEps(Function):

    @staticmethod
    def _make_window(w_base, pt, ph, pw, n_t, n_h, n_w, t_size, h_size, w_size, s_t, s_h, s_w):
        """w_base: [1, t, 1, h, w]"""
        w = w_base.clone()
    
        # size of the non-overlapping border strip on each face
        ot = (t_size - s_t) // 2   # temporal overlap half-width
        oh = (h_size - s_h) // 2   # spatial height overlap half-width  
        ow = (w_size - s_w) // 2   # spatial width overlap half-width
    
        # temporal
        if pt == 0:         w[:, :ot, :, :, :]  = 1.0
        elif pt == n_t - 1: w[:, -ot:, :, :, :] = 1.0 if ot > 0 else w
    
        # spatial height
        if ph == 0:         w[:, :, :, :oh, :]  = 1.0
        elif ph == n_h - 1: w[:, :, :, -oh:, :] = 1.0 if oh > 0 else w
    
        # spatial width
        if pw == 0:         w[:, :, :, :, :ow]  = 1.0
        elif pw == n_w - 1: w[:, :, :, :, -ow:] = 1.0 if ow > 0 else w
    
        return w

    @staticmethod
    def forward(
        ctx,
        x,             # [B, T, C, H, W] float32, requires_grad
        score_net,
        window,        # [t, h, w] float32 — raw Hanning, no extra dims
        patch_inputs,  # list of dicts for this rank's patches
        patch_slices,  # list of (t0, h0, w0) for this rank's patches
        t_size, h_size, w_size,
        B, T, C, H, W,
        s_t, s_h, s_w,
        world_size, rank,
        start, end,
        total_patches,
    ):
        # ---- store non-tensor state for backward -------------------------
        ctx.score_net    = score_net
        ctx.patch_inputs = patch_inputs
        ctx.patch_slices = patch_slices
        ctx.t_size = t_size; ctx.h_size = h_size; ctx.w_size = w_size
        ctx.B = B; ctx.T = T; ctx.C = C; ctx.H = H; ctx.W = W
        ctx.s_t = s_t; ctx.s_h = s_h; ctx.s_w = s_w
        ctx.world_size = world_size; ctx.rank = rank
        ctx.start = start; ctx.end = end
        ctx.total_patches = total_patches

        with torch.no_grad():
            # ---- run score_net on each local patch -----------------------
            # eps_buf[i] holds eps for patch i; zeros for patches not on
            # this rank, filled in by all_reduce
            # eps_buf = torch.zeros(
            #     total_patches, B, t_size, C, h_size, w_size,
            #     device=x.device, dtype=torch.float32)
            eps_buf = torch.zeros(
                total_patches, B, t_size, C, h_size, w_size,
                device=x.device, dtype=x.dtype)

            for i, (inp, (t0, h0, w0)) in enumerate(
                    zip(patch_inputs, patch_slices)):
                x_p = x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size]
                eps_p = score_net(
                    x_p,
                    inp['t_b'],
                    day_of_year=inp['doy'],
                    second_of_day=inp['sod'],
                    lon=inp['lon'],
                    condition=inp['condition'],
                    class_labels=inp['cl'],
                    # force_fp32=True,
                )#.float()
                eps_buf[start + i] = eps_p

            if world_size > 1:
                dist.all_reduce(eps_buf, op=dist.ReduceOp.SUM)

            # ---- fold into full domain -----------------------------------
            # window: [t, h, w] → unsqueeze to [1, t, 1, h, w] for broadcast
            # w = window.float()[None, :, None, :, :]  # [1, t, 1, h, w]
            w = window[None, :, None, :, :]  # [1, t, 1, h, w]

            # eps_prior = torch.zeros(B, T, C, H, W,
            #                         device=x.device, dtype=torch.float32)
            eps_prior = torch.zeros(B, T, C, H, W,
                                    device=x.device, dtype=x.dtype)
            norm = torch.zeros_like(eps_prior)

            n_w = (W - w_size) // s_w + 1
            n_h = (H - h_size) // s_h + 1
            n_t = (T - t_size) // s_t + 1

            for pidx in range(total_patches):
                pw = pidx % n_w
                ph = (pidx // n_w) % n_h
                pt = pidx // (n_w * n_h)
                t0 = pt * s_t; h0 = ph * s_h; w0 = pw * s_w

                # boundary correction: full weight at domain edges
                # (matches fold_3d_patches behaviour)
                w_patch = PatchedPriorEps._make_window(
                    w, pt, ph, pw, n_t, n_h, n_w, t_size, h_size, w_size, s_t, s_h, s_w)

                # eps_buf[pidx]: [B, t, C, h, w]
                # w_patch:       [1, t, 1, h, w]  → broadcasts over B, C
                eps_prior[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] += \
                    w_patch * eps_buf[pidx]
                norm[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] += \
                    w_patch.expand(B, t_size, C, h_size, w_size)

            norm = norm.clamp(min=1e-6)
            eps_prior = eps_prior / norm

        # save tensors needed in backward
        ctx.save_for_backward(x, window, norm)

        return eps_prior   # [B, T, C, H, W] float32

    @staticmethod
    def backward(ctx, d_eps_prior):
        # d_eps_prior: [B, T, C, H, W] — upstream grad from likelihood path
        x, window, norm = ctx.saved_tensors
        score_net    = ctx.score_net
        patch_inputs = ctx.patch_inputs
        patch_slices = ctx.patch_slices
        t_size = ctx.t_size; h_size = ctx.h_size; w_size = ctx.w_size
        B = ctx.B; T = ctx.T; C = ctx.C; H = ctx.H; W = ctx.W
        s_t = ctx.s_t; s_h = ctx.s_h; s_w = ctx.s_w
        world_size = ctx.world_size
        start = ctx.start
        total_patches = ctx.total_patches

        n_w = (W - w_size) // s_w + 1
        n_h = (H - h_size) // s_h + 1
        n_t = (T - t_size) // s_t + 1

        # w_base = window.float()[None, :, None, :, :]  # [1, t, 1, h, w]
        w_base = window[None, :, None, :, :]  # [1, t, 1, h, w]

        # d_x = torch.zeros(B, T, C, H, W,
        #                   device=x.device, dtype=torch.float32)

        d_x = torch.zeros(B, T, C, H, W,
                          device=x.device, dtype=x.dtype)

        for i, (inp, (t0, h0, w0)) in enumerate(
                zip(patch_inputs, patch_slices)):

            global_idx = start + i
            pw = global_idx % n_w
            ph = (global_idx // n_w) % n_h
            pt = global_idx // (n_w * n_h)
            # t0 = pt * s_t; h0 = ph * s_h; w0 = pw * s_w

            # boundary correction — must match forward exactly
            # w_patch = w_base.clone()
            # if pt == 0:         w_patch[:, :t_size//2] = 1.0
            # elif pt == n_t - 1: w_patch[:, t_size//2:] = 1.0

            w_patch = PatchedPriorEps._make_window(
                    w_base, pt, ph, pw, n_t, n_h, n_w, t_size, h_size, w_size, s_t, s_h, s_w)

            # upstream gradient for this patch's eps contribution:
            #   d(loss)/d(eps_patch) = (w_patch / norm_patch) * d_eps_prior_patch
            # the /norm comes from the normalisation in the forward
            norm_patch = norm[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size]
            d_eps_prior_patch = d_eps_prior[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size]

            d_eps_p = (w_patch / norm_patch) * d_eps_prior_patch
            # d_eps_p: [B, t, C, h, w]

            # recompute forward for this patch to get activations
            x_p = x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size].detach()
            x_p = x_p.requires_grad_(True)

            with torch.enable_grad():
                # with torch.amp.autocast('cuda', enabled=False):
                eps_p = score_net(
                    x_p,
                    inp['t_b'],
                    day_of_year=inp['doy'],
                    second_of_day=inp['sod'],
                    lon=inp['lon'],
                    condition=inp['condition'],
                    class_labels=inp['cl'],
                    # force_fp32=True,
                )#.float()

            # eps_p.backward(d_eps_p.float())
            eps_p.backward(d_eps_p)

            # d_x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] += x_p.grad.float()
            d_x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] += x_p.grad

        # sum partial gradients across ranks → exact global Jacobian
        if world_size > 1:
            dist.all_reduce(d_x, op=dist.ReduceOp.SUM)

        # one gradient per forward() argument; only x gets a real grad
        return d_x, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# GlobalGradPatchedGaussianScore
#
# Drop-in replacement for DistPatchedGaussianScore.
# Difference: obs operator applied to GLOBAL folded x_hat0, not per patch.
# Full R&L Jacobian preserved via PatchedPriorEps custom Function.
# ---------------------------------------------------------------------------

class GlobalGradPatchedGaussianScore(nn.Module):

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
        coarse_sigmas: list = [None]*5,
        coarse_trim: int = None,
        coarse_l3: bool = False,
    ):
        super().__init__()

        self.register_buffer("y",     y)
        self.register_buffer("std",   torch.as_tensor(std))
        self.register_buffer("gamma", torch.as_tensor(gamma))

        self.include_coarse = y_coarse is not None
        if self.include_coarse:
            self.register_buffer("y_coarse",   y_coarse)
            self.register_buffer("std_coarse", torch.as_tensor(std_coarse))

        self.score_net     = score_net
        self.eta           = eta
        self.world_size    = world_size
        self.rank          = rank
        self.t  = t;  self.h  = h;  self.w  = w
        self.s_t = s_t; self.s_h = s_h; self.s_w = s_w
        self.batch_per_gpu = batch_per_gpu
        self.coarse_sigmas = coarse_sigmas
        self.coarse_trim   = coarse_trim
        self.coarse_l3     = coarse_l3

        if alpha == "lin":
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == "cos":
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == "exp":
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError(f"Unknown alpha: {alpha}")

        # store window as [t, h, w] — no extra dims, added where needed
        self.register_buffer(
            "_window",
            hanning_3d(t, h, w, s_t),   # [t, h, w]
            persistent=False,
        )

    def mu(self, t):
        return self.alpha(t).clamp_min(1e-5)

    def sigma(self, t):
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()

    def get_rank_range(self, total):
        base  = total // self.world_size
        rem   = total  % self.world_size
        start = self.rank * base + min(self.rank, rem)
        end   = start + base + (1 if self.rank < rem else 0)
        return start, end

    def forward(
        self,
        x:             Tensor,   # [B, T, C, H, W]
        t:             Tensor,
        day_of_year:   Tensor,
        second_of_day: Tensor,
        lon:           Tensor,
        condition      = None,
        class_labels   = None,
        force_fp32:    bool = False,
    ) -> Tensor:

        B, T, C, H, W = x.shape
        mu    = self.mu(t)#.float()
        sigma = self.sigma(t)#.float()

        # ---- single patch fallback (identical to DistPatchedGaussianScore) 
        single_patch = (T == self.t) and (H == self.h) and (W == self.w)
        if single_patch:
            return self._single_patch_forward(
                x, t, day_of_year, second_of_day, lon,
                mu, sigma, condition, class_labels, force_fp32)

        # ---- patch grid --------------------------------------------------
        n_t = (T - self.t) // self.s_t + 1
        n_h = (H - self.h) // self.s_h + 1
        n_w = (W - self.w) // self.s_w + 1
        total_patches = n_t * n_h * n_w
        start, end = self.get_rank_range(total_patches)

        # ---- patchify conditioning inputs (no grad needed) ---------------
        with torch.no_grad():
            lon_p = extract_patches_from_2dspatial(
                lon, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w, T)
            doy_p = extract_time_patches(
                day_of_year, self.t, self.s_t, n_h, n_w)
            sod_p = extract_time_patches(
                second_of_day, self.t, self.s_t, n_h, n_w)

        # ---- build per-patch input dicts for this rank -------------------
        patch_inputs = []
        patch_slices = []

        for flat_idx in range(start, end):
            pw = flat_idx % n_w
            ph = (flat_idx // n_w) % n_h
            pt = flat_idx // (n_w * n_h)
            t0 = pt * self.s_t
            h0 = ph * self.s_h
            w0 = pw * self.s_w

            patch_inputs.append({
                't_b': t.expand(B),
                'doy': doy_p[flat_idx].unsqueeze(0).expand(B, -1),
                'sod': sod_p[flat_idx].unsqueeze(0).expand(B, -1),
                'lon': lon_p[flat_idx].unsqueeze(0).expand(B, -1, -1),
                'condition': condition,
                'cl':  class_labels[flat_idx] if class_labels is not None else None,
                'fp32': force_fp32,
            })
            patch_slices.append((t0, h0, w0))

        # ---- call custom Function ----------------------------------------
        # x_f32 has requires_grad=True so the graph is built
        with torch.enable_grad():
            # x_f32 = x.detach().float().requires_grad_(True)
            x_f32 = x.detach().requires_grad_(True)

            eps_prior = PatchedPriorEps.apply(
                x_f32,
                self.score_net,
                self._window.float(),
                patch_inputs,
                patch_slices,
                self.t, self.h, self.w,
                B, T, C, H, W,
                self.s_t, self.s_h, self.s_w,
                self.world_size, self.rank,
                start, end,
                total_patches,
            )  # [B, T, C, H, W] float32

            # ---- globally consistent x_hat0 ------------------------------
            x_hat0 = (x_f32 - sigma * eps_prior) / mu

            # ---- obs operator on full domain -----------------------------
            if self.coarse_l3:
                x_comp = temporal_mean_and_gaussian(
                    x_hat0, n_t=1, sigmas=[None, 3, None, None, None])
            else:
                x_comp = x_hat0

            mask = self.y != 0
            # err  = self.y.float()[mask] - x_comp[mask]
            # var  = self.std.float()[mask]**2 + self.gamma.float() * (sigma/mu)**2

            err  = self.y[mask] - x_comp[mask]
            var  = self.std[mask]**2 + self.gamma * (sigma/mu)**2
            log_p = -(err**2 / var).sum() * 0.5

            if self.include_coarse:
                if self.coarse_trim is not None:
                    ct  = self.coarse_trim
                    # y_c = self.y_coarse.float().clone()
                    y_c = self.y_coarse.clone()
                    y_c[:, :, :, :ct,  :] = 0; y_c[:, :, -ct:, :] = 0
                    y_c[:, :, :, :,  :ct] = 0; y_c[:, :, :, -ct:] = 0
                else:
                    y_c = self.y_coarse.float()

                mask_c = y_c != 0
                x_c    = temporal_mean_and_gaussian(
                    x_hat0, n_t=T, sigmas=self.coarse_sigmas)

                err_c  = y_c[mask_c] - x_c[mask_c]
                # var_c  = self.std_coarse.float()[mask_c]**2 + \
                #          self.gamma.float() * (sigma/mu)**2
                var_c  = self.std_coarse[mask_c]**2 + \
                         self.gamma * (sigma/mu)**2
                log_p  = log_p - (err_c**2 / var_c).sum() * 0.5

            # ---- single global grad call ---------------------------------
            # flows through:
            #   x_f32 → eps_prior  (via PatchedPriorEps, full Jacobian)
            #   x_f32 → x_hat0     (direct 1/mu term)
            (s,) = torch.autograd.grad(log_p, x_f32)

        if torch.isnan(s).any() and self.rank == 0:
            print(f"s NaN at t={float(t):.4f}, sigma/mu={float(sigma/mu):.3e}")

        s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)

        # eps_posterior = eps_prior - sigma * s  (R&L eq.)

        eps_posterior = (eps_prior.detach() - sigma * s).to(x.dtype)

        return eps_posterior

    def _single_patch_forward(
        self, x, t, day_of_year, second_of_day, lon,
        mu, sigma, condition, class_labels, force_fp32
    ) -> Tensor:
        """Identical to DistPatchedGaussianScore.batched_call for single patch."""
        mask = self.y != 0
        with torch.enable_grad():
            x_f32 = x.detach().float().requires_grad_(True)
            eps = self.score_net(
                x_f32, t,
                day_of_year=day_of_year, second_of_day=second_of_day, lon=lon,
                condition=condition, class_labels=class_labels,
                force_fp32=True).float()
            x_ = (x_f32 - sigma * eps) / mu
            x_comp = (temporal_mean_and_gaussian(
                x_, n_t=1, sigmas=[None, 3, None, None, None])
                if self.coarse_l3 else x_)
            err = self.y.float()[mask] - x_comp[mask]
            var = self.std.float()[mask]**2 + self.gamma.float() * (sigma/mu)**2
            if self.include_coarse:
                mask_c = self.y_coarse[:, self.t//2] != 0
                x_c    = temporal_mean_and_gaussian(
                    x_, n_t=x.shape[1], sigmas=self.coarse_sigmas)[:, x.shape[1]//2]
                err_c  = self.y_coarse.float()[:, self.t//2][mask_c] - x_c[mask_c]
                var_c  = self.std_coarse.float()[:, self.t//2][mask_c]**2 + \
                         self.gamma.float() * (sigma/mu)**2
                err = torch.cat([err, err_c])
                var = torch.cat([var, var_c])
            log_p = -(err**2 / var).sum() * 0.5
        (s,) = torch.autograd.grad(log_p, x_f32)
        s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        return (eps.detach() - sigma * s).to(x.dtype)


class PatchedPriorEpsStochastic(Function):
    """
    Drop-in replacement for PatchedPriorEps that uses a random hard partition
    of the domain instead of Hanning blending.

    Each pixel is owned by exactly one patch per denoising step, with ownership
    drawn fresh each call via build_assignment_map. No averaging in the prior
    fold — each pixel gets its score from exactly one patch.

    Backward: gradient routes only through the owning patch per pixel.
    Since norm=1 everywhere (binary ownership), d_eps_p = d_eps_prior at
    owned pixels, 0 elsewhere. Simpler than Hanning case.

    The ownership map is regenerated each forward call (each denoising step),
    so boundary locations are random and their bias averages out over the
    trajectory.
    """

    @staticmethod
    def forward(
        ctx,
        x,             # [B, T, C, H, W]
        score_net,
        window,        # [t, h, w] — unused for blending, kept for API compat
        patch_inputs,  # list of dicts for this rank's patches
        patch_slices,  # list of (t0, h0, w0) for this rank's patches
        t_size, h_size, w_size,
        B, T, C, H, W,
        s_t, s_h, s_w,
        world_size, rank,
        start, end,
        total_patches,
    ):
        ctx.score_net    = score_net
        ctx.patch_inputs = patch_inputs
        ctx.patch_slices = patch_slices
        ctx.t_size = t_size; ctx.h_size = h_size; ctx.w_size = w_size
        ctx.B = B; ctx.T = T; ctx.C = C; ctx.H = H; ctx.W = W
        ctx.s_t = s_t; ctx.s_h = s_h; ctx.s_w = s_w
        ctx.world_size = world_size; ctx.rank = rank
        ctx.start = start; ctx.end = end
        ctx.total_patches = total_patches

        with torch.no_grad():
            # ---- run score_net on each local patch -----------------------
            eps_buf = torch.zeros(
                total_patches, B, t_size, C, h_size, w_size,
                device=x.device, dtype=x.dtype)

            for i, (inp, (t0, h0, w0)) in enumerate(
                    zip(patch_inputs, patch_slices)):
                x_p = x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size]
                eps_p = score_net(
                    x_p,
                    inp['t_b'],
                    day_of_year=inp['doy'],
                    second_of_day=inp['sod'],
                    lon=inp['lon'],
                    condition=inp['condition'],
                    class_labels=inp['cl'],
                    force_fp32=inp['fp32'],
                )
                eps_buf[start + i] = eps_p

            if world_size > 1:
                dist.all_reduce(eps_buf, op=dist.ReduceOp.SUM)

            # ---- build random assignment map on rank 0, broadcast --------
            # Must be identical across ranks for gradient routing to be consistent
            n_w = (W - w_size) // s_w + 1
            n_h = (H - h_size) // s_h + 1
            n_t = (T - t_size) // s_t + 1

            assignment = torch.zeros(T, H, W, dtype=torch.long, device=x.device)

            if rank == 0:
                assignment, _, _, _, _ = build_assignment_map(
                    n_t, n_h, n_w,
                    t_size, h_size, w_size,
                    s_t, s_h, s_w,
                    H, W, T,
                    device=x.device,
                    border=50,
                )

            if world_size > 1:
                dist.broadcast(assignment, src=0)

            # ---- fold using random partition -----------------------------
            # fold_3d_patches_random_partition returns [B, T, C, H, W]
            # It uses the assignment map to place each patch's eps in the
            # pixels it owns — no averaging, binary ownership
            eps_buf_flat = eps_buf.view(total_patches * B, t_size, C, h_size, w_size)
            eps_prior = fold_3d_patches_random_partition(
                eps_buf_flat,        # [total_patches, B, t, C, h, w] — note: need to reshape
                B, C, T, H, W,
                t_size, h_size, w_size,
                s_t, s_h, s_w,
                border=0,
                assignment = assignment,
            )
            # eps_prior: [B, T, C, H, W]

        # Save assignment map for backward gradient routing
        ctx.save_for_backward(x, assignment)

        return eps_prior

    @staticmethod
    def backward(ctx, d_eps_prior):
        x, assignment = ctx.saved_tensors
        score_net    = ctx.score_net
        patch_inputs = ctx.patch_inputs
        patch_slices = ctx.patch_slices
        t_size = ctx.t_size; h_size = ctx.h_size; w_size = ctx.w_size
        B = ctx.B; T = ctx.T; C = ctx.C; H = ctx.H; W = ctx.W
        s_t = ctx.s_t; s_h = ctx.s_h; s_w = ctx.s_w
        world_size = ctx.world_size
        start = ctx.start

        n_w = (W - w_size) // s_w + 1
        n_h = (H - h_size) // s_h + 1
        n_t = (T - t_size) // s_t + 1

        d_x = torch.zeros(B, T, C, H, W, device=x.device, dtype=x.dtype)

        for i, (inp, (t0, h0, w0)) in enumerate(
                zip(patch_inputs, patch_slices)):

            global_idx = start + i
            pt = t0 // s_t
            ph = h0 // s_h
            pw = w0 // s_w

            # Binary ownership mask for this patch
            # assignment[t, h, w] == global_idx means this patch owns that pixel
            local_assignment = assignment[
                t0:t0+t_size, h0:h0+h_size, w0:w0+w_size]  # [t, h, w]
            owned = (local_assignment == global_idx)         # [t, h, w] bool

            # Also need to handle the temporal top-hat: only centre frames
            # are active (matching fold_3d_patches_random_partition's time_mask)
            centre = t_size // 2
            time_mask = torch.zeros(t_size, dtype=torch.bool, device=x.device)
            if s_t > 1:
                half = (s_t - 1) // 2
                time_mask[centre - half: centre + half + 1] = True
            else:
                time_mask[centre] = True
            # boundary temporal extension
            if pt == 0:         time_mask[:centre] = True
            if pt == n_t - 1:   time_mask[centre+1:] = True

            # combine spatial ownership with temporal mask
            # owned: [t, h, w], time_mask: [t]
            owned = owned & time_mask[:, None, None]  # [t, h, w]

            # gradient for this patch: d_eps_prior at owned pixels, 0 elsewhere
            # norm=1 for owned pixels (hard partition), so no /norm needed
            d_eps_p = d_eps_prior[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] * \
                      owned.unsqueeze(0).unsqueeze(2).float()
            # d_eps_p: [B, t, C, h, w]

            # skip if this patch owns no pixels (shouldn't happen but be safe)
            if not owned.any():
                continue

            # recompute forward to get activations
            x_p = x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size].detach()
            x_p = x_p.requires_grad_(True)

            with torch.enable_grad():
                eps_p = score_net(
                    x_p,
                    inp['t_b'],
                    day_of_year=inp['doy'],
                    second_of_day=inp['sod'],
                    lon=inp['lon'],
                    condition=inp['condition'],
                    class_labels=inp['cl'],
                    force_fp32=inp['fp32'],
                )

            eps_p.backward(d_eps_p)
            d_x[:, t0:t0+t_size, :, h0:h0+h_size, w0:w0+w_size] += x_p.grad

        if world_size > 1:
            dist.all_reduce(d_x, op=dist.ReduceOp.SUM)

        return d_x, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None

class GlobalGradPatchedGaussianScoreStochastic(nn.Module):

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
        coarse_sigmas: list = [None]*5,
        coarse_trim: int = None,
        coarse_l3: bool = False,
    ):
        super().__init__()

        self.register_buffer("y",     y)
        self.register_buffer("std",   torch.as_tensor(std))
        self.register_buffer("gamma", torch.as_tensor(gamma))

        self.include_coarse = y_coarse is not None
        if self.include_coarse:
            self.register_buffer("y_coarse",   y_coarse)
            self.register_buffer("std_coarse", torch.as_tensor(std_coarse))

        self.score_net     = score_net
        self.eta           = eta
        self.world_size    = world_size
        self.rank          = rank
        self.t  = t;  self.h  = h;  self.w  = w
        self.s_t = s_t; self.s_h = s_h; self.s_w = s_w
        self.batch_per_gpu = batch_per_gpu
        self.coarse_sigmas = coarse_sigmas
        self.coarse_trim   = coarse_trim
        self.coarse_l3     = coarse_l3

        if alpha == "lin":
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == "cos":
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == "exp":
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError(f"Unknown alpha: {alpha}")

        # store window as [t, h, w] — no extra dims, added where needed
        self.register_buffer(
            "_window",
            hanning_3d(t, h, w, s_t),   # [t, h, w]
            persistent=False,
        )

    def mu(self, t):
        return self.alpha(t).clamp_min(1e-5)

    def sigma(self, t):
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()

    def get_rank_range(self, total):
        base  = total // self.world_size
        rem   = total  % self.world_size
        start = self.rank * base + min(self.rank, rem)
        end   = start + base + (1 if self.rank < rem else 0)
        return start, end

    def forward(
        self,
        x:             Tensor,   # [B, T, C, H, W]
        t:             Tensor,
        day_of_year:   Tensor,
        second_of_day: Tensor,
        lon:           Tensor,
        condition      = None,
        class_labels   = None,
        force_fp32:    bool = False,
    ) -> Tensor:

        B, T, C, H, W = x.shape
        mu    = self.mu(t)#.float()
        sigma = self.sigma(t)#.float()

        # ---- single patch fallback (identical to DistPatchedGaussianScore) 
        single_patch = (T == self.t) and (H == self.h) and (W == self.w)
        if single_patch:
            return self._single_patch_forward(
                x, t, day_of_year, second_of_day, lon,
                mu, sigma, condition, class_labels, force_fp32)

        # ---- patch grid --------------------------------------------------
        n_t = (T - self.t) // self.s_t + 1
        n_h = (H - self.h) // self.s_h + 1
        n_w = (W - self.w) // self.s_w + 1
        total_patches = n_t * n_h * n_w
        start, end = self.get_rank_range(total_patches)

        # ---- patchify conditioning inputs (no grad needed) ---------------
        with torch.no_grad():
            lon_p = extract_patches_from_2dspatial(
                lon, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w, T)
            doy_p = extract_time_patches(
                day_of_year, self.t, self.s_t, n_h, n_w)
            sod_p = extract_time_patches(
                second_of_day, self.t, self.s_t, n_h, n_w)

        # ---- build per-patch input dicts for this rank -------------------
        patch_inputs = []
        patch_slices = []

        for flat_idx in range(start, end):
            pw = flat_idx % n_w
            ph = (flat_idx // n_w) % n_h
            pt = flat_idx // (n_w * n_h)
            t0 = pt * self.s_t
            h0 = ph * self.s_h
            w0 = pw * self.s_w

            patch_inputs.append({
                't_b': t.expand(B),
                'doy': doy_p[flat_idx].unsqueeze(0).expand(B, -1),
                'sod': sod_p[flat_idx].unsqueeze(0).expand(B, -1),
                'lon': lon_p[flat_idx].unsqueeze(0).expand(B, -1, -1),
                'condition': condition,
                'cl':  class_labels[flat_idx] if class_labels is not None else None,
                'fp32': force_fp32,
            })
            patch_slices.append((t0, h0, w0))

        # ---- call custom Function ----------------------------------------
        # x_f32 has requires_grad=True so the graph is built
        with torch.enable_grad():
            # x_f32 = x.detach().float().requires_grad_(True)
            x_f32 = x.detach().requires_grad_(True)

            eps_prior = PatchedPriorEpsStochastic.apply(
                x_f32,
                self.score_net,
                self._window.float(),
                patch_inputs,
                patch_slices,
                self.t, self.h, self.w,
                B, T, C, H, W,
                self.s_t, self.s_h, self.s_w,
                self.world_size, self.rank,
                start, end,
                total_patches,
            )  # [B, T, C, H, W] float32

            # ---- globally consistent x_hat0 ------------------------------
            x_hat0 = (x_f32 - sigma * eps_prior) / mu

            # ---- obs operator on full domain -----------------------------
            if self.coarse_l3:
                x_comp = temporal_mean_and_gaussian(
                    x_hat0, n_t=1, sigmas=[None, 3, None, None, None])
            else:
                x_comp = x_hat0

            mask = self.y != 0
            # err  = self.y.float()[mask] - x_comp[mask]
            # var  = self.std.float()[mask]**2 + self.gamma.float() * (sigma/mu)**2

            err  = self.y[mask] - x_comp[mask]
            var  = self.std[mask]**2 + self.gamma * (sigma/mu)**2
            log_p = -(err**2 / var).sum() * 0.5

            if self.include_coarse:
                if self.coarse_trim is not None:
                    ct  = self.coarse_trim
                    # y_c = self.y_coarse.float().clone()
                    y_c = self.y_coarse.clone()
                    y_c[:, :, :, :ct,  :] = 0; y_c[:, :, -ct:, :] = 0
                    y_c[:, :, :, :,  :ct] = 0; y_c[:, :, :, -ct:] = 0
                else:
                    y_c = self.y_coarse.float()

                mask_c = y_c != 0
                x_c    = temporal_mean_and_gaussian(
                    x_hat0, n_t=T, sigmas=self.coarse_sigmas)

                err_c  = y_c[mask_c] - x_c[mask_c]
                # var_c  = self.std_coarse.float()[mask_c]**2 + \
                #          self.gamma.float() * (sigma/mu)**2
                var_c  = self.std_coarse[mask_c]**2 + \
                         self.gamma * (sigma/mu)**2
                log_p  = log_p - (err_c**2 / var_c).sum() * 0.5

            # ---- single global grad call ---------------------------------
            # flows through:
            #   x_f32 → eps_prior  (via PatchedPriorEps, full Jacobian)
            #   x_f32 → x_hat0     (direct 1/mu term)
            (s,) = torch.autograd.grad(log_p, x_f32)

        if torch.isnan(s).any() and self.rank == 0:
            print(f"s NaN at t={float(t):.4f}, sigma/mu={float(sigma/mu):.3e}")

        s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)

        # eps_posterior = eps_prior - sigma * s  (R&L eq.)
        eps_posterior = (eps_prior.detach() - sigma * s).to(x.dtype)

        return eps_posterior

    def _single_patch_forward(
        self, x, t, day_of_year, second_of_day, lon,
        mu, sigma, condition, class_labels, force_fp32
    ) -> Tensor:
        """Identical to DistPatchedGaussianScore.batched_call for single patch."""
        mask = self.y != 0
        with torch.enable_grad():
            x_f32 = x.detach().float().requires_grad_(True)
            eps = self.score_net(
                x_f32, t,
                day_of_year=day_of_year, second_of_day=second_of_day, lon=lon,
                condition=condition, class_labels=class_labels,
                force_fp32=True).float()
            x_ = (x_f32 - sigma * eps) / mu
            x_comp = (temporal_mean_and_gaussian(
                x_, n_t=1, sigmas=[None, 3, None, None, None])
                if self.coarse_l3 else x_)
            err = self.y.float()[mask] - x_comp[mask]
            var = self.std.float()[mask]**2 + self.gamma.float() * (sigma/mu)**2
            if self.include_coarse:
                mask_c = self.y_coarse[:, self.t//2] != 0
                x_c    = temporal_mean_and_gaussian(
                    x_, n_t=x.shape[1], sigmas=self.coarse_sigmas)[:, x.shape[1]//2]
                err_c  = self.y_coarse.float()[:, self.t//2][mask_c] - x_c[mask_c]
                var_c  = self.std_coarse.float()[:, self.t//2][mask_c]**2 + \
                         self.gamma.float() * (sigma/mu)**2
                err = torch.cat([err, err_c])
                var = torch.cat([var, var_c])
            log_p = -(err**2 / var).sum() * 0.5
        (s,) = torch.autograd.grad(log_p, x_f32)
        s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        return (eps.detach() - sigma * s).to(x.dtype)
