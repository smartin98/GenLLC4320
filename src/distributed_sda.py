import math
import torch
import torch.nn as nn
from typing import *
from torch import Size, Tensor
from tqdm import tqdm
from src.multidiffusion import *

class eps_edm(nn.Module):
    def __init__(self, D: nn.Module, shape: Size, alpha: str = 'cos', eta: float = 1e-3):
        super().__init__()
        self.D = D
        self.shape = shape
        self.dims = tuple(range(-len(shape), 0))
        self.eta = eta

        if alpha == 'lin':
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == 'cos':
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == 'exp':
            self.alpha = lambda t: torch.exp(math.log(eta) * t ** 2)
        else:
            raise ValueError(f"Unknown alpha schedule: {alpha}")

    def mu(self, t: Tensor) -> Tensor:
        return self.alpha(t)

    def sigma(self, t: Tensor) -> Tensor:
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        shape = x.shape[-len(self.shape):]
        has_time_dim = x.dim() == 5  # [B, T, C, H, W]

        if has_time_dim:
            B, T = x.shape[:2]
            x = x.view(B * T, *x.shape[2:])
            t = t.expand(B * T)
        else:
            B = x.shape[0]
            t = t.expand(B)

        t = t.view(-1, *[1] * len(shape)).to(x.device)

        mu = self.mu(t)
        sigma = self.sigma(t)

        x_in = x / mu
        out = (mu / sigma) * (x_in - self.D(x_in, sigma / mu))

        if has_time_dim:
            out = out.view(B, T, *out.shape[1:])

        return out
    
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
            **kwargs,
        ) -> Tensor:
    
        x = torch.randn(shape + self.shape).to(self.device.device)
        x = x.reshape(-1, *self.shape)
    
        time = torch.linspace(1, 0, steps + 1).to(self.device)
        dt = 1 / steps
        
        with torch.no_grad():
            for t in tqdm(time[:-1], ncols=88):
                # Predictor
                r = self.mu(t - dt) / self.mu(t)
                x = r * x + (self.sigma(t - dt) - r * self.sigma(t)) * self.eps(x, t, **kwargs)

                # Corrector
                for _ in range(corrections):
                    z = torch.randn_like(x)
                    eps = self.eps(x, t - dt, **kwargs)
                    delta = tau / (eps.square().mean(dim=self.dims, keepdim=True) + 1e-6)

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
    ):
        super().__init__()

        # Persistent buffers
        self.register_buffer("y", y)
        self.register_buffer("std", torch.as_tensor(std))
        self.register_buffer("gamma", torch.as_tensor(gamma))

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
            hanning_3d(t, h, w).unsqueeze(0).unsqueeze(2),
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

    def get_rank_range(self, total_patches: int) -> Tuple[int, int]:
        n_local = math.ceil(total_patches / self.world_size)
        start = self.rank * n_local
        end = min(start + n_local, total_patches)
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
                day_of_year,
                second_of_day,
                lon,
                condition,
                class_labels,
                force_fp32,
            )

            x_ = (x - sigma * eps) / mu

            # Likelihood (Gaussian, deterministic A)
            err = y_obs - x_[mask]
            var = std_obs**2 + self.gamma * (sigma / mu) ** 2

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

        total_patches = x_p.shape[0]
        start, end = self.get_rank_range(total_patches)

        # Local slices
        x_l = x_p[start:end]
        lon_l = lon_p[start:end]
        doy_l = doy_p[start:end]
        sod_l = sod_p[start:end]
        y_l = y_p[start:end]
        std_l = std_p[start:end]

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

            mask = y_b != 0
            if not mask.any():
                eps_chunks.append(
                    self.score_net(
                        x_b, t_b, doy_b, sod_b, lon_b,
                        condition, class_labels, force_fp32
                    ).detach()
                )
                continue

            eps_b = self.batched_call(
                x_b,
                t_b,
                doy_b,
                sod_b,
                lon_b,
                mask,
                y_b[mask],
                std_b[mask],
                condition,
                class_labels,
                force_fp32,
            ).detach()

            eps_chunks.append(eps_b)

        eps_local = torch.cat(eps_chunks, dim=0)

        # -----------------------------------------------------------------
        # Distributed gather (reuse buffer)
        # -----------------------------------------------------------------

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

        return eps
