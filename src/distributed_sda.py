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
    r"""Creates a score module for Gaussian inverse problems in a patched multi-diffusion setting.

    .. math:: p(y | x) = N(y | A(x), Σ)

    Note:
        This module returns :math:`-\sigma(t) s(x(t), t | y)`. (i.e. epsilon)
    """

    def __init__(
        self,
        y: Tensor, # dense, zero padded tensor for full domain containing instantaneous obs.
        std: Union[float, Tensor], # dense, zero padded tensor for full domain containing error std of instantaneous obs.
        score_net: nn.Module,
        gamma: Union[float, Tensor] = 1e-2,
        alpha: str = 'cos',
        eta: float = 1e-3,
        world_size: int = 1,
        rank: int = 0,
        t = 5, # patch temporal size
        h = 256, # patch height
        w = 256, # patch width
        s_t = 1, # temporal stride of patches
        s_h = 1, # height stride of patches
        s_w = 1,  # width stride of patches
        batch_per_gpu: int = 1, # max batch size per gpu
    ):
        super().__init__()

        self.register_buffer('y', y)
        self.register_buffer('std', torch.as_tensor(std))
        self.register_buffer('gamma', torch.as_tensor(gamma))

        self.y = y
        self.std = std
        self.score_net = score_net
        self.eta = eta
        self.gamma = gamma
        self.world_size = world_size
        self.rank = rank
        self.t = t
        self.h = h
        self.w = w
        self.s_t = s_t
        self.s_h = s_h
        self.s_w = s_w
        self.batch_per_gpu = batch_per_gpu

        if alpha == 'lin':
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == 'cos':
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == 'exp':
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError()
        
    def mu(self, t: Tensor) -> Tensor:
        return self.alpha(t)

    def sigma(self, t: Tensor) -> Tensor:
        return (1 - self.alpha(t) ** 2 + self.eta ** 2).sqrt()
    
    def get_rank_range(self, total_patches: int) ->  Tuple[int, int]:
        n_local = math.ceil(total_patches / self.world_size)
        start = self.rank * n_local
        end = min(start + n_local, total_patches)

        return start, end
    
    def batched_call(
            self, x: Tensor, 
            t: Tensor, 
            day_of_year: Tensor,
            second_of_day: Tensor,
            lon: Tensor,
            A: Callable,
            y: Tensor,
            std: Tensor,
            condition=None,
            class_labels=None,
            force_fp32=False,
            ) -> Tensor:
        mu, sigma = self.mu(t), self.sigma(t)

        with torch.enable_grad():
            x = x.detach().requires_grad_(True)

            eps = self.score_net(x, t, day_of_year, second_of_day, lon, condition, class_labels, force_fp32)

            x_ = (x - sigma * eps) / mu

            err = y - A(x_)
            var = std ** 2 + self.gamma * (sigma / mu) ** 2

            log_p = -(err ** 2 / var).sum() / 2

        s, = torch.autograd.grad(log_p, x)

        return eps - sigma * s

    def forward(
            self, 
            x: Tensor, # [B, T, C, H, W] input noisy patches
            t: Tensor, 
            day_of_year: Tensor,
            second_of_day: Tensor,
            lon: Tensor,
            condition=None,
            class_labels=None,
            force_fp32=False,
            ) -> Tensor:
        
        mu, sigma = self.mu(t), self.sigma(t)

        B, T, C, H, W = x.shape

        out_T = (T - self.t) // self.s_t + 1
        out_H = (H - self.h) // self.s_h + 1
        out_W = (W - self.w) // self.s_w + 1

        x_patchified = extract_3d_patches(x, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w) # [B * out_T * out_H * out_W, t, C, h, w]
        lon_patchified = extract_patches_from_2dspatial(lon, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w, T) # [B * out_H * out_W, h, w]
        doy_patchified = extract_time_patches(day_of_year, self.t, self.s_t, out_H, out_W) # [B*out_T*out_H*out_W, t]
        sod_patchified = extract_time_patches(second_of_day, self.t, self.s_t, out_H, out_W) # [B*out_T*out_H*out_W, t]

        total_patches = x_patchified.shape[0]
        start, end = self.get_rank_range(total_patches)

        x_local = x_patchified[start:end] # patches for this gpu
        lon_local = lon_patchified[start:end]
        doy_local = doy_patchified[start:end]
        sod_local = sod_patchified[start:end]

        # predict eps, batching if necessary
        eps_chunks = []
        for i in range(0, x_local.shape[0], self.batch_per_gpu):

            # STILL TO ADD: logic to create y, A, std for the batch from the global tensors...

            x_batch = x_local[i:i + self.batch_per_gpu]
            t_batch = t.expand(x_batch.shape[0])
            doy_batch = doy_local[i:i + self.batch_per_gpu]
            sod_batch = sod_local[i:i + self.batch_per_gpu]
            lon_batch = lon_local[i:i + self.batch_per_gpu]

            eps_batch = self.batched_call(
                x_batch,
                t_batch,
                doy_batch,
                sod_batch,
                lon_batch,
                A=self.A,
                y=self.y,
                std=self.std,
                condition=condition,
                class_labels=class_labels,
                force_fp32=force_fp32,
            ).detach()

            eps_chunks.append(eps_batch)

        eps = torch.cat(eps_chunks, dim=0)

        # Allocate full patch buffer
        eps_global = torch.zeros(
            (total_patches, *eps.shape[1:]),
            device=eps.device,
            dtype=eps.dtype
        )

        # Write only local patches
        eps_global[start:end] = eps

        # Sum across ranks to gather all patches, since each rank only wrote to its own patch region
        torch.distributed.all_reduce(eps_global, op=torch.distributed.ReduceOp.SUM)

        eps = eps_global

        # Create Hanning window for smooth blending
        window = hanning_3d(self.t, self.h, self.w, device=eps.device, dtype=eps.dtype)
        window = window.unsqueeze(0).unsqueeze(2)  # (1, t, 1, h, w)

        # Unpatchify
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