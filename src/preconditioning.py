# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Preconditioning schemes used in the paper"Elucidating the Design Space of 
Diffusion-Based Generative Models".
"""

import importlib
from dataclasses import dataclass
from typing import List, Literal, Tuple, Union

import numpy as np
import nvtx
import torch

from physicsnemo.models.meta import ModelMetaData
from physicsnemo.models.module import Module

network_module = importlib.import_module("src.models")

### adaptation of EDM preconditioning for video diffusion: ####

@dataclass
class EDMVideoPrecondMetaData(ModelMetaData):
    """EDMPrecond meta data"""

    name: str = "EDMVideoPrecond"
    # Optimization
    jit: bool = False
    cuda_graphs: bool = False
    amp_cpu: bool = False
    amp_gpu: bool = True
    torch_fx: bool = False
    # Data type
    bf16: bool = False
    # Inference
    onnx: bool = False
    # Physics informed
    func_torch: bool = False
    auto_grad: bool = False


class EDMVideoPrecond(Module):
    """
    Improved preconditioning proposed in the paper "Elucidating the Design Space of
    Diffusion-Based Generative Models" (EDM)

    Parameters
    ----------
    img_resolution : int
        Image resolution.
    img_channels : int
        Number of color channels (for both input and output). If your model
        requires a different number of input or output chanels,
        override this by passing either of the optional
        img_in_channels or img_out_channels args
    label_dim : int
        Number of class labels, 0 = unconditional, by default 0.
    use_fp16 : bool
        Execute the underlying model at FP16 precision?, by default False.
    sigma_min : float
        Minimum supported noise level, by default 0.0.
    sigma_max : float
        Maximum supported noise level, by default inf.
    sigma_data : float
        Expected standard deviation of the training data, by default 0.5.
    model_type :str
        Class name of the underlying model, by default "DhariwalUNet".
    img_in_channels: int
        Optional setting for when number of input channels =/= number of output
        channels. If set, will override img_channels for the input
        This is useful in the case of additional (conditional) channels
    img_out_channels: int
        Optional setting for when number of input channels =/= number of output
        channels. If set, will override img_channels for the output
    **model_kwargs : dict
        Keyword arguments for the underlying model.

    Note
    ----
    Reference: Karras, T., Aittala, M., Aila, T. and Laine, S., 2022. Elucidating the
    design space of diffusion-based generative models. Advances in Neural Information
    Processing Systems, 35, pp.26565-26577.
    """

    def __init__(
        self,
        img_resolution,
        img_channels,
        label_dim=0,
        use_fp16=False,
        sigma_min=0.0,
        sigma_max=float("inf"),
        sigma_data=0.5,
        model_type="DhariwalUNetVideo",
        img_in_channels=None,
        img_out_channels=None,
        **model_kwargs,
    ):
        super().__init__(meta=EDMVideoPrecondMetaData)
        self.img_resolution = img_resolution
        if img_in_channels is not None:
            img_in_channels = img_in_channels
        else:
            img_in_channels = img_channels
        if img_out_channels is not None:
            img_out_channels = img_out_channels
        else:
            img_out_channels = img_channels

        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

        model_class = getattr(network_module, model_type)
        self.model = model_class(
            img_resolution=img_resolution,
            in_channels=img_in_channels,
            out_channels=img_out_channels,
            label_dim=label_dim,
            **model_kwargs,
        )  # TODO needs better handling

    def forward(
        self,
        x,
        sigma,
        condition=None,
        class_labels=None,
        force_fp32=False,
        **model_kwargs,
    ):
        x = x.to(torch.float32)
        B, T, C, H, W = x.shape
        sigma = sigma.to(torch.float32).reshape(B, T, 1, 1, 1)
        class_labels = (
            None
            if self.label_dim == 0
            else torch.zeros([1, T, self.label_dim], device=x.device)
            if class_labels is None
            else class_labels.to(torch.float32).reshape(B, T, self.label_dim)
        )
        dtype = (
            torch.float16
            if (self.use_fp16 and not force_fp32 and x.device.type == "cuda")
            else torch.float32
        )

        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log() / 4

        arg = c_in * x

        if condition is not None:
            arg = torch.cat([arg, condition], dim=2)
        

        F_x = self.model(
            arg.to(dtype),
            noise_labels = c_noise.flatten(1,4),
            class_labels=class_labels,
            **model_kwargs,
        )

        if (F_x.dtype != dtype) and not torch.is_autocast_enabled():
            raise ValueError(
                f"Expected the dtype to be {dtype}, but got {F_x.dtype} instead."
            )
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    @staticmethod
    def round_sigma(sigma: Union[float, List, torch.Tensor]):
        """
        Convert a given sigma value(s) to a tensor representation.

        Parameters
        ----------
        sigma : Union[float list, torch.Tensor]
            The sigma value(s) to convert.

        Returns
        -------
        torch.Tensor
            The tensor representation of the provided sigma value(s).
        """
        return torch.as_tensor(sigma)

class EDMVideoPrecondEmbeddings(Module):
    """
    Improved preconditioning proposed in the paper "Elucidating the Design Space of
    Diffusion-Based Generative Models" (EDM)

    Parameters
    ----------
    img_resolution : int
        Image resolution.
    img_channels : int
        Number of color channels (for both input and output). If your model
        requires a different number of input or output chanels,
        override this by passing either of the optional
        img_in_channels or img_out_channels args
    label_dim : int
        Number of class labels, 0 = unconditional, by default 0.
    use_fp16 : bool
        Execute the underlying model at FP16 precision?, by default False.
    sigma_min : float
        Minimum supported noise level, by default 0.0.
    sigma_max : float
        Maximum supported noise level, by default inf.
    sigma_data : float
        Expected standard deviation of the training data, by default 0.5.
    model_type :str
        Class name of the underlying model, by default "DhariwalUNet".
    img_in_channels: int
        Optional setting for when number of input channels =/= number of output
        channels. If set, will override img_channels for the input
        This is useful in the case of additional (conditional) channels
    img_out_channels: int
        Optional setting for when number of input channels =/= number of output
        channels. If set, will override img_channels for the output
    **model_kwargs : dict
        Keyword arguments for the underlying model.

    Note
    ----
    Reference: Karras, T., Aittala, M., Aila, T. and Laine, S., 2022. Elucidating the
    design space of diffusion-based generative models. Advances in Neural Information
    Processing Systems, 35, pp.26565-26577.
    """

    def __init__(
        self,
        img_resolution,
        img_channels,
        label_dim=0,
        use_fp16=False,
        sigma_min=0.0,
        sigma_max=float("inf"),
        sigma_data=0.5,
        model_type="DhariwalUNetVideo",
        img_in_channels=None,
        img_out_channels=None,
        **model_kwargs,
    ):
        super().__init__(meta=EDMVideoPrecondMetaData)
        self.img_resolution = img_resolution
        if img_in_channels is not None:
            img_in_channels = img_in_channels
        else:
            img_in_channels = img_channels
        if img_out_channels is not None:
            img_out_channels = img_out_channels
        else:
            img_out_channels = img_channels

        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

        model_class = getattr(network_module, model_type)
        self.model = model_class(
            img_resolution=img_resolution,
            in_channels=img_in_channels,
            out_channels=img_out_channels,
            label_dim=label_dim,
            **model_kwargs,
        )  # TODO needs better handling

    def forward(
        self,
        x,
        sigma,
        day_of_year,
        second_of_day,
        lon,
        condition=None,
        class_labels=None,
        force_fp32=False,
        **model_kwargs,
    ):
        x = x.to(torch.float32)
        B, T, C, H, W = x.shape
        sigma = sigma.to(torch.float32).reshape(B, T, 1, 1, 1)
        class_labels = (
            None
            if self.label_dim == 0
            else torch.zeros([1, T, self.label_dim], device=x.device)
            if class_labels is None
            else class_labels.to(torch.float32).reshape(B, T, self.label_dim)
        )
        dtype = (
            torch.float16
            if (self.use_fp16 and not force_fp32 and x.device.type == "cuda")
            else torch.float32
        )

        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log() / 4

        arg = c_in * x

        if condition is not None:
            arg = torch.cat([arg, condition], dim=2)
        

        F_x = self.model(
            arg.to(dtype),
            day_of_year = day_of_year,
            second_of_day = second_of_day,
            lon = lon,
            noise_labels = c_noise.flatten(1,4),
            class_labels=class_labels,
            **model_kwargs,
        )

        if (F_x.dtype != dtype) and not torch.is_autocast_enabled():
            raise ValueError(
                f"Expected the dtype to be {dtype}, but got {F_x.dtype} instead."
            )
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    @staticmethod
    def round_sigma(sigma: Union[float, List, torch.Tensor]):
        """
        Convert a given sigma value(s) to a tensor representation.

        Parameters
        ----------
        sigma : Union[float list, torch.Tensor]
            The sigma value(s) to convert.

        Returns
        -------
        torch.Tensor
            The tensor representation of the provided sigma value(s).
        """
        return torch.as_tensor(sigma)


class EDMVideoPrecondEmbeddingsMultiDiffusion(Module):
    def __init__(
        self,
        model: EDMVideoPrecondEmbeddings,
        T: int,
        H: int,
        W: int,
        t: int,
        h: int,
        w: int,
        s_t: int,
        s_h: int,
        s_w: int,
        max_batch_size: int = None,
    ):
        super().__init__(meta=EDMVideoPrecondMetaData)
        self.model = model
        self.T = T
        self.H = H
        self.W = W
        self.t = t
        self.h = h
        self.w = w
        self.s_t = s_t
        self.s_h = s_h
        self.s_w = s_w
        self.max_batch_size = max_batch_size
        from src.multidiffusion import get_patch_dims
        self.out_T, self.out_H, self.out_W = get_patch_dims(
            T, H, W, t, h, w, s_t, s_h, s_w
        )
        self.total_patches_per_sample = self.out_T * self.out_H * self.out_W

    def forward(
        self,
        x,
        sigma,
        day_of_year,
        second_of_day,
        lon,
        condition=None,
        class_labels=None,
        force_fp32=False,
        **model_kwargs,
    ):
        from src.multidiffusion import (
            extract_3d_patches,
            extract_patches_from_2dspatial,
            extract_time_patches,
            hanning_3d,
            fold_3d_patches,
        )

        B, T, C, H, W = x.shape
        device = x.device
        dtype = x.dtype
        
        # Patchify video - returns (B*out_T*out_H*out_W, t, C, h, w)
        x_patchified = extract_3d_patches(
            x, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w
        )

        # Patchify condition if present
        if condition is not None:
            condition_patchified = condition
            if condition_patchified.shape[0] != x_patchified.shape[0]:
                raise ValueError("Condition input should already be patchified, condition patchification is implemented in src.multidiffusion.py")
        else:
            condition_patchified = None

        # Patchify spatial embeddings - returns (B*out_T*out_H*out_W, h, w)
        lon_patchified = extract_patches_from_2dspatial(
            lon, self.t, self.h, self.w, self.s_t, self.s_h, self.s_w, T
        )

        # Patchify temporal embeddings - returns (B*out_T*out_H*out_W, t)
        doy_patchified = extract_time_patches(
            day_of_year, self.t, self.s_t, self.out_H, self.out_W
        )
        sod_patchified = extract_time_patches(
            second_of_day, self.t, self.s_t, self.out_H, self.out_W
        )

        # Expand class_labels if present
        if class_labels is not None:
            label_dim = class_labels.shape[2]
            class_labels_patchified = torch.stack([
                extract_time_patches(class_labels[:, :, ld], self.t, self.s_t, self.out_H, self.out_W)
                for ld in range(label_dim)
            ], dim=-1)  # (B*out_T*out_H*out_W, t, label_dim)
        else:
            class_labels_patchified = None

        # Process patches in batches
        total_patches = x_patchified.shape[0]
        outputs = []

        batch_size = self.max_batch_size if self.max_batch_size is not None else total_patches

        for start_idx in range(0, total_patches, batch_size):
            end_idx = min(start_idx + batch_size, total_patches)

            batch_x = x_patchified[start_idx:end_idx]
            batch_sigma = sigma.unsqueeze(0).repeat(end_idx-start_idx, self.t)
            batch_doy = doy_patchified[start_idx:end_idx]
            batch_sod = sod_patchified[start_idx:end_idx]
            batch_lon = lon_patchified[start_idx:end_idx]
            batch_condition = (
                condition_patchified[start_idx:end_idx]
                if condition_patchified is not None
                else None
            )
            batch_class_labels = (
                class_labels_patchified[start_idx:end_idx]
                if class_labels_patchified is not None
                else None
            )
            
            batch_output = self.model(
                x = batch_x,
                sigma = batch_sigma,
                day_of_year = batch_doy,
                second_of_day = batch_sod,
                lon = batch_lon,
                condition = batch_condition,
                class_labels = batch_class_labels,
                force_fp32 = force_fp32,
                **model_kwargs,
            )
            
            outputs.append(batch_output)

        # Concatenate all batch outputs - (B*patches, t, C, h, w)
        output_patchified = torch.cat(outputs, dim=0)

        # Create Hanning window for smooth blending
        window = hanning_3d(self.t, self.h, self.w, device=device, dtype=dtype)
        window = window.unsqueeze(0).unsqueeze(2)  # (1, t, 1, h, w)

        # Unpatchify
        output = fold_3d_patches(
            output_patchified,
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

        return output

    @staticmethod
    def round_sigma(sigma: Union[float, List, torch.Tensor]):
        return torch.as_tensor(sigma)

