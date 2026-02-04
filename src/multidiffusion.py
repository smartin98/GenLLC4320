import torch
import numpy as np
from scipy.signal.windows import kaiser_bessel_derived

def get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w):
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    return out_T, out_H, out_W

def extract_patches_from_2dspatial(coords, t, h, w, s_t, s_h, s_w, T):
    """
    coords: (B, H, W)
    t,h,w: same patch sizes as video (T patch influences repetition only)
    s_t,s_h,s_w: strides
    T: total time dimension of video (to compute out_T)
    Returns:
        (B*out_T*out_H*out_W, h, w)
    """
    B, H, W = coords.shape
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    # (B, out_H, out_W, h, w)
    patches = coords.as_strided(
        size   = (B, out_H, out_W, h, w),
        stride = (
            coords.stride(0),
            coords.stride(1) * s_h,
            coords.stride(2) * s_w,
            coords.stride(1),
            coords.stride(2),
        )
    )
    # Expand along time index
    patches = patches.unsqueeze(1).expand(B, out_T, out_H, out_W, h, w)
    return patches.reshape(B * out_T * out_H * out_W, h, w)

def extract_time_patches(times, t, s_t, out_H, out_W):
    """
    times: (B, T)
    Returns:
        (B*out_T*out_H*out_W, t)
    """
    B, T = times.shape
    out_T = (T - t) // s_t + 1
    # (B, out_T, t) via as_strided
    patches = times.as_strided(
        size   = (B, out_T, t),
        stride = (
            times.stride(0),
            times.stride(1) * s_t,
            times.stride(1),
        )
    )
    # replicate across spatial tile count
    patches = patches.unsqueeze(2).unsqueeze(3)  # (B, out_T, 1, 1, t)
    patches = patches.expand(B, out_T, out_H, out_W, t)
    return patches.reshape(B * out_T * out_H * out_W, t)

def hanning_3d(t, h, w, s_t, device=None, dtype=None):
    """Create 3D Hanning window for blending overlapping patches. In time just use center s_t frames no blending (top hat window).
    
    Returns:
        window: (t, h, w) tensor with separable Hanning window
    """
    if s_t % 2  == 0:
        raise ValueError("s_t must be odd.")
    # wt = torch.hann_window(t, dtype=dtype, device=device, periodic=False)
    wt = torch.zeros(t, dtype=dtype, device=device)
    if s_t > 1:
        half_size = (s_t - 1) // 2
        wt[(t // 2 - half_size):(t // 2 + half_size + 1):] = 1.0
    else:
        wt[t // 2] = 1.0

    # wh = torch.from_numpy(kaiser_bessel_derived(h, 1 * np.pi)).to(dtype).to(device)
    # ww = torch.from_numpy(kaiser_bessel_derived(w, 1 * np.pi)).to(dtype).to(device)
    wh = torch.hann_window(h, dtype=dtype, device=device, periodic=False)
    ww = torch.hann_window(w, dtype=dtype, device=device, periodic=False)
    win = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
    return win   # shape (t, h, w)

def extract_3d_patches(x, t, h, w, s_t, s_h, s_w):
    """Extract 3D patches from video tensor.
    
    Returns patches in order: batch, time, height, width
    Shape: (B * out_T * out_H * out_W, t, C, h, w)
    """
    B, T, C, H, W = x.shape
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    
    patches = x.as_strided(
        size = (B, out_T, out_H, out_W, C, t, h, w),
        stride = (
            x.stride(0),
            x.stride(1) * s_t,
            x.stride(3) * s_h,
            x.stride(4) * s_w,
            x.stride(2),
            x.stride(1),
            x.stride(3),
            x.stride(4),
        )
    )
    patches = patches.permute(0, 1, 2, 3, 5, 4, 6, 7)
    return patches.reshape(B * out_T * out_H * out_W, t, C, h, w)

def fold_3d_patches(patches, window, 
                    B, C, T, H, W, t, h, w, s_t, s_h, s_w):
    """Fold patches back into full tensor with window blending.
    
    patches: (B * out_T * out_H * out_W, t, C, h, w)
    window: (t, h, w) - 3D Hanning window created by hanning_3d()
    Expects patches in order: batch, time, height, width
    """
    out = torch.zeros((B, T, C, H, W), dtype=patches.dtype, device=patches.device)
    norm = torch.zeros_like(out)
    
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1

    # Ensure window is shape (t, h, w)
    if window.dim() == 5:
        window = window.squeeze(0).squeeze(1)  # Remove batch and channel dims
    elif window.dim() == 4:
        window = window.squeeze(0)  # Remove batch dim
    
    # window is now (t, h, w) - use it directly!
    # Add channel dimension for broadcasting: (t, 1, h, w)
    per_patch_window = window.unsqueeze(1)

    idx = 0
    for b in range(B):
        for ti in range(out_T):
            for hi in range(out_H):
                for wi in range(out_W):
                    pt0 = ti * s_t
                    ph0 = hi * s_h
                    pw0 = wi * s_w

                    # Apply window and accumulate
                    # patches[idx] has shape (t, C, h, w)
                    # per_patch_window has shape (t, 1, h, w)
                    per_patch_window = window.unsqueeze(1)
                    if ti == 0: # near beginning
                        per_patch_window[:t // 2] = 1.0
                    elif ti == out_T - 1:
                        per_patch_window[t // 2:] = 1.0
                        
                    patch = patches[idx] * per_patch_window  # (t, C, h, w)
                    
                    out[b, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += patch
                    norm[b, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += per_patch_window
                    idx += 1

    out = out / (norm + 1e-8)
    return out

def extract_conditionings(
    ds_surf,
    ds_fluxes,
    normalisations,
    channels,
    condition_channels,
    i0, j0, t0,
    T, H, W,
    t, h, w,
    s_t, s_h, s_w,
    t_mean_window=12,
    B=1,
    return_patch_channel_arrays: bool = False,
):
    """Extract conditioning variables for multidiffusion inference.
    
    NOW RETURNS: (B, n_patches_per_sample, t, ...) to match patch ordering
    """
    from src.dataloaders import day_of_year, second_of_day
    
    # Calculate number of patches PER SAMPLE
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    n_patches_per_sample = out_T * out_H * out_W
    
    # Initialize with BATCH dimension first
    conditionings = np.zeros((B, n_patches_per_sample, t, len(condition_channels)), dtype=np.float32)
    theta_means = np.zeros((B, n_patches_per_sample, t), dtype=np.float32)
    salt_means = np.zeros((B, n_patches_per_sample, t), dtype=np.float32)
    if return_patch_channel_arrays:
        patch_channel_arrays = np.full((B, n_patches_per_sample, t, len(channels), 256, 256), 
                                       np.nan, dtype=np.float32)
    doy_list = []
    sod_list = []
    
    data = ds_surf.isel(
        k=0,
        i=slice(i0, i0 + W),
        j=slice(j0, j0 + H),
        time=slice(t0, t0 + T * t_mean_window)
    ).coarsen({'time': t_mean_window}).mean().load()
    
    data_fluxes = ds_fluxes.isel(
        i=slice(i0, i0 + W),
        j=slice(j0, j0 + H),
        time=slice(t0, t0 + T * t_mean_window)
    ).coarsen({'time': t_mean_window}).mean().load()
    
    patch_times = data['time'].values
    
    # Iterate in SAME order as extract_3d_patches: batch, time, height, width
    for b in range(B):
        batch_doy = []
        batch_sod = []
        patch_idx = 0
        
        for ti in range(out_T):
            for hi in range(out_H):
                for wi in range(out_W):
                    pt_center = ti * s_t + t // 2
                    ph_center = hi * s_h + h // 2
                    pw_center = wi * s_w + w // 2
                    
                    avg_h_start = max(0, ph_center - 128)
                    avg_h_end = min(H, ph_center + 128)
                    avg_w_start = max(0, pw_center - 128)
                    avg_w_end = min(W, pw_center + 128)
                    
                    pt_start = ti * s_t
                    pt_end = pt_start + t
                    
                    patch_datetimes = patch_times[pt_start:pt_end]
                    batch_doy.append(day_of_year(patch_datetimes))
                    batch_sod.append(second_of_day(patch_datetimes))
                    
                    region_data = data.isel(
                        time=slice(pt_start, pt_end),
                        i=slice(avg_w_start, avg_w_end),
                        j=slice(avg_h_start, avg_h_end)
                    )
                    
                    for local_t in range(t):
                        global_t = pt_start + local_t
                        
                        region_fluxes = data_fluxes.isel(
                            time=global_t,
                            i=slice(avg_w_start, avg_w_end),
                            j=slice(avg_h_start, avg_h_end)
                        )
                        
                        # Calculate means
                        if 'Theta' in channels or 'Theta' in condition_channels:
                            theta_mean = float(region_data['Theta'].isel(time=local_t).coarsen(
                                {'i': 48, 'j': 48}, boundary='trim'
                            ).mean().mean())
                            theta_means[b, patch_idx, local_t] = theta_mean
                        
                        if 'Salt' in channels or 'Salt' in condition_channels:
                            salt_mean = float(region_data['Salt'].isel(time=local_t).coarsen(
                                {'i': 48, 'j': 48}, boundary='trim'
                            ).mean().mean())
                            salt_means[b, patch_idx, local_t] = salt_mean
                        
                        # Calculate conditioning values
                        for c, channel in enumerate(condition_channels):
                            if channel == 'Eta_superinertial':
                                eta = region_data['Eta'].isel(time=local_t).values
                                eta_sub = region_data['Eta_subinertial'].isel(time=local_t).values
                                value = np.nanmean(eta - eta_sub)
                            elif channel == 'Theta':
                                theta = region_data['Theta'].isel(time=local_t).values
                                value = np.nanmean(theta - theta_mean)
                            elif channel == 'Salt':
                                salt = region_data['Salt'].isel(time=local_t).values
                                value = np.nanmean(salt - salt_mean)
                            elif channel == 'oceQsw':
                                qsw = region_fluxes['oceQsw'].values
                                value = np.nanmean(np.log(1 - qsw))
                            elif channel in region_data:
                                value = np.nanmean(region_data[channel].isel(time=local_t).values)
                            elif channel in region_fluxes:
                                value = np.nanmean(region_fluxes[channel].values)
                            else:
                                value = 0.0
                            
                            # Normalize
                            if channel in ['Theta', 'Salt']:
                                conditionings[b, patch_idx, local_t, c] = value / normalisations[channel]['std']
                            else:
                                conditionings[b, patch_idx, local_t, c] = (
                                    value - normalisations[channel]['mean']
                                ) / normalisations[channel]['std']
                        
                        if return_patch_channel_arrays:
                            pass
                    
                    patch_idx += 1
        
        doy_list.append(np.stack(batch_doy, axis=0))
        sod_list.append(np.stack(batch_sod, axis=0))
    
    # Stack batch dimension
    doy = np.stack(doy_list, axis=0)
    sod = np.stack(sod_list, axis=0)
    
    # Reshape to (B * n_patches_per_sample, t, ...) to match model input
    conditionings = conditionings.reshape(B * n_patches_per_sample, t, len(condition_channels))
    theta_means = theta_means.reshape(B * n_patches_per_sample, t)
    salt_means = salt_means.reshape(B * n_patches_per_sample, t)
    doy = doy.reshape(B * n_patches_per_sample, t)
    sod = sod.reshape(B * n_patches_per_sample, t)
    
    # Convert to torch tensors
    conditionings = torch.from_numpy(conditionings).float()
    theta_means = torch.from_numpy(theta_means).float()
    salt_means = torch.from_numpy(salt_means).float()
    doy = torch.from_numpy(doy).float()
    sod = torch.from_numpy(sod).float()
    
    if return_patch_channel_arrays:
        patch_channel_arrays = patch_channel_arrays.reshape(
            B * n_patches_per_sample, t, len(channels), h, w
        )
        patch_channel_arrays = torch.from_numpy(patch_channel_arrays).float()
        return conditionings, theta_means, salt_means, doy, sod, patch_channel_arrays
    
    return conditionings, theta_means, salt_means, doy, sod

def rescale_and_unpatchify(
    x,
    patch_means,
    patch_stds,
    T, H, W,
    t, h, w,
    s_t, s_h, s_w,
):
    """Rescale and unpatchify with proper patch ordering."""
    B, T_in, C, H_in, W_in = x.shape
    device = x.device
    dtype = x.dtype
    
    # Patchify - returns (B * out_T * out_H * out_W, t, C, h, w)
    x_patchified = extract_3d_patches(x, t, h, w, s_t, s_h, s_w)
    
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    n_patches_per_sample = out_T * out_H * out_W
    
    # Ensure proper device/dtype
    if not isinstance(patch_means, torch.Tensor):
        patch_means = torch.from_numpy(patch_means).to(device=device, dtype=dtype)
    else:
        patch_means = patch_means.to(device=device, dtype=dtype)
    
    if not isinstance(patch_stds, torch.Tensor):
        patch_stds = torch.from_numpy(patch_stds).to(device=device, dtype=dtype)
    else:
        patch_stds = patch_stds.to(device=device, dtype=dtype)
    
    # Reshape for broadcasting: (B * n_patches, t, C, 1, 1)
    patch_means = patch_means.view(B * n_patches_per_sample, t, C, 1, 1)
    patch_stds = patch_stds.view(B * n_patches_per_sample, t, C, 1, 1)
    
    # Rescale
    x_rescaled = x_patchified * patch_stds + patch_means
    
    # Create window once
    window = hanning_3d(t, h, w, s_t, device=device, dtype=dtype)
    
    # Unpatchify
    output = fold_3d_patches(
        x_rescaled, window,
        B, C, T, H, W,
        t, h, w,
        s_t, s_h, s_w,
    )
    
    return output


# import torch
# import numpy as np

# def get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w):
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
#     return out_T, out_H, out_W

# def extract_patches_from_2dspatial(coords, t, h, w, s_t, s_h, s_w, T):
#     """
#     coords: (B, H, W)
#     t,h,w: same patch sizes as video (T patch influences repetition only)
#     s_t,s_h,s_w: strides
#     T: total time dimension of video (to compute out_T)
#     Returns:
#         (B*out_T*out_H*out_W, h, w)
#     """
#     B, H, W = coords.shape
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
#     # (B, out_H, out_W, h, w)
#     patches = coords.as_strided(
#         size   = (B, out_H, out_W, h, w),
#         stride = (
#             coords.stride(0),
#             coords.stride(1) * s_h,
#             coords.stride(2) * s_w,
#             coords.stride(1),
#             coords.stride(2),
#         )
#     )
#     # Expand along time index
#     patches = patches.unsqueeze(1).expand(B, out_T, out_H, out_W, h, w)
#     return patches.reshape(B * out_T * out_H * out_W, h, w)

# def extract_time_patches(times, t, s_t, out_H, out_W):
#     """
#     times: (B, T)
#     Returns:
#         (B*out_T*out_H*out_W, t)
#     """
#     B, T = times.shape
#     out_T = (T - t) // s_t + 1
#     # (B, out_T, t) via as_strided
#     patches = times.as_strided(
#         size   = (B, out_T, t),
#         stride = (
#             times.stride(0),
#             times.stride(1) * s_t,
#             times.stride(1),
#         )
#     )
#     # replicate across spatial tile count
#     patches = patches.unsqueeze(2).unsqueeze(3)  # (B, out_T, 1, 1, t)
#     patches = patches.expand(B, out_T, out_H, out_W, t)
#     return patches.reshape(B*out_T*out_H*out_W, t)

# def get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w):
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
#     return out_T, out_H, out_W

# def hanning_3d(t, h, w, device=None, dtype=None):
#     wt = torch.hann_window(t, dtype=dtype, device=device, periodic=False)
#     # wt = torch.zeros(t, dtype=dtype, device=device)
#     # wt[t // 2] = 1.0
#     wh = torch.hann_window(h, dtype=dtype, device=device, periodic=False)
#     ww = torch.hann_window(w, dtype=dtype, device=device, periodic=False)
#     win = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
#     return win   # shape (t, h, w)

# def extract_3d_patches(x, t, h, w, s_t, s_h, s_w):
#     """Extract 3D patches from video tensor.
    
#     Returns patches in order: batch, time, height, width
#     Shape: (B * out_T * out_H * out_W, t, C, h, w)
#     """
#     B, T, C, H, W = x.shape
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
    
#     patches = x.as_strided(
#         size = (B, out_T, out_H, out_W, C, t, h, w),
#         stride = (
#             x.stride(0),
#             x.stride(1) * s_t,
#             x.stride(3) * s_h,
#             x.stride(4) * s_w,
#             x.stride(2),
#             x.stride(1),
#             x.stride(3),
#             x.stride(4),
#         )
#     )
#     patches = patches.permute(0, 1, 2, 3, 5, 4, 6, 7)
#     return patches.reshape(B * out_T * out_H * out_W, t, C, h, w)

# def fold_3d_patches(patches, window, 
#                     B, C, T, H, W, t, h, w, s_t, s_h, s_w):
#     """Fold patches back into full tensor with window blending.
    
#     patches: (B * out_T * out_H * out_W, t, C, h, w)
#     Expects patches in order: batch, time, height, width
#     """
#     out = torch.zeros((B, T, C, H, W), dtype=patches.dtype, device=patches.device)
#     norm = torch.zeros_like(out)
    
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1

#     # Extract spatial and temporal windows
#     wt = torch.hann_window(t, dtype=patches.dtype, device=patches.device, periodic=False)
#     spatial_full = window.squeeze(0).squeeze(1) if window.dim() == 5 else window.squeeze(0).squeeze(2)
#     spatial2d = (spatial_full / (wt[:, None, None] + 1e-12)).mean(dim=0)
#     mid = t // 2

#     idx = 0
#     # CRITICAL: Iterate in the SAME order as extract_3d_patches flattens
#     for b in range(B):
#         for ti in range(out_T):
#             for hi in range(out_H):
#                 for wi in range(out_W):
#                     pt0 = ti * s_t
#                     ph0 = hi * s_h
#                     pw0 = wi * s_w

#                     # Build time weights with edge handling
#                     if ti == 0:
#                         time_w = wt.clone()
#                         time_w[: mid + 1] = 1.0
#                     elif ti == (out_T - 1):
#                         time_w = wt.clone()
#                         time_w[mid :] = 1.0
#                     else:
#                         time_w = wt

#                     # Combine spatial and temporal windows: (t, h, w)
#                     per_patch_window = time_w.view(t, 1, 1) * spatial2d.view(1, h, w)
#                     # Expand for channel dimension: (t, 1, h, w)
#                     per_patch_window = per_patch_window.unsqueeze(1)

#                     # Apply window and accumulate
#                     # patches[idx] has shape (t, C, h, w)
#                     # per_patch_window has shape (t, 1, h, w)
#                     patch = patches[idx] * per_patch_window  # (t, C, h, w)
                    
#                     out[b, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += patch
#                     norm[b, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += per_patch_window
#                     idx += 1

#     out = out / (norm + 1e-8)
#     return out

# def extract_conditionings(
#     ds_surf,
#     ds_fluxes,
#     normalisations,
#     channels,
#     condition_channels,
#     i0, j0, t0,
#     T, H, W,
#     t, h, w,
#     s_t, s_h, s_w,
#     t_mean_window=12,
#     B=1,  # Added batch dimension parameter
#     return_patch_channel_arrays: bool = False,
# ):
#     """Extract conditioning variables for multidiffusion inference.
    
#     NOW RETURNS: (B, n_patches_per_sample, t, ...) to match patch ordering
#     """
#     from src.dataloaders import day_of_year, second_of_day
    
#     # Calculate number of patches PER SAMPLE
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
#     n_patches_per_sample = out_T * out_H * out_W
    
#     # Initialize with BATCH dimension first
#     conditionings = np.zeros((B, n_patches_per_sample, t, len(condition_channels)), dtype=np.float32)
#     theta_means = np.zeros((B, n_patches_per_sample, t), dtype=np.float32)
#     salt_means = np.zeros((B, n_patches_per_sample, t), dtype=np.float32)
#     if return_patch_channel_arrays:
#         patch_channel_arrays = np.full((B, n_patches_per_sample, t, len(channels), 256, 256), 
#                                        np.nan, dtype=np.float32)
#     doy_list = []
#     sod_list = []
    
#     data = ds_surf.isel(
#         k=0,
#         i=slice(i0, i0 + W),
#         j=slice(j0, j0 + H),
#         time=slice(t0, t0 + T * t_mean_window)
#     ).coarsen({'time': t_mean_window}).mean().load()
    
#     data_fluxes = ds_fluxes.isel(
#         i=slice(i0, i0 + W),
#         j=slice(j0, j0 + H),
#         time=slice(t0, t0 + T * t_mean_window)
#     ).coarsen({'time': t_mean_window}).mean().load()
    
#     patch_times = data['time'].values
    
#     # Iterate in SAME order as extract_3d_patches: batch, time, height, width
#     for b in range(B):  # Added batch loop
#         batch_doy = []
#         batch_sod = []
#         patch_idx = 0
        
#         for ti in range(out_T):
#             for hi in range(out_H):
#                 for wi in range(out_W):
#                     pt_center = ti * s_t + t // 2
#                     ph_center = hi * s_h + h // 2
#                     pw_center = wi * s_w + w // 2
                    
#                     avg_h_start = max(0, ph_center - 128)
#                     avg_h_end = min(H, ph_center + 128)
#                     avg_w_start = max(0, pw_center - 128)
#                     avg_w_end = min(W, pw_center + 128)
                    
#                     pt_start = ti * s_t
#                     pt_end = pt_start + t
                    
#                     patch_datetimes = patch_times[pt_start:pt_end]
#                     batch_doy.append(day_of_year(patch_datetimes))
#                     batch_sod.append(second_of_day(patch_datetimes))
                    
#                     region_data = data.isel(
#                         time=slice(pt_start, pt_end),
#                         i=slice(avg_w_start, avg_w_end),
#                         j=slice(avg_h_start, avg_h_end)
#                     )
                    
#                     for local_t in range(t):
#                         global_t = pt_start + local_t
                        
#                         region_fluxes = data_fluxes.isel(
#                             time=global_t,
#                             i=slice(avg_w_start, avg_w_end),
#                             j=slice(avg_h_start, avg_h_end)
#                         )
                        
#                         # Calculate means
#                         if 'Theta' in channels or 'Theta' in condition_channels:
#                             theta_mean = float(region_data['Theta'].isel(time=local_t).coarsen(
#                                 {'i': 48, 'j': 48}, boundary='trim'
#                             ).mean().mean())
#                             theta_means[b, patch_idx, local_t] = theta_mean
                        
#                         if 'Salt' in channels or 'Salt' in condition_channels:
#                             salt_mean = float(region_data['Salt'].isel(time=local_t).coarsen(
#                                 {'i': 48, 'j': 48}, boundary='trim'
#                             ).mean().mean())
#                             salt_means[b, patch_idx, local_t] = salt_mean
                        
#                         # Calculate conditioning values
#                         for c, channel in enumerate(condition_channels):
#                             if channel == 'Eta_superinertial':
#                                 eta = region_data['Eta'].isel(time=local_t).values
#                                 eta_sub = region_data['Eta_subinertial'].isel(time=local_t).values
#                                 value = np.nanmean(eta - eta_sub)
#                             elif channel == 'Theta':
#                                 theta = region_data['Theta'].isel(time=local_t).values
#                                 value = np.nanmean(theta - theta_mean)
#                             elif channel == 'Salt':
#                                 salt = region_data['Salt'].isel(time=local_t).values
#                                 value = np.nanmean(salt - salt_mean)
#                             elif channel == 'oceQsw':
#                                 qsw = region_fluxes['oceQsw'].values
#                                 value = np.nanmean(np.log(1 - qsw))
#                             elif channel in region_data:
#                                 value = np.nanmean(region_data[channel].isel(time=local_t).values)
#                             elif channel in region_fluxes:
#                                 value = np.nanmean(region_fluxes[channel].values)
#                             else:
#                                 value = 0.0
                            
#                             # Normalize
#                             if channel in ['Theta', 'Salt']:
#                                 conditionings[b, patch_idx, local_t, c] = value / normalisations[channel]['std']
#                             else:
#                                 conditionings[b, patch_idx, local_t, c] = (
#                                     value - normalisations[channel]['mean']
#                                 ) / normalisations[channel]['std']
                        
#                         # Handle patch_channel_arrays if needed
#                         if return_patch_channel_arrays:
#                             # ... (same logic but with [b, patch_idx, ...] indexing)
#                             pass
                    
#                     patch_idx += 1
        
#         doy_list.append(np.stack(batch_doy, axis=0))
#         sod_list.append(np.stack(batch_sod, axis=0))
    
#     # Stack batch dimension
#     doy = np.stack(doy_list, axis=0)  # (B, n_patches_per_sample, t)
#     sod = np.stack(sod_list, axis=0)
    
#     # Reshape to (B * n_patches_per_sample, t, ...) to match model input
#     conditionings = conditionings.reshape(B * n_patches_per_sample, t, len(condition_channels))
#     theta_means = theta_means.reshape(B * n_patches_per_sample, t)
#     salt_means = salt_means.reshape(B * n_patches_per_sample, t)
#     doy = doy.reshape(B * n_patches_per_sample, t)
#     sod = sod.reshape(B * n_patches_per_sample, t)
    
#     # Convert to torch tensors
#     conditionings = torch.from_numpy(conditionings).float()
#     theta_means = torch.from_numpy(theta_means).float()
#     salt_means = torch.from_numpy(salt_means).float()
#     doy = torch.from_numpy(doy).float()
#     sod = torch.from_numpy(sod).float()
    
#     if return_patch_channel_arrays:
#         patch_channel_arrays = patch_channel_arrays.reshape(
#             B * n_patches_per_sample, t, len(channels), h, w
#         )
#         patch_channel_arrays = torch.from_numpy(patch_channel_arrays).float()
#         return conditionings, theta_means, salt_means, doy, sod, patch_channel_arrays
    
#     return conditionings, theta_means, salt_means, doy, sod

# def rescale_and_unpatchify(
#     x,
#     patch_means,
#     patch_stds,
#     T, H, W,
#     t, h, w,
#     s_t, s_h, s_w,
# ):
#     """Rescale and unpatchify with proper patch ordering."""
#     B, T_in, C, H_in, W_in = x.shape
#     device = x.device
#     dtype = x.dtype
    
#     # Patchify - returns (B * out_T * out_H * out_W, t, C, h, w)
#     x_patchified = extract_3d_patches(x, t, h, w, s_t, s_h, s_w)
    
#     out_T = (T - t) // s_t + 1
#     out_H = (H - h) // s_h + 1
#     out_W = (W - w) // s_w + 1
#     n_patches_per_sample = out_T * out_H * out_W
    
#     # Ensure proper device/dtype
#     if not isinstance(patch_means, torch.Tensor):
#         patch_means = torch.from_numpy(patch_means).to(device=device, dtype=dtype)
#     else:
#         patch_means = patch_means.to(device=device, dtype=dtype)
    
#     if not isinstance(patch_stds, torch.Tensor):
#         patch_stds = torch.from_numpy(patch_stds).to(device=device, dtype=dtype)
#     else:
#         patch_stds = patch_stds.to(device=device, dtype=dtype)
    
#     # Reshape for broadcasting: (B * n_patches, t, C, 1, 1)
#     patch_means = patch_means.view(B * n_patches_per_sample, t, C, 1, 1)
#     patch_stds = patch_stds.view(B * n_patches_per_sample, t, C, 1, 1)
    
#     # Rescale
#     x_rescaled = x_patchified * patch_stds + patch_means
    
#     # Create window
#     from src.multidiffusion import hanning_3d
#     window = hanning_3d(t, h, w, device=device, dtype=dtype)
#     window = window.unsqueeze(0).unsqueeze(2)
    
#     # Unpatchify
#     output = fold_3d_patches(
#         x_rescaled, window,
#         B, C, T, H, W,
#         t, h, w,
#         s_t, s_h, s_w,
#     )
    
#     return output