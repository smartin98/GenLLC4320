import torch
import numpy as np

def extract_3d_patches(x, t, h, w, s_t, s_h, s_w):
    
    B, T, C, H, W = x.shape
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    # build a strided view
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
    # Permute from (B, out_T, out_H, out_W, C, t, h, w) to (B, out_T, out_H, out_W, t, C, h, w)
    patches = patches.permute(0, 1, 2, 3, 5, 4, 6, 7)
    # Return in (B*patches, t, C, h, w) format to match model input (B, T, C, H, W)
    return patches.reshape(B * out_T * out_H * out_W, t, C, h, w)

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
    return patches.reshape(B*out_T*out_H*out_W, t)

def get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w):
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1
    return out_T, out_H, out_W

def hanning_3d(t, h, w, device=None, dtype=None):
    wt = torch.hann_window(t, dtype=dtype, device=device, periodic=False)
    wh = torch.hann_window(h, dtype=dtype, device=device, periodic=False)
    ww = torch.hann_window(w, dtype=dtype, device=device, periodic=False)
    win = wt[:, None, None] * wh[None, :, None] * ww[None, None, :]
    return win   # shape (t, h, w)

def fold_3d_patches(patches, window, 
                    B, C, T, H, W, t, h, w, s_t, s_h, s_w):
    """
    patches: (nPatches, t, C, h, w)
    window: (1, t, 1, h, w)  -- full 3D hann as created in rescale_and_unpatchify
    returns: (B, T, C, H, W)

    Special handling: for the first time patch (ti==0) use constant weight up to
    the temporal center then hann taper for the trailing half. For the last time
    patch (ti==out_T-1) use hann taper for the leading half then constant
    weight from the center to the end. Middle patches use the original hann.
    """
    # output accumulator + normalizer
    out   = torch.zeros((B, T, C, H, W), dtype=patches.dtype, device=patches.device)
    norm  = torch.zeros_like(out)
    # derive patch grid dims
    out_T = (T - t) // s_t + 1
    out_H = (H - h) // s_h + 1
    out_W = (W - w) // s_w + 1

    # Reconstruct 1D time hann used to build `window` and spatial 2D window
    wt = torch.hann_window(t, dtype=patches.dtype, device=patches.device, periodic=False)  # (t,)
    # spatial portion: extract and divide out time factor to get (h,w)
    # window is (1,t,1,h,w) -> squeeze to (t,h,w)
    spatial_full = window.squeeze(0).squeeze(1) if window.dim() == 5 else window.squeeze(0).squeeze(2)
    # spatial_full shape (t,h,w) = wt[:,None,None] * spatial2d
    spatial2d = (spatial_full / (wt[:, None, None] + 1e-12)).mean(dim=0)  # (h,w)

    mid = t // 2
    idx = 0
    for ti in range(out_T):
        for hi in range(out_H):
            for wi in range(out_W):
                pt0 = ti * s_t
                ph0 = hi * s_h
                pw0 = wi * s_w

                # build time weights depending on edge/middle patch
                if ti == 0:
                    # constant weight up to and including center, hann tapering after center
                    time_w = wt.clone()
                    time_w[: mid + 1] = 1.0
                    time_w[mid + 1 :] = wt[mid + 1 :].clone()
                elif ti == (out_T - 1):
                    # hann tapering up to center, then constant weight from center to end
                    time_w = wt.clone()
                    time_w[mid :] = 1.0
                    time_w[: mid] = wt[:mid].clone()
                else:
                    time_w = wt

                # assemble per-patch window: shape (1, t, 1, h, w) for broadcasting
                per_patch_window = time_w.view(1, t, 1, 1, 1) * spatial2d.view(1, 1, 1, h, w)

                # apply window to patch and accumulate
                patch = patches[idx] * per_patch_window  # patches[idx]: (t, C, h, w) -> broadcasts
                out[:, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += patch
                norm[:, pt0:pt0+t, :, ph0:ph0+h, pw0:pw0+w] += per_patch_window
                idx += 1

    # handle division by zero
    out = out / (norm + 1e-8)
    return out

def extract_conditionings(
    ds_surf,
    ds_fluxes,
    normalisations,
    channels,
    condition_channels,
    i0,
    j0,
    t0,
    T,
    H,
    W,
    t,
    h,
    w,
    s_t,
    s_h,
    s_w,
    t_mean_window=12,
):
    """
    Extract conditioning variables and patch means for multidiffusion inference.
    
    Args:
        ds_surf: xarray Dataset containing surface fields (Eta, Theta, Salt, etc.)
        ds_fluxes: xarray Dataset containing flux fields (oceQsw, oceTAUX, oceTAUY, etc.)
        normalisations: dict of normalization stats for each channel
        channels: list of channel names for the main output
        condition_channels: list of conditioning channel names
        i0, j0, t0: starting indices for the inference domain
        T, H, W: full domain size (time, height, width)
        t, h, w: patch sizes
        s_t, s_h, s_w: patch strides
        t_mean_window: temporal coarsening window applied upstream
    
    Returns:
        conditionings: (n_patches, t, n_condition_channels) - normalized conditioning values
        theta_means: (n_patches, t) - domain mean Theta values for each patch
        salt_means: (n_patches, t) - domain mean Salt values for each patch
        doy: (n_patches, t) - day of year for each patch time step
        sod: (n_patches, t) - second of day for each patch time step
    """
    from src.dataloaders import day_of_year, second_of_day
    
    # Calculate number of patches
    out_T, out_H, out_W = get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w)
    n_patches = out_T * out_H * out_W
    
    # Initialize output arrays
    conditionings = np.zeros((n_patches, t, len(condition_channels)), dtype=np.float32)
    theta_means = np.zeros((n_patches, t), dtype=np.float32)
    salt_means = np.zeros((n_patches, t), dtype=np.float32)
    doy_list = []
    sod_list = []
    
    # Load the full domain (with temporal coarsening applied)
    # Adjust time indices to account for coarsening
    t_start_coarse = t0 // t_mean_window
    t_end_coarse = (t0 + T) // t_mean_window
    
    # Load data with coarsening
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
    
    # Get time coordinates
    patch_times = data['time'].values
    
    # Iterate over patches
    patch_idx = 0
    for ti in range(out_T):
        for hi in range(out_H):
            for wi in range(out_W):
                # Calculate patch center indices
                pt_center = ti * s_t + t // 2
                ph_center = hi * s_h + h // 2
                pw_center = wi * s_w + w // 2
                
                # Define 256x256 region centered on patch center for averaging
                # Clamp to domain boundaries
                avg_h_start = max(0, ph_center - 128)
                avg_h_end = min(H, ph_center + 128)
                avg_w_start = max(0, pw_center - 128)
                avg_w_end = min(W, pw_center + 128)
                
                # Extract time slice for this patch
                pt_start = ti * s_t
                pt_end = pt_start + t
                
                # Get patch times
                patch_datetimes = patch_times[pt_start:pt_end]
                doy_list.append(day_of_year(patch_datetimes))
                sod_list.append(second_of_day(patch_datetimes))
                
                # Extract conditioning values and patch means for each time step
                for local_t in range(t):
                    global_t = pt_start + local_t
                    
                    # Extract 256x256 region for averaging
                    region_data = data.isel(
                        time=global_t,
                        i=slice(avg_w_start, avg_w_end),
                        j=slice(avg_h_start, avg_h_end)
                    )
                    
                    region_fluxes = data_fluxes.isel(
                        time=global_t,
                        i=slice(avg_w_start, avg_w_end),
                        j=slice(avg_h_start, avg_h_end)
                    )
                    
                    # Calculate patch means for Theta and Salt (before normalization)
                    if 'Theta' in channels or 'Theta' in condition_channels:
                        theta_mean = float(region_data['Theta'].coarsen(
                            {'i': 48, 'j': 48}, boundary='trim'
                        ).mean().mean())
                        theta_means[patch_idx, local_t] = theta_mean
                    
                    if 'Salt' in channels or 'Salt' in condition_channels:
                        salt_mean = float(region_data['Salt'].coarsen(
                            {'i': 48, 'j': 48}, boundary='trim'
                        ).mean().mean())
                        salt_means[patch_idx, local_t] = salt_mean
                    
                    # Calculate conditioning values (spatial averages)
                    for c, channel in enumerate(condition_channels):
                        if channel == 'Eta_superinertial':
                            # Calculate superinertial SSH
                            eta = region_data['Eta'].values
                            eta_sub = region_data['Eta_subinertial'].values
                            value = np.nanmean(eta - eta_sub)
                        elif channel == 'Theta':
                            # Remove domain mean and calculate average
                            theta = region_data['Theta'].values
                            value = np.nanmean(theta - theta_mean)
                        elif channel == 'Salt':
                            # Remove domain mean and calculate average
                            salt = region_data['Salt'].values
                            value = np.nanmean(salt - salt_mean)
                        elif channel == 'oceQsw':
                            # Log transform before normalization
                            qsw = region_fluxes['oceQsw'].values
                            value = np.nanmean(np.log(1 - qsw))
                        elif channel in region_data:
                            value = np.nanmean(region_data[channel].values)
                        elif channel in region_fluxes:
                            value = np.nanmean(region_fluxes[channel].values)
                        else:
                            value = 0.0
                        
                        # Normalize
                        if channel in ['Theta', 'Salt']:
                            conditionings[patch_idx, local_t, c] = value / normalisations[channel]['std']
                        else:
                            conditionings[patch_idx, local_t, c] = (
                                value - normalisations[channel]['mean']
                            ) / normalisations[channel]['std']
                
                patch_idx += 1
    
    # Convert to torch tensors
    conditionings = torch.from_numpy(conditionings).float()
    theta_means = torch.from_numpy(theta_means).float()
    salt_means = torch.from_numpy(salt_means).float()
    doy = torch.from_numpy(np.stack(doy_list, axis=0)).float()
    sod = torch.from_numpy(np.stack(sod_list, axis=0)).float()
    
    return conditionings, theta_means, salt_means, doy, sod


def rescale_and_unpatchify(
    x,
    patch_means,
    patch_stds,
    T,
    H,
    W,
    t,
    h,
    w,
    s_t,
    s_h,
    s_w,
):
    """
    Rescale NN predictions by patch-specific means and stds, then unpatchify.
    
    This function takes a large domain NN generation, patchifies it, rescales each
    patch by its corresponding mean and std, then unpatchifies using Hanning window
    blending as in EDMVideoPrecondEmbeddingsMultiDiffusion.
    
    Args:
        x: (B, T, C, H, W) - Large domain NN prediction
        patch_means: (n_patches, t, C) - Mean values for each patch, time, and channel
        patch_stds: (n_patches, t, C) - Std values for each patch, time, and channel
        T, H, W: full domain size (time, height, width)
        t, h, w: patch sizes
        s_t, s_h, s_w: patch strides
    
    Returns:
        output: (B, T, C, H, W) - Rescaled and unpatchified prediction
    """
    B, T, C, H, W = x.shape
    device = x.device
    dtype = x.dtype
    
    # Patchify the prediction - returns (B*out_T*out_H*out_W, t, C, h, w)
    x_patchified = extract_3d_patches(
        x, t, h, w, s_t, s_h, s_w
    )
    
    # Get patch dimensions
    out_T, out_H, out_W = get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w)
    n_patches_per_sample = out_T * out_H * out_W
    
    # Ensure patch_means and patch_stds are on the correct device
    if not isinstance(patch_means, torch.Tensor):
        patch_means = torch.from_numpy(patch_means).to(device=device, dtype=dtype)
    else:
        patch_means = patch_means.to(device=device, dtype=dtype)
    
    if not isinstance(patch_stds, torch.Tensor):
        patch_stds = torch.from_numpy(patch_stds).to(device=device, dtype=dtype)
    else:
        patch_stds = patch_stds.to(device=device, dtype=dtype)
    
    # Reshape patch_means and patch_stds to match patchified shape
    # From (n_patches, t, C) to (B*n_patches, t, C, 1, 1) for broadcasting
    patch_means = patch_means.view(B * n_patches_per_sample, t, C, 1, 1)
    patch_stds = patch_stds.view(B * n_patches_per_sample, t, C, 1, 1)
    
    # Rescale: multiply by std and add mean
    x_rescaled = x_patchified * patch_stds + patch_means
    
    # Create Hanning window for smooth blending
    window = hanning_3d(t, h, w, device=device, dtype=dtype)
    window = window.unsqueeze(0).unsqueeze(2)  # (1, t, 1, h, w)
    
    # Unpatchify
    output = fold_3d_patches(
        x_rescaled,
        window,
        B,
        C,
        T,
        H,
        W,
        t,
        h,
        w,
        s_t,
        s_h,
        s_w,
    )
    
    return output