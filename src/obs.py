import numpy as np
import math
import xarray as xr
import zarr
import sys
sys.path.insert(0, "/nobackup/samart18/SwotDB")  # repo root, shouldn't be necessary after pip install but something goes weird with jupyter kernel...
from SwotDB import SWOTSpatialIndex, query_swot_data
import torch
import torch.nn.functional as F
import pandas as pd
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
import os
from pathlib import Path
import re

# replace year in a np array of np.datetimes with a different specified year.
def override_year(dts, year):
    return (
        pd.to_datetime(dts)
        .map(lambda x: x.replace(year=year))
        .to_numpy()
    )

def extract_datestring(datetime):
    return str(np.datetime_as_string(datetime, unit="D")).replace('-','')

def _bounds_to_slice(coord, vmin, vmax):
    """
    coord : 1D monotonic array (increasing or decreasing)
    returns (i0, i1) with i0 < i1
    """
    if coord[0] < coord[-1]:  # increasing
        i0 = np.searchsorted(coord, vmin, side="left")
        i1 = np.searchsorted(coord, vmax, side="right")
    else:  # decreasing
        # search on reversed coord
        rev = coord[::-1]
        j0 = np.searchsorted(rev, vmax, side="left")
        j1 = np.searchsorted(rev, vmin, side="right")
        i0 = len(coord) - j1
        i1 = len(coord) - j0

    # enforce ordering (paranoia + FP safety)
    i0, i1 = min(i0, i1), max(i0, i1)
    return i0, i1


def subset_bbox_zarr(data, lat, lon, lat_min, lat_max, lon_min, lon_max):
    i0, i1 = _bounds_to_slice(lat, lat_min, lat_max)
    j0, j1 = _bounds_to_slice(lon, lon_min, lon_max)

    return (
        data[i0:i1, j0:j1],  # zarr slice
        lat[i0:i1],
        lon[j0:j1],
    )

def interp_to_target(source_lat, source_lon, source_data, target_lat, target_lon, method='linear'):
    """
    source_lat, source_lon : 2D arrays of source coordinates
    source_data            : 2D array of source values (same shape as source_lat/lon)
    target_lat, target_lon : 2D arrays of target coordinates
    method                 : 'linear', 'nearest', or 'cubic'

    returns: 2D array of interpolated data on target grid
    """
    # Flatten source grid for griddata
    points = np.column_stack((source_lat.ravel(), source_lon.ravel()))
    values = source_data.ravel()
    
    # Interpolate onto target points
    target_points = np.column_stack((target_lat.ravel(), target_lon.ravel()))
    interp_values = griddata(points, values, target_points, method=method)
    
    # Reshape to target grid
    return interp_values.reshape(target_lat.shape)
    
def interpolate_swath_to_gcm(sat_lon, sat_lat, sat_data, gcm_lon, gcm_lat,
                              method='nearest', max_distance=None):
    """
    Interpolate satellite swath data onto a curvilinear GCM grid.
    
    Parameters:
    -----------
    sat_lon : ndarray, shape (num_lines, num_pixels)
        Satellite longitude coordinates
    sat_lat : ndarray, shape (num_lines, num_pixels)
        Satellite latitude coordinates
    sat_data : ndarray, shape (num_lines, num_pixels)
        Satellite data to interpolate (e.g., ssha_unfiltered)
    gcm_lon : ndarray, shape (j, i)
        GCM grid longitude coordinates
    gcm_lat : ndarray, shape (j, i)
        GCM grid latitude coordinates
    method : str
        Interpolation method: 'nearest', 'linear', or 'cubic'
    max_distance : float, optional
        Maximum distance (in degrees) for valid interpolation. 
        Points farther than this from any satellite observation will be NaN.
    
    Returns:
    --------
    ndarray, shape (j, i)
        Interpolated field on GCM grid
    """
    
    # Flatten satellite data
    sat_lat_flat = sat_lat.flatten()
    sat_lon_flat = sat_lon.flatten()
    sat_data_flat = sat_data.flatten()
    
    # Remove NaN values from satellite data
    valid_mask = ~np.isnan(sat_data_flat)
    sat_lat_clean = sat_lat_flat[valid_mask]
    sat_lon_clean = sat_lon_flat[valid_mask]
    sat_data_clean = sat_data_flat[valid_mask]

    if len(sat_data_clean) > 0:
    
        # Flatten GCM coordinates for interpolation
        gcm_lon_flat = gcm_lon.flatten()
        gcm_lat_flat = gcm_lat.flatten()
        
        # Create points arrays for interpolation
        sat_points = np.column_stack([sat_lon_clean, sat_lat_clean])
        gcm_points = np.column_stack([gcm_lon_flat, gcm_lat_flat])
        
        # Perform interpolation
        if method == 'nearest':
            # Use KDTree for nearest neighbor (faster for large datasets)
            tree = cKDTree(sat_points)
            distances, indices = tree.query(gcm_points)
            interpolated_flat = sat_data_clean[indices]
            
            # Apply distance mask if specified
            if max_distance is not None:
                interpolated_flat[distances > max_distance] = np.nan
                
        else:
            # Use scipy's griddata for linear/cubic interpolation
            interpolated_flat = griddata(sat_points, sat_data_clean, gcm_points, 
                                        method=method, fill_value=np.nan)
            
            # Apply distance mask if specified
            if max_distance is not None:
                tree = cKDTree(sat_points)
                distances, _ = tree.query(gcm_points)
                interpolated_flat[distances > max_distance] = np.nan
        
        # Reshape to GCM grid shape
        interpolated = interpolated_flat.reshape(gcm_lon.shape)
        
    else:
        interpolated = np.nan * np.ones(gcm_lon.shape)
        
    return interpolated

def fetch_swot_obs(swot_idx, ds_patch, obs_year = None):

    xc = ds_patch['XC'].values
    yc = ds_patch['YC'].values
    time = ds_patch['time'].values
    
    if obs_year is not None:
        time = override_year(time, obs_year)


    # first, load all swot data in the overall domain lat-lon-time bbox

    buffer = 0.1

    lon_min = np.min(xc) - buffer
    lon_max = np.max(xc) + buffer
    lat_min = np.min(yc) - buffer
    lat_max = np.max(yc) + buffer

    dt = time[1] - time[0]
    time_min = np.min(time) - dt
    time_max = np.max(time) + dt

    ds_swot = query_swot_data(swot_idx,
                              lat_min, 
                              lat_max, 
                              lon_min, 
                              lon_max,
                              time_start = pd.Timestamp(time_min), 
                              time_end= pd.Timestamp(time_max),
                              variables=['ssha_unfiltered'],
                              mask_nadir = True,
                             )

    total_mask = np.zeros((time.shape[0], xc.shape[0], yc.shape[1]))
    total_vals = np.zeros((time.shape[0], xc.shape[0], yc.shape[1]))

    for t in range(time.shape[0]):
        time_start = time[t] - dt / 2
        time_end = time[t] + dt / 2
        ds_subset = ds_swot.isel(num_lines=(ds_swot.time >= time_start) & (ds_swot.time <= time_end))

        if ds_subset.sizes["num_lines"] <= 5:
            continue

        grid_lat = yc.swapaxes(0,1)
        grid_lon = xc.swapaxes(0,1)
        obs_lat = ds_subset['latitude'].values
        obs_lon = ds_subset['longitude'].values
        obs_val = ds_subset['ssha_unfiltered'].values

        val = interpolate_swath_to_gcm(obs_lon, obs_lat, obs_val, 
                                  grid_lon, grid_lat,
                                  method='nearest', 
                                  max_distance=0.02)

        total_vals[t,] = val

        mask = ~np.isnan(val)        
        total_mask[t,] = mask
      

    return total_mask.swapaxes(1,2), total_vals.swapaxes(1,2)

def segment_track_by_time(t, max_dt_seconds=3600):
    """
    Return list of (start, end) index pairs where consecutive times are <= max_dt_seconds apart.
    """
    dt = np.diff(t).astype("timedelta64[s]").astype(int)
    breaks = np.flatnonzero(dt > max_dt_seconds)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [len(t)]))
    return list(zip(starts, ends))

def upsample_track_numpy(ds, factor=5, max_dt_seconds=3):
    """
    Upsample a single swath track along time using numpy interpolation.
    """
    # Drop points near the dateline (0-360 system)
    mask = (ds.longitude > 1) | (ds.longitude < 359)
    ds = ds.isel(time=mask)
    if ds.time.size < 2:
        return ds

    # unwrap longitude in degrees
    lon = np.rad2deg(np.unwrap(np.deg2rad(ds.longitude.values)))
    lat = ds.latitude.values
    t = ds.time.values
    new_segments = []

    # split track by large time gaps
    segments = segment_track_by_time(t, max_dt_seconds=max_dt_seconds)
    
    for start, end in segments:
        if end - start < 2:
            continue
        seg_t = t[start:end]
        seg_lon = lon[start:end]
        seg_lat = lat[start:end]

        # build upsampled time vector
        dt = (seg_t[1] - seg_t[0]) / factor
        new_time = np.arange(seg_t[0], seg_t[-1], dt, dtype="datetime64[ns]")

        # numpy interpolation for lat/lon
        new_lon = np.interp(new_time.astype(np.int64), seg_t.astype(np.int64), seg_lon)
        new_lat = np.interp(new_time.astype(np.int64), seg_t.astype(np.int64), seg_lat)

        # interpolate all data variables
        new_vars = {}
        for var in ds.data_vars:
            da = ds[var]
            if "time" not in da.dims or da.sizes["time"] < 2:
                # skip scalar or too-short variables
                continue
            data = da.values[start:end]
            new_vars[var] = np.interp(new_time.astype(np.int64), seg_t.astype(np.int64), data)


        # build xarray Dataset for this segment
        seg_ds = xr.Dataset(
            {var: (("time",), new_vars[var]) for var in new_vars},
            coords={
                "time": new_time,
                "latitude": ("time", new_lat),
                "longitude": ("time", new_lon % 360),  # wrap back to 0-360
            },
            attrs=ds.attrs
        )
        
        # add scalar variables (broadcast if needed)
        for var in ds.data_vars:
            da = ds[var]
            if "time" not in da.dims or da.sizes["time"] < 2:
                seg_ds[var] = da

        new_segments.append(seg_ds)

    if not new_segments:
        return ds
    return xr.concat(new_segments, dim="time")


def open_and_upsample_nadirs(files, upsample_factor=5, max_dt_seconds=3):
    """
    Open multiple NetCDF nadir altimeter files, upsample each track in time individually, 
    then concatenate and sort by time.
    """
    all_tracks = []

    for f in files:
        ds = xr.open_dataset(f)
        ds_up = upsample_track_numpy(ds, factor=upsample_factor, max_dt_seconds=max_dt_seconds)
        all_tracks.append(ds_up)

    if not all_tracks:
        return None

    ds_all = xr.concat(all_tracks, dim="time")
    ds_all = ds_all.sortby("time")
    return ds_all

def bin_alongtrack_to_grid(
    ds_obs,
    lon_grid,
    lat_grid,
    time_grid,
    vars_to_bin=None,
):
    """
    Bin along-track observations onto a 2D spatial grid (cell centers)
    and a regular time grid (time centers), using nearest-neighbour assignment.

    Observations farther than dt_max (= half the time step) from a time bin
    are discarded.

    Parameters
    ----------
    ds_obs : xr.Dataset
        Along-track dataset with dimension ('time') and coords
        'longitude', 'latitude'.
    lon_grid, lat_grid : 2D arrays (ny, nx)
        Spatial grid cell centers.
    time_grid : 1D np.datetime64 array
        Regular time grid (cell centers).
    vars_to_bin : list of str, optional
        Variables to bin. Defaults to all time-dependent variables.

    Returns
    -------
    xr.Dataset
        Gridded dataset with dims ('time', 'y', 'x').
    """

    # --- spatial grid (cell centers) ---
    ny, nx = lon_grid.shape
    nxy = ny * nx

    grid_points = np.column_stack([
        lon_grid.ravel(),
        lat_grid.ravel()
    ])
    tree = cKDTree(grid_points)

    # --- allocate output ---
    nt = len(time_grid)
    sums = np.zeros((nt, nxy), dtype=float)
    counts = np.zeros((nt, nxy), dtype=int)

    # --- observation positions ---
    obs_lon = ds_obs.longitude.values
    obs_lat = ds_obs.latitude.values
    obs_points = np.column_stack([obs_lon, obs_lat])

    _, idx_xy = tree.query(obs_points)

    # --- time: nearest-neighbour to centers ---
    obs_time = ds_obs.time.values.astype("datetime64[ns]").astype(np.int64)
    time_grid_int = time_grid.astype("datetime64[ns]").astype(np.int64)

    idx_time = np.searchsorted(time_grid_int, obs_time)
    idx_time = np.clip(idx_time, 1, nt - 1)

    left = time_grid_int[idx_time - 1]
    right = time_grid_int[idx_time]

    idx_time = np.where(
        obs_time - left <= right - obs_time,
        idx_time - 1,
        idx_time,
    )

    # --- time-distance cutoff (dt_max = half timestep) ---
    dt_max = (time_grid_int[1] - time_grid_int[0]) // 2
    valid_time = np.abs(obs_time - time_grid_int[idx_time]) <= dt_max

    # --- combined flattened index ---
    flat_idx = idx_time[valid_time] * nxy + idx_xy[valid_time]

    # --- accumulate ---
    data = ds_obs['sla_unfiltered'].values[valid_time]
    np.add.at(sums.ravel(), flat_idx, data)

    np.add.at(counts.ravel(), flat_idx, 1)

    out = sums / np.where(counts == 0, 1, counts)
    out[counts == 0] = np.nan
    out = out.reshape(nt, ny, nx)

    out[np.isnan(out)] = 0

    return out
    
def list_obs_files(
    base_dir: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    exclude_sats: list[str] | None = None,
):
    """
    Return absolute paths to observation NetCDF files within [start, end].

    Expected filename pattern:
        SOME_SAT_DEPENDENT_PREFIX_YYYYMMDD_yyyymmdd.nc
    """
    base_dir = Path(base_dir).expanduser().resolve()
    exclude_sats = set(exclude_sats or [])

    date_re = re.compile(r'_(\d{8})_\d{8}\.nc$')

    out = []
    for sat_dir in base_dir.iterdir():
        if not sat_dir.is_dir() or sat_dir.name in exclude_sats:
            continue

        for f in sat_dir.glob("*.nc"):
            m = date_re.search(f.name)
            if not m:
                continue

            obs_date = pd.to_datetime(m.group(1), format="%Y%m%d")
            if start <= obs_date <= end:
                out.append(str(f.resolve()))

    return sorted(out)


def fetch_nadir_ssh(nadir_dir, ds_patch, exclude_sats = None, obs_year = 2024):
    xc = ds_patch['XC'].values
    yc = ds_patch['YC'].values
    time = ds_patch['time'].values
    
    if obs_year is not None:
        time = override_year(time, obs_year)

    buffer = 0.1

    lon_min = np.min(xc) - buffer
    lon_max = np.max(xc) + buffer
    lat_min = np.min(yc) - buffer
    lat_max = np.max(yc) + buffer

    dt = time[1] - time[0]
    time_min = np.min(time) - dt
    time_max = np.max(time) + dt

    ssh_files = list_obs_files('/nobackup/samart18/GenLLC4320/input_data/cmems_sla', pd.Timestamp(time_min), pd.Timestamp(time_max), exclude_sats = exclude_sats)
    ds_interped = open_and_upsample_nadirs(ssh_files, upsample_factor = 10)

    mask_lon = (ds_interped['longitude'] > lon_min) & (ds_interped['longitude'] < lon_max)
    mask_lat = (ds_interped['latitude'] > lat_min) & (ds_interped['latitude'] < lat_max)
    mask_region = (mask_lon & mask_lat).compute()
    ds_subset = ds_interped.isel(time=mask_region)

    gridded = bin_alongtrack_to_grid(
        ds_subset,
        xc,
        yc,
        time,
        vars_to_bin=['sla_unfiltered'],
    )

    return gridded

def fetch_l3_sst(ds_patch, sst_path='/nobackup/samart18/L3_SST/l3s_leo_dy_star_v2.81_zarr', obs_year = None):
    xc = ds_patch['XC'].values
    yc = ds_patch['YC'].values
    time = ds_patch['time'].values
    
    if obs_year is not None:
        time = override_year(time, obs_year)
    sst_lon = np.load(os.path.join(sst_path,'lon.npy'))
    sst_lat = np.flipud(np.load(os.path.join(sst_path,'lat.npy')))

    buffer = 0.1
    lat_min = np.min(yc) - buffer
    lat_max = np.max(yc) + buffer
    lon_min = np.min(xc) - buffer
    lon_max = np.max(xc) + buffer

    sst_total = np.zeros((time.shape[0],xc.shape[0], xc.shape[1]))

    for t in range(time.shape[0]):
        if t % 2 == 1:
            continue # only assimilate SST daily, so every other 12-hr timestep...

        datestring = extract_datestring(time[t])
        sst = zarr.open(os.path.join(sst_path,'DATA',str(obs_year), datestring + '.zarr'),mode='r')

        sst_sub, lat_sub, lon_sub = subset_bbox_zarr(sst,sst_lat, sst_lon, lat_min, lat_max, lon_min, lon_max)

        lon_sub, lat_sub = np.meshgrid(lon_sub, lat_sub)

        sst_interp = interp_to_target(lat_sub, lon_sub, sst_sub, yc, xc)

        sst_total[t,] = sst_interp

    return sst_total

# depricated... now replaced with actual nadir SSH obs.
def random_tracks_mask(
    ny, nx,
    N,
    n_steps=None,
    seed=None,
):
    """
    ny, nx : grid shape
    N      : number of straight tracks

    returns: 2D int array (hit count per pixel)
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((ny, nx), dtype=int)

    if n_steps is None:
        n_steps = 2 * max(ny, nx)

    for _ in range(N):
        # choose boundary start
        side = rng.integers(4)
        if side == 0:          # bottom
            i = 0
            j = rng.integers(nx)
            angle = rng.uniform(0, np.pi)
        elif side == 1:        # top
            i = ny - 1
            j = rng.integers(nx)
            angle = rng.uniform(np.pi, 2*np.pi)
        elif side == 2:        # left
            i = rng.integers(ny)
            j = 0
            angle = rng.uniform(-np.pi/2, np.pi/2)
        else:                  # right
            i = rng.integers(ny)
            j = nx - 1
            angle = rng.uniform(np.pi/2, 3*np.pi/2)

        di = np.sin(angle)
        dj = np.cos(angle)

        # march ray
        x, y = j + 0.5, i + 0.5
        for _ in range(n_steps):
            ii = int(np.floor(y))
            jj = int(np.floor(x))
            if ii < 0 or ii >= ny or jj < 0 or jj >= nx:
                break
            mask[ii, jj] += 1
            x += dj
            y += di

    return (mask > 0).astype(int)

def fetch_l3_obs(ds_patch, swot_idx = None, obs_year = 2024, modalities = ['swot_ssh', 'nadir_ssh', 'sst'], C = 5, return_obs = False, exclude_sats = None, nadir_path = '/nobackup/samart18/GenLLC4320/input_data/'):
    masks = []
    vals = []

    if 'swot_ssh' in modalities:
        if swot_idx is None:
            raise ValueError("if swot_ssh is a modality, need to pass a SWOT index to swot_idx.")

        swot_mask, swot_obs = fetch_swot_obs(swot_idx, ds_patch, obs_year = obs_year)

        swot_obs[np.isnan(swot_obs)] = 0

        mask_out = np.zeros((ds_patch['time'].values.shape[0], C, ds_patch['XC'].values.shape[0], ds_patch['XC'].values.shape[1]), dtype=swot_mask.dtype)
        mask_out[:,0] = swot_mask # insert SWOT mask in SSH channel...

        obs_out = np.zeros((ds_patch['time'].values.shape[0], C, ds_patch['XC'].values.shape[0], ds_patch['XC'].values.shape[1]), dtype=swot_mask.dtype)
        obs_out[:,0] = swot_obs # insert SWOT mask in SSH channel...
        

        masks.append(mask_out)
        vals.append(obs_out)

    if 'nadir_ssh' in modalities:

        tracks = fetch_nadir_ssh(nadir_path, ds_patch, exclude_sats = None, obs_year = 2024)

        track_mask = tracks.copy()
        track_mask[track_mask != 0] = 1

        mask_out = np.zeros((ds_patch['time'].values.shape[0], C, ds_patch['XC'].values.shape[0], ds_patch['XC'].values.shape[1]), dtype=swot_mask.dtype)
        mask_out[:,0] = track_mask # insert nadir mask in SSH channel...

        masks.append(mask_out)

    if 'sst' in modalities:
        sst = fetch_l3_sst(ds_patch,obs_year = obs_year)
        mask = sst.copy()
        mask[mask == 0] = np.nan
        mask[~np.isnan(mask)] = 1
        mask[np.isnan(mask)] = 0
        mask = mask.astype(mask_out.dtype)
        mask_out = np.zeros((ds_patch['time'].values.shape[0], C, ds_patch['XC'].values.shape[0], ds_patch['XC'].values.shape[1]), dtype=swot_mask.dtype)

        mask_out[:,1] = mask # insert in SST channel.

        masks.append(mask_out)

    mask_total = np.stack(masks)

    mask_total = mask_total.sum(axis=0)
    mask_total[mask_total>0] = 1 # drop nadirs in case of overlap with SWOT...

    if return_obs:
        raise NotImplementedError('Need to implement real nadir SSH to return actual obs, just using random tracks rn...')
    else:
        return mask_total

# DEPRECATED
################
def downsample_btchw(x, N, M=1, mode="mean", temporal_mode="window", keep_resolution=False):
    """
    Downsample video/image tensor in time and space, with optional temporal reduction and optional
    output at original spatial resolution.

    Args:
        x: (B, T, C, H, W)
        N: spatial bin size
        M: temporal window size (only used if temporal_mode='window')
        mode: 'mean' or 'std' (applied to both time and space)
        temporal_mode: 'window' for centered moving window, 'mean' for simple mean over time
        keep_resolution: if True, upsample the spatially downsampled result back to original H, W

    Returns:
        Tensor of shape:
            - (B, T_out, C, H//N, W//N) if keep_resolution=False
            - (B, T_out, C, H, W) if keep_resolution=True
    """
    B, T, C, H, W = x.shape

    # ------------------
    # Temporal reduction
    # ------------------
    if temporal_mode == "mean":
        x = x.mean(dim=1, keepdim=True)  # (B, 1, C, H, W)
    elif temporal_mode == "window" and M > 1:
        pad = M // 2
        # replicate padding along time
        left = x[:, :1].repeat(1, pad, 1, 1, 1)
        right = x[:, -1:].repeat(1, pad, 1, 1, 1)
        x_padded = torch.cat([left, x, right], dim=1)  # (B, T+2*pad, C, H, W)

        x_list = []
        for t in range(T):
            window = x_padded[:, t:t+M]  # (B, M, C, H, W)
            if mode == "mean":
                x_list.append(window.mean(dim=1))
            else:
                x_list.append(window.std(dim=1, unbiased=False))
        x = torch.stack(x_list, dim=1)  # (B, T, C, H, W)
    # else: temporal_mode='window' with M=1 → leave x unchanged

    # ------------------
    # Spatial downsampling
    # ------------------
    H_out, W_out = H//N, W//N
    if mode == "mean":
        x_down = F.avg_pool2d(
            x.view(-1, C, H, W),
            kernel_size=N,
            stride=N
        )
    else:  # std
        x_ = x[..., :H_out*N, :W_out*N]
        x_ = x_.view(-1, C, H_out, N, W_out, N)
        x_down = x_.std(dim=(-1, -3), unbiased=False)

    # restore shape (B, T_out, C, H_out, W_out)
    T_out = x_down.shape[0] // B
    x_down = x_down.view(B, T_out, C, H_out, W_out)

    # ------------------
    # Optionally upsample back to original resolution
    # ------------------
    if keep_resolution:
        x_down = x_down.view(B*T_out, C, H_out, W_out)
        x_up = F.interpolate(x_down, size=(H, W), mode='bilinear')
        x_down = x_up.view(B, T_out, C, H, W)

    return x_down
##################


def smooth_background(x, sigma, mode="reflect"):
    B, C, H, W = x.shape

    k = int(math.ceil(6 * sigma))
    k = k + 1 if k % 2 == 0 else k

    coords = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()

    # make depthwise kernels
    g_h = g.view(1, 1, k, 1).repeat(C, 1, 1, 1)
    g_w = g.view(1, 1, 1, k).repeat(C, 1, 1, 1)

    x_pad = F.pad(x, (k//2, k//2, k//2, k//2), mode=mode)
    m = F.conv2d(x_pad, g_h, groups=C)
    m = F.conv2d(m, g_w, groups=C)

    return m

def temporal_running_mean(x, n_t):
    """
    Running mean over time with replicate padding.
    x: (B, T, C, H, W)
    """
    if n_t == 1:
        return x

    pad = n_t // 2
    left  = x[:, :1].repeat(1, pad, 1, 1, 1)
    right = x[:, -1:].repeat(1, pad, 1, 1, 1)
    x_pad = torch.cat([left, x, right], dim=1)

    out = []
    for t in range(x.shape[1]):
        out.append(x_pad[:, t:t+n_t].mean(dim=1))
    return torch.stack(out, dim=1)  # (B,T,C,H,W)

def temporal_mean_and_gaussian(
    x,
    n_t,
    sigmas,          # iterable of length C; entries can be float or None
    pad_mode="reflect",
):
    """
    x:      (B, T, C, H, W)
    sigmas: list/tuple/tensor of length C (one sigma per channel),
            use None to leave a channel unsmoothed
    """
    B, T, C, H, W = x.shape
    assert len(sigmas) == C

    # ---- temporal running mean ----
    x = temporal_running_mean(x, n_t)

    # ---- Gaussian coarse-graining ----
    # treat time as channels
    x = x.permute(0, 2, 1, 3, 4).reshape(B, C*T, H, W)
    x_out = x.clone()

    for c in range(C):
        sigma = sigmas[c]
        if sigma is None:
            continue  # leave channel untouched

        sl = slice(c*T, (c+1)*T)
        x_out[:, sl] = smooth_background(
            x[:, sl],
            sigma=sigma,
            mode=pad_mode
        )

    # ---- restore shape ----
    x_out = x_out.view(B, C, T, H, W).permute(0, 2, 1, 3, 4)

    return x_out