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
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import gaussian_filter, generic_filter
import os
from pathlib import Path
import re
from glob import glob

# replace year in a np array of np.datetimes with a different specified year.
def override_year(dts, year):
    return (
        pd.to_datetime(dts)
        .map(lambda x: x.replace(year=year))
        .to_numpy()
    )

def pad_datetime(times, M):
    """
    Pad a 1D numpy datetime64 array at start and end,
    keeping the same timestep spacing as the input.

    Parameters
    ----------
    times : np.ndarray of dtype datetime64
        Input array (assumes at least 2 elements).
    M : int
        Number of time steps to pad at beginning and end.

    Returns
    -------
    padded_times : np.ndarray of dtype datetime64
        Padded array of shape (len(times) + 2*M,)
    """
    times = np.asarray(times)
    if len(times) < 2:
        raise ValueError("Need at least 2 times for linear padding")

    dt_start = times[1] - times[0]
    dt_end   = times[-1] - times[-2]

    pad_start = times[0] - dt_start * np.arange(M, 0, -1)
    pad_end   = times[-1] + dt_end * np.arange(1, M+1)

    return np.concatenate([pad_start, times, pad_end])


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

def fetch_swot_obs(swot_idx, time, xc, yc, obs_year = None, drop_center = False):
    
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
    
    if ds_swot is not None:
        ds_swot['longitude'] = ((ds_swot['longitude'] + 180) % 360) - 180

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
    
            total_vals[t,] = val.swapaxes(0,1)
    
            mask = ~np.isnan(val.swapaxes(0,1)) 
            total_mask[t,] = mask

    if drop_center: # optionally drop SWOT obs on center time step to withhold for eval
        total_mask[2,] = 0
        total_vals[2,] = 0
      
    return total_mask, total_vals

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


def fetch_nadir_ssh(nadir_dir, time, xc, yc, exclude_sats = None, obs_year = 2024):
    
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
    ds_interped['longitude'] = ((ds_interped['longitude'] + 180) % 360) - 180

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

def fetch_l3_sst(time, xc, yc, sst_path='/nobackup/samart18/L3_SST/l3s_leo_dy_star_v2.81_zarr', obs_year = None):
    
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


def filter_seviri_files_by_date(file_list, start_date, end_date):
    """
    Filter list of NeurOST files by start_date and end_date.

    file_list: list of str
    start_date, end_date: np.datetime64
    """
    filtered_files = []

    for f in file_list:
        # extract start date from filename: YYYYMMDD after 'SSH-SST_'
        fname = f.split('/')[-1]
        date_str = fname[:8]
        file_date = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}")
        
        if start_date <= file_date <= end_date:
            filtered_files.append(f)
    return filtered_files

def fetch_l3_sst_seviri(time, xc, yc, sst_path='/nobackup/samart18/GenLLC4320/input_data/seviri_geostationary/', obs_year = None):
    
    if obs_year is not None:
        time = override_year(time, obs_year)

    sst_files = glob(sst_path + '*.nc')
    sst_files = filter_seviri_files_by_date(sst_files, time[0] - np.timedelta64(1,'D'), time[-1] + np.timedelta64(1,'D'))

    ds_sst = xr.open_mfdataset(sorted(sst_files), decode_timedelta = True)

    buffer = 0.1
    lat_min = np.min(yc) - buffer
    lat_max = np.max(yc) + buffer
    lon_min = np.min(xc) - buffer
    lon_max = np.max(xc) + buffer


    ds_sst = ds_sst.sel(lon = slice(lon_min, lon_max), lat = slice(lat_min, lat_max))
    mask = ds_sst['quality_level'] > 3 # only keep "acceptable" or "best" quality obs...

    sst_lon = ds_sst['lon'].values
    sst_lat = ds_sst['lat'].values

    sst_lon, sst_lat = np.meshgrid(sst_lon, sst_lat)

    min_obs = 2  # Minimum number of non-NaN observations required

    sst_total = np.zeros((time.shape[0],xc.shape[0], xc.shape[1]))
    
    for t in range(time.shape[0]):
        sst = ds_sst['sea_surface_temperature'].where(mask).sel(time=slice(time[t] - np.timedelta64(6, 'h'), time[t] + np.timedelta64(6, 'h'))).values
        
        # Create a copy to track which values to invalidate
        sst_filtered = sst.copy()
        
        # Set to NaN if any spatial neighbor is NaN
       # for i in range(sst_filtered.shape[0]):
       #     nan_expanded = np.isnan(sst_filtered[i]).copy()
            
            # Check all 4 neighbors and mark center point if any neighbor is NaN
       #     has_nan_neighbor = np.zeros_like(nan_expanded, dtype=bool)
       #     has_nan_neighbor[1:, :] |= nan_expanded[:-1, :]   # Check above
       #     has_nan_neighbor[:-1, :] |= nan_expanded[1:, :]   # Check below
       #     has_nan_neighbor[:, 1:] |= nan_expanded[:, :-1]   # Check left
       #     has_nan_neighbor[:, :-1] |= nan_expanded[:, 1:]   # Check right
       #     has_nan_neighbor[1:, 1:] |= nan_expanded[:-1, :-1]   # Check top-left
       #     has_nan_neighbor[1:, :-1] |= nan_expanded[:-1, 1:]   # Check top-right
       #     has_nan_neighbor[:-1, 1:] |= nan_expanded[1:, :-1]   # Check bottom-left
       #     has_nan_neighbor[:-1, :-1] |= nan_expanded[1:, 1:]   # Check bottom-right
            
       #    sst_filtered[i][has_nan_neighbor] = np.nan
        
        # Count non-NaN observations along time axis
        valid_count = np.sum(~np.isnan(sst_filtered), axis=0)
        
        # Compute mean
        sst_mean = np.nanmean(sst_filtered, axis=0)
        
        # Mask locations with insufficient observations
        sst_mean[valid_count < min_obs] = np.nan
        
        # Interpolate to target grid
        sst_interp = upsample_then_regrid(sst_lat, sst_lon, sst_mean, yc, xc)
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

def fetch_l3_obs(time, xc, yc, swot_idx = None, obs_year = 2024, modalities = ['swot_ssh', 'nadir_ssh', 'sst'], C = 5, return_obs = False, exclude_sats = None, nadir_path = '/nobackup/samart18/GenLLC4320/input_data/', drop_center = False):
    masks = []
    vals = []

    if swot_idx is None:
        raise ValueError("need to pass a SWOT index to swot_idx.")

    swot_mask, swot_obs = fetch_swot_obs(swot_idx, time, xc, yc, obs_year = obs_year, drop_center = drop_center)

    swot_obs[np.isnan(swot_obs)] = 0

    if 'swot_ssh' in modalities:
        mask_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)
        mask_out[:,0] = swot_mask # insert SWOT mask in SSH channel...

        obs_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)
        obs_out[:,0] = swot_obs # insert SWOT mask in SSH channel...
        

        masks.append(mask_out)
        vals.append(obs_out)

    if 'nadir_ssh' in modalities:

        tracks = fetch_nadir_ssh(nadir_path, time, xc, yc, exclude_sats = None, obs_year = 2024)

        track_mask = tracks.copy()
        track_mask[track_mask != 0] = 1

        mask_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)
        mask_out[:,0] = track_mask # insert nadir mask in SSH channel...

        obs_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)
        obs_out[:,0] = tracks # insert nadir mask in SSH channel...

        masks.append(mask_out)
        vals.append(obs_out)

    if 'sst' in modalities:
        sst = fetch_l3_sst_seviri(time,xc,yc,obs_year = obs_year)
        mask = sst.copy()
        mask[mask == 0] = np.nan
        mask[~np.isnan(mask)] = 1
        mask[np.isnan(mask)] = 0
        mask = mask.astype(mask_out.dtype)
        mask_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)

        mask_out[:,1] = mask # insert in SST channel.

        obs_out = np.zeros((time.shape[0], C, xc.shape[0], xc.shape[1]), dtype=swot_mask.dtype)

        obs_out[:,1] = sst # insert in SST channel.

        masks.append(mask_out)
        vals.append(obs_out)

    mask_total = np.stack(masks)

    mask_total = mask_total.sum(axis=0)
    mask_total[mask_total>0] = 1 # drop nadirs in case of overlap with SWOT...

    obs_total = np.stack(vals)
    obs_total[obs_total == 0] = np.nan

    obs_total = np.nanmean(obs_total, axis = 0)
    obs_total[np.isnan(obs_total)] = 0

    if return_obs:
        return mask_total, obs_total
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

def fetch_l4_obs(time,
                 xc,
                 yc,
                 device,
                 obs_year = None, 
                 sst_dir = '/nobackup/samart18/GenLLC4320/input_data/l4_sst', 
                 ssh_dir = '/nobackup/samart18/GenLLC4320/input_data/neurost_ssh', 
                 sss_dir = '/nobackup/samart18/GenLLC4320/input_data/MULTIOBS_GLO_PHY_S_SURFACE_MYNRT_015_013', 
                ):
    
    if obs_year is not None:
        time = override_year(time, obs_year)

    lon0 = np.min(xc) - 0.25
    lon1 = np.max(xc) + 0.25
    lat0 = np.min(yc) - 0.25
    lat1 = np.max(yc) + 0.25


    print(xc.shape)
    print(yc.shape)
    print('opening L4 netcdfs')
    if sst_dir is not None:
        ds_sst = xr.open_mfdataset(sorted(glob(sst_dir + '/*.nc')))
        ds_sst = ds_sst.sel(
            time = slice(time[0] - np.timedelta64(1,'D'), time[-1] + np.timedelta64(1,'D')),
            lon = slice(lon0,lon1),
            lat = slice(lat0,lat1)
        ).interp(time = time)

        # sst:
        lon_sst, lat_sst = np.meshgrid(ds_sst['lon'].values, ds_sst['lat'].values)
    
        sst_interp = np.zeros((time.shape[0],)+xc.shape)
        for t in range(sst_interp.shape[0]):
            sst_interp[t,] = interp_to_target(lat_sst, 
                                  lon_sst, 
                                  ds_sst['analysed_sst'].isel(time = t).values, 
                                  yc, 
                                  xc, 
                                      method='cubic')
    else:
        sst_interp = None
        
    if ssh_dir is not None:
        ssh_files = sorted(glob(ssh_dir + '/*.nc'))
        ssh_files = filter_neurost_files_by_date(ssh_files, time[0] - np.timedelta64(3,'D'), time[-1] + np.timedelta64(3,'D'))
        ds_ssh = xr.open_mfdataset(ssh_files)

        ds_ssh['longitude'] = ((ds_ssh['longitude'] + 180) % 360) - 180
        ds_ssh = ds_ssh.sortby('longitude')

        ds_ssh = ds_ssh.sel(
            time = slice(time[0] - np.timedelta64(2,'D'), time[-1] + np.timedelta64(1,'D')),
            longitude = slice(lon0,lon1),
            latitude = slice(lat0,lat1)
        ).interp(time = time)

        lon_ssh, lat_ssh = np.meshgrid(ds_ssh['longitude'].values, ds_ssh['latitude'].values)

        ssh_interp = np.zeros((time.shape[0],)+xc.shape)
        for t in range(ssh_interp.shape[0]):
            ssh_interp[t,] = interp_to_target(lat_ssh, 
                                  lon_ssh, 
                                  ds_ssh['sla'].isel(time = t).values, 
                                  yc, 
                                  xc, 
                                  method='linear')
    
        u_interp = np.zeros((time.shape[0],)+xc.shape)
        for t in range(u_interp.shape[0]):
            u_interp[t,] = interp_to_target(lat_ssh, 
                                  lon_ssh, 
                                  ds_ssh['ugosa'].isel(time = t).values, 
                                  yc, 
                                  xc, 
                                  method='linear')
    
        v_interp = np.zeros((time.shape[0],)+xc.shape)
        for t in range(v_interp.shape[0]):
            v_interp[t,] = interp_to_target(lat_ssh, 
                                  lon_ssh, 
                                  ds_ssh['vgosa'].isel(time = t).values, 
                                  yc, 
                                  xc, 
                                  method='linear')
    else:
        ssh_interp = None
        u_interp = None
        v_interp = None

    if sss_dir is not None:
        sss_files = sorted(glob(sss_dir + '/*.nc'))
        sss_files = filter_sss_files_by_date(sss_files, time[0] - np.timedelta64(3,'D'), time[-1] + np.timedelta64(3,'D'))
        ds_sss = xr.open_mfdataset(sss_files)
    
        ds_sss['lon'] = ((ds_sss['lon'] + 180) % 360) - 180
        ds_sss = ds_sss.sortby('lon')

        ds_sss = ds_sss.sel(
            time = slice(time[0] - np.timedelta64(1,'D'), time[-1] + np.timedelta64(1,'D')),
            lon = slice(lon0,lon1),
            lat = slice(lat0,lat1)
        ).interp(time = time)

        lon_sss, lat_sss = np.meshgrid(ds_sss['lon'].values, ds_sss['lat'].values)

        sss_interp = np.zeros((time.shape[0],)+xc.shape)
        for t in range(sss_interp.shape[0]):
            sss_interp[t,] = interp_to_target(lat_sss, 
                                  lon_sss, 
                                  ds_sss['sos'].isel(time = t).values, 
                                  yc, 
                                  xc, 
                                  method='cubic')
    else:
        sss_interp = None

    return ssh_interp, sst_interp, sss_interp, u_interp, v_interp

def sliding_composite_smooth_time(data, n_t, sigma_space, sigma_time):
    """
    Efficient nan-aware sliding temporal composite + spatial + temporal Gaussian smoothing.
    
    data: (T, H, W) array with NaNs
    n_t: odd integer, temporal sliding window size
    sigma_space: spatial Gaussian sigma (pixels)
    sigma_time: temporal Gaussian sigma (timesteps)
    
    Returns: (T, H, W) array
    """
    T, H, W = data.shape
    half = n_t // 2

    # ---- Step 1: sliding temporal nan-mean ----
    # pad data along time to handle edges
    pad_before = np.repeat(data[0:1, :, :], half, axis=0)
    pad_after  = np.repeat(data[-1:, :, :], half, axis=0)
    padded = np.concatenate([pad_before, data, pad_after], axis=0)  # (T + n_t -1, H, W)

    # nan-aware mean using numerator/denominator trick
    mask = np.isfinite(padded).astype(float)
    filled = np.nan_to_num(padded, nan=0.0)

    # convolution along time axis with uniform kernel
    kernel = np.ones(n_t)
    num = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode='valid'), 0, filled)
    den = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode='valid'), 0, mask)

    with np.errstate(invalid='ignore'):
        temp_mean = num / den
    temp_mean[den == 0] = np.nan  # maintain NaNs

    # ---- Step 2: spatial smoothing (vectorized) ----
    mask2 = np.isfinite(temp_mean).astype(float)
    filled2 = np.nan_to_num(temp_mean, nan=0.0)
    smooth_num = gaussian_filter(filled2, sigma=(0, sigma_space, sigma_space))
    smooth_den = gaussian_filter(mask2, sigma=(0, sigma_space, sigma_space))
    with np.errstate(invalid='ignore'):
        smooth_spatial = smooth_num / smooth_den
    smooth_spatial[smooth_den == 0] = np.nan

    # ---- Step 3: temporal smoothing (vectorized) ----
    mask3 = np.isfinite(smooth_spatial).astype(float)
    filled3 = np.nan_to_num(smooth_spatial, nan=0.0)
    smooth_num_t = gaussian_filter(filled3, sigma=(sigma_time, 0, 0))
    smooth_den_t = gaussian_filter(mask3, sigma=(sigma_time, 0, 0))
    with np.errstate(invalid='ignore'):
        smoothed = smooth_num_t / smooth_den_t
    smoothed[smooth_den_t == 0] = np.nan

    return smoothed


def sliding_composite_smooth_time_torch(data, n_t, sigma_space, sigma_time, device='cuda'):
    """
    Efficient nan-aware sliding temporal composite + spatial + temporal Gaussian smoothing.
    PyTorch implementation for GPU acceleration - matches scipy exactly.
    """
    # Convert to torch tensor if needed
    if not isinstance(data, torch.Tensor):
        data = torch.from_numpy(data).float()
    else:
        data = data.float()
    
    data = data.to(device)
    T, H, W = data.shape
    half = n_t // 2
    
    # ---- Step 1: sliding temporal nan-mean ----
    pad_before = data[0:1, :, :].repeat(half, 1, 1)
    pad_after = data[-1:, :, :].repeat(half, 1, 1)
    padded = torch.cat([pad_before, data, pad_after], dim=0)
    
    mask = torch.isfinite(padded).float()
    filled = torch.nan_to_num(padded, nan=0.0)
    
    kernel = torch.ones(1, 1, n_t, device=device)
    
    filled_reshaped = filled.permute(1, 2, 0).reshape(H * W, 1, -1)
    mask_reshaped = mask.permute(1, 2, 0).reshape(H * W, 1, -1)
    
    num = F.conv1d(filled_reshaped, kernel, padding=0)
    den = F.conv1d(mask_reshaped, kernel, padding=0)
    
    num = num.squeeze(1).reshape(H, W, T).permute(2, 0, 1)
    den = den.squeeze(1).reshape(H, W, T).permute(2, 0, 1)
    
    temp_mean = num / den
    temp_mean[den == 0] = float('nan')
    
    # ---- Step 2: spatial smoothing ----
    mask2 = torch.isfinite(temp_mean).float()
    filled2 = torch.nan_to_num(temp_mean, nan=0.0)
    
    smooth_num = gaussian_filter_scipy_equivalent(filled2, sigma=(0, sigma_space, sigma_space), device=device)
    smooth_den = gaussian_filter_scipy_equivalent(mask2, sigma=(0, sigma_space, sigma_space), device=device)
    
    smooth_spatial = smooth_num / smooth_den
    smooth_spatial[smooth_den == 0] = float('nan')
    
    # ---- Step 3: temporal smoothing ----
    mask3 = torch.isfinite(smooth_spatial).float()
    filled3 = torch.nan_to_num(smooth_spatial, nan=0.0)
    
    smooth_num_t = gaussian_filter_scipy_equivalent(filled3, sigma=(sigma_time, 0, 0), device=device)
    smooth_den_t = gaussian_filter_scipy_equivalent(mask3, sigma=(sigma_time, 0, 0), device=device)
    
    smoothed = smooth_num_t / smooth_den_t
    smoothed[smooth_den_t == 0] = float('nan')
    
    return smoothed


def gaussian_filter_scipy_equivalent(data, sigma, truncate=4.0, device='cuda'):
    """
    Apply Gaussian filter matching scipy.ndimage.gaussian_filter exactly.
    
    scipy uses:
    - truncate=4.0 (kernel radius = truncate * sigma)
    - mode='reflect' for boundary handling
    """
    sigma_t, sigma_h, sigma_w = sigma
    result = data.clone()
    
    # Apply temporal Gaussian if sigma_t > 0
    if sigma_t > 0:
        radius = int(truncate * sigma_t + 0.5)
        kernel_size_t = 2 * radius + 1
        
        # Clamp kernel size to avoid CUDA errors
        max_kernel_size = min(data.shape[0] * 2, 1024)  # reasonable limit
        if kernel_size_t > max_kernel_size:
            kernel_size_t = max_kernel_size
            radius = kernel_size_t // 2
        
        kernel_1d_t = gaussian_kernel_1d_scipy(kernel_size_t, sigma_t, device=device)
        kernel_1d_t = kernel_1d_t.unsqueeze(0).unsqueeze(0)
        
        T, H, W = result.shape
        # Process in smaller batches to avoid memory issues
        batch_size = min(H * W, 10000)
        reshaped = result.permute(1, 2, 0).reshape(H * W, 1, T)
        
        filtered_parts = []
        for i in range(0, H * W, batch_size):
            batch = reshaped[i:i+batch_size]
            # Reflect padding - clamp to avoid errors
            pad_size = min(radius, T - 1)  # can't pad more than data size
            padded = F.pad(batch, (pad_size, pad_size), mode='reflect')
            
            # Adjust kernel if padding was clamped
            if pad_size < radius:
                # Truncate kernel
                kernel_truncated = kernel_1d_t[:, :, (radius - pad_size):(radius + pad_size + 1)]
                kernel_truncated = kernel_truncated / kernel_truncated.sum()
                filtered_batch = F.conv1d(padded, kernel_truncated, padding=0)
            else:
                filtered_batch = F.conv1d(padded, kernel_1d_t, padding=0)
            
            filtered_parts.append(filtered_batch)
        
        filtered = torch.cat(filtered_parts, dim=0)
        result = filtered.squeeze(1).reshape(H, W, T).permute(2, 0, 1)
    
    # Apply spatial Gaussian
    if sigma_h > 0 or sigma_w > 0:
        sigma_spatial = max(sigma_h, sigma_w)
        radius = int(truncate * sigma_spatial + 0.5)
        kernel_size_spatial = 2 * radius + 1
        
        # Clamp kernel size
        max_kernel_size = min(min(data.shape[1], data.shape[2]) * 2, 1024)
        if kernel_size_spatial > max_kernel_size:
            kernel_size_spatial = max_kernel_size
            radius = kernel_size_spatial // 2
        
        kernel_2d = gaussian_kernel_2d_scipy(kernel_size_spatial, sigma_spatial, device=device)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        
        reshaped = result.unsqueeze(1)
        # Reflect padding - clamp to avoid errors
        pad_h = min(radius, result.shape[1] - 1)
        pad_w = min(radius, result.shape[2] - 1)
        padded = F.pad(reshaped, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
        
        # Adjust kernel if padding was clamped
        if pad_h < radius or pad_w < radius:
            h_start = radius - pad_h
            h_end = radius + pad_h + 1
            w_start = radius - pad_w
            w_end = radius + pad_w + 1
            kernel_truncated = kernel_2d[:, :, h_start:h_end, w_start:w_end]
            kernel_truncated = kernel_truncated / kernel_truncated.sum()
            filtered = F.conv2d(padded, kernel_truncated, padding=0)
        else:
            filtered = F.conv2d(padded, kernel_2d, padding=0)
        
        result = filtered.squeeze(1)
    
    return result


def gaussian_kernel_1d_scipy(kernel_size, sigma, device='cuda'):
    """Create 1D Gaussian kernel matching scipy."""
    radius = kernel_size // 2
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    gauss = torch.exp(-x**2 / (2.0 * sigma**2))
    return gauss / gauss.sum()


def gaussian_kernel_2d_scipy(kernel_size, sigma, device='cuda'):
    """Create 2D Gaussian kernel matching scipy."""
    kernel_1d = gaussian_kernel_1d_scipy(kernel_size, sigma, device=device)
    kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)
    return kernel_2d / kernel_2d.sum()

def filter_neurost_files_by_date(file_list, start_date, end_date):
    """
    Filter list of NeurOST files by start_date and end_date.

    file_list: list of str
    start_date, end_date: np.datetime64
    """
    filtered_files = []

    for f in file_list:
        # extract start date from filename: YYYYMMDD after 'SSH-SST_'
        fname = f.split('/')[-1]
        date_str = fname.split('SSH-SST_')[1].split('_')[0]
        file_date = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}")
        
        if start_date <= file_date <= end_date:
            filtered_files.append(f)
    return filtered_files

def filter_sss_files_by_date(file_list, start_date, end_date):
    """
    Filter MULTIOBS MYNRT daily files by start_date and end_date.

    file_list: list of str
    start_date, end_date: np.datetime64
    """
    filtered_files = []

    for f in file_list:
        # extract start date: YYYYMMDD after 'daily_'
        fname = f.split('/')[-1]
        date_str = fname.split('daily_')[1].split('T')[0]
        file_date = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}")
        
        if start_date <= file_date <= end_date:
            filtered_files.append(f)
    return filtered_files


def nanmean_filter(values):
    """Local mean ignoring NaNs"""
    valid = values[~np.isnan(values)]
    return np.mean(valid) if len(valid) > 0 else np.nan

def upsample_then_regrid(src_lat, src_lon, src_data, dst_lat, dst_lon, upsample_factor=4, smooth_size=2):
    """
    Smooth, upsample regular grid, then regrid to irregular grid.
    
    Parameters:
    -----------
    src_lat : 2D array
        Source latitude coordinates (regular grid)
    src_lon : 2D array
        Source longitude coordinates (regular grid)
    src_data : 2D array
        Source data on regular grid (can contain NaNs)
    dst_lat : 2D array
        Destination latitude coordinates (irregular grid)
    dst_lon : 2D array
        Destination longitude coordinates (irregular grid)
    upsample_factor : int
        Factor to upsample regular grid (default: 4)
    smooth_size : int
        Size of smoothing window (default: 3, set to 1 for no smoothing)
    
    Returns:
    --------
    2D array
        Interpolated data on destination grid
    """
    # Extract 1D coordinates from 2D arrays
    src_lat_1d = src_lat[:, 0]
    src_lon_1d = src_lon[0, :]
    
    # Ensure coordinates are sorted
    if src_lat_1d[0] > src_lat_1d[-1]:
        src_lat_1d = src_lat_1d[::-1]
        src_data = src_data[::-1, :]
    
    if src_lon_1d[0] > src_lon_1d[-1]:
        src_lon_1d = src_lon_1d[::-1]
        src_data = src_data[:, ::-1]
    
    # Apply NaN-aware smoothing on regular grid
    if smooth_size > 1:
        src_data_smooth = generic_filter(src_data, nanmean_filter, size=smooth_size, mode='constant', cval=np.nan)
    else:
        src_data_smooth = src_data
    
    # Create fine regular grid
    lat_fine = np.linspace(src_lat_1d.min(), src_lat_1d.max(), src_lat_1d.size * upsample_factor)
    lon_fine = np.linspace(src_lon_1d.min(), src_lon_1d.max(), src_lon_1d.size * upsample_factor)
    
    # Linear interpolation on regular grid
    interp_fine = RegularGridInterpolator(
        (src_lat_1d, src_lon_1d), 
        src_data_smooth,
        method='linear',
        bounds_error=False,
        fill_value=np.nan
    )
    
    # Create meshgrid for upsampled points
    lat_fine_2d, lon_fine_2d = np.meshgrid(lat_fine, lon_fine, indexing='ij')
    fine_points = np.column_stack([lat_fine_2d.ravel(), lon_fine_2d.ravel()])
    
    # Upsample to fine regular grid
    sst_upsampled = interp_fine(fine_points).reshape(lat_fine.size, lon_fine.size)
    
    # Regrid fine regular -> irregular with linear
    interp_to_dst = RegularGridInterpolator(
        (lat_fine, lon_fine), 
        sst_upsampled,
        method='linear',
        bounds_error=False,
        fill_value=np.nan
    )
    
    dst_points = np.column_stack([dst_lat.ravel(), dst_lon.ravel()])
    result = interp_to_dst(dst_points).reshape(dst_lat.shape)
    
    return result
