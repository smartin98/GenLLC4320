import os
import numpy as np
import xarray as xr
from SwotDB import SWOTSpatialIndex, query_swot_data
from src.obs import *

def setup_patch_coords(start_date,i,j,ds_surf, H = 256, W = 256, T = 20, t_window = 12):

    times = np.array([start_date + np.timedelta64(t_window * t, 'h') for t in range(T)])
    
    ds_plot = ds_surf.isel(i=slice(i,i+H),
                           j=slice(j,j+W),
                           i_g=slice(i,i+H),
                           j_g=slice(j,j+W),
                           time=0
                          ).load()

    ds_output = xr.Dataset(coords=ds_plot.coords).assign_coords(time=("time", times))

    ds_output['Theta'] = (('time', 'j', 'i'), np.ones((times.shape[0], W, H)))

    return ds_output


i0, j0, t0 = 10, 10, 500  # Starting indices

B, C, T, H, W = 1, 5, 20, 700, 700

ring_path = True

if ring_path:
    outdir = f'input_data/obs_coverage/ringpath_i{i0}_j{j0}_H{H}_W{W}_T{T}'
else:
    outdir = f'input_data/obs_coverage/i{i0}_j{j0}_H{H}_W{W}_T{T}'
os.makedirs(outdir, exist_ok = True)


# Temporal coarsening window used in preprocessing
t_mean_window = 12  # 12-hourly averaging

coarse_trim = 1

# Load datasets
train = False
if train:
    time_sel = dict(time=slice('2011-11-14', None))
else:
    time_sel = dict(time=slice(None, '2011-11-14'))

if ring_path:
    ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
    ds_uv = xr.open_zarr('input_data/ring_path_uv_export_large_chunk_parallel.zarr')
    ds_surf = xr.merge([ds_surf, ds_uv],compat='override')
else:
    ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr').sel(**time_sel).isel(k=0)
    
index = SWOTSpatialIndex.load('/nobackup/samart18/SwotDB/swot_index_L3_LR_SSH_EXPERT_2.0')


# loop over full year to find obs coverage
for t in range(365//10 + 1):
    start_date = np.datetime64('2024-01-01T06:00:00.000000000') + np.timedelta64(10 * t, 'D')
    ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T)
    mask, l3_obs = fetch_l3_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, swot_idx=index, return_obs = True, obs_year = 2024)
    np.save(os.path.join(outdir, f"mask_{start_date}.npy"), mask)
    np.save(os.path.join(outdir, f"obs_{start_date}.npy"), l3_obs)