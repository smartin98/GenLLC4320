import numpy as np
import xarray as xr
import os
import sys
import shutil
from src.preprocess import FFTWLowpassFilter, preprocess_patch

def str2bool(s):
    return s.lower() in ('true','1','yes','y')

# ----------------------------
# User arguments
# ----------------------------
train = str2bool(sys.argv[1])
n_new = 100000  # 20000   # number of patches to add each run

# ----------------------------
# Paths and time slicing
# ----------------------------
if train:
    store_path = 'input_data/train_agulhas_updated.zarr'
    time_sel   = dict(time=slice('2011-11-14', None))
else:
    store_path = 'input_data/val_agulhas_updated.zarr'
    time_sel   = dict(time=slice(None, '2011-11-14'))

# ----------------------------
# Open source datasets
# ----------------------------
ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr').sel(**time_sel)
ds_uv   = xr.open_zarr('input_data/agulhas_llc_uv15m.zarr').sel(**time_sel)
ds_fluxes   = xr.open_zarr('input_data/agulhas_llc_fluxes.zarr').sel(**time_sel)
ds_SI   = xr.open_zarr('input_data/agulhas_llc_SIarea.zarr').sel(**time_sel)

# ----------------------------
# Precompute filter parameters
# ----------------------------
size   = 256
t_size = 5 * 24  # timesteps per patch

dt     = (ds_surf['Eta'].time[1] - ds_surf['Eta'].time[0]).dt.total_seconds().item()
om     = 2 * np.pi / 86461
f      = float(2 * om * np.sin(np.deg2rad(ds_surf['YC'].mean())))
f_cutoff = np.abs(f) / (1.1 * 2 * np.pi)

fftw_filter = FFTWLowpassFilter(
    shape=(3 * t_size, size, size),
    dt=dt, f_cutoff=f_cutoff, threads=64
)

# ----------------------------
# Variables to retain
# ----------------------------
vars_to_keep = [
    'Eta',
    'Eta_subinertial',
    'Theta',
    'Salt',
    'U_subinertial',
    'V_subinertial',
    'oceTAUX',
    'oceTAUY',
    'oceQsw',
    'oceFWflx',
]

# ----------------------------
# Determine write mode
# ----------------------------
if os.path.exists(store_path):
    # appending
    mode = 'a'
    ds_meta = xr.open_zarr(store_path)
    already = ds_meta.sizes.get('patch', 0)
    print(f"[INFO] Existing store found with {already} patches. Appending {n_new} more.")
    first_write = False
else:
    # first time: remove any half-baked store, then fresh write
    if os.path.exists(store_path):
        shutil.rmtree(store_path)
    mode = 'w'
    already = 0
    print(f"[INFO] No existing store found. Creating new store and writing {n_new} patches.")
    first_write = True

# ----------------------------
# If first write: define encoding
# ----------------------------
if first_write:
    patch_chunk = 4  # how many patches per chunk
    # we assume each ds[var] has dims (time, y, x) = (t_size, size, size)
    encoding = {
        var: {'chunks': (patch_chunk,int(t_size/12), size, size)}
        for var in vars_to_keep
    }
    encoding['patch_time'] = {'chunks': (patch_chunk,t_size)}
    encoding['patch_i'] = {'chunks': (patch_chunk,size)}
    encoding['patch_j'] = {'chunks': (patch_chunk,size)}
    encoding['super_inertial_phase'] = {'chunks': (patch_chunk,t_size)}
else:
    encoding = None  # inherited from existing store

# ----------------------------
# Main loop: generate & write patches
# ----------------------------
counter = 0
while counter < n_new:
    checking = True
    while checking:
        # random spatial & temporal indices
        i  = np.random.randint(0, ds_surf.sizes['i'] - size)
        j  = np.random.randint(0, ds_surf.sizes['j'] - size)
        t0 = np.random.randint(t_size, ds_surf.sizes['time'] - 2*t_size)
    
        # preprocess patch → Dataset with dims (time, y, x)
        ds, phases = preprocess_patch(
            t0, i, j, fftw_filter,
            ds_surf, ds_uv, ds_fluxes, ds_SI,
            size=size, t_size=t_size,
            time_window=12
        )
        if (np.size(ds['Theta'].values[np.isnan(ds['Theta'].values)]) == 0) and (np.size(ds['U_subinertial'].values[np.isnan(ds['U_subinertial'].values)]) == 0) and (np.size(ds['V_subinertial'].values[np.isnan(ds['V_subinertial'].values)]) == 0): # avoid training on any examples with missing pixels (e.g. land)
            if float(np.nansum(ds['SIarea'].values)) == 0: # avoid training on any examples with sea ice present
                checking = False

    # ds_coords = ds[['XC','YC','CS','SN','time','Depth','dxF','dyF','hFacC','i','j','rA']]
    # select variables & clear their attrs
    ds = ds[vars_to_keep]
    for v in ds.data_vars:
        ds[v].attrs.clear()

    ds['patch_time'] = ('time', ds['time'].values)
    ds['super_inertial_phase'] = ('time', phases)
    ds['patch_i'] = ('i', ds['i'].values)
    ds['patch_j'] = ('j', ds['j'].values)

    ds = ds.expand_dims('patch')
    

    ds.to_zarr(
        store_path,
        mode='w' if first_write else 'a',
        append_dim=None if first_write else 'patch',
        encoding = encoding,
        consolidated = False,
        zarr_version=2
    )

    # after first write, switch to append mode & drop encoding
    if first_write:
        first_write = False
        mode = 'a'
        encoding = None

    counter += 1
    if counter % 1000 == 0:
        print(f"[INFO] {counter}/{n_new} patches written.")

# ----------------------------
# Consolidate metadata
# ----------------------------
xr.consolidate_metadata(store_path)

print(f"[DONE] Store now contains {already + n_new} total patches.")
