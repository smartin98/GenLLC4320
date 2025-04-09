import numpy as np
import xarray as xr
import os
from src.preprocess import *
import sys

def str2bool(s):
    return s.lower() in ('true', '1', 'yes', 'y')

train = str2bool(sys.argv[1])

ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
ds_uv = xr.open_zarr('input_data/agulhas_llc_uv15m.zarr')

size = 256
t_size = 5*24
threads = 64

if train:
    ds_surf = ds_surf.sel(time = slice('2011-11-14',None))
    ds_uv = ds_uv.sel(time = slice('2011-11-14',None))
    save_dir = 'input_data/train_agulhas_cache_12hr_comp/'
else:
    ds_surf = ds_surf.sel(time = slice(None,'2011-11-14'))
    ds_uv = ds_uv.sel(time = slice(None,'2011-11-14'))
    save_dir = 'input_data/train_agulhas_cache_12hr_comp/'
    
dt = (ds_surf['Eta'].time[1] - ds_surf['Eta'].time[0]).dt.total_seconds().item()

g = 9.81
om = 2 * np.pi/86461
f = float(2 * om * np.sin(np.deg2rad(ds_surf['YC'].mean())))

f_cutoff = np.abs(f) / 1.1 / (2*np.pi)  # Hz

fftw_filter = FFTWLowpassFilter(shape=(3*t_size, size, size), dt=dt, f_cutoff=f_cutoff, threads = threads)


max_counter = 20000
counter = 0

while counter < max_counter:
    i = np.random.randint(0,ds_surf.sizes['i'] - size)
    j = np.random.randint(0,ds_surf.sizes['j'] - size)
    t = np.random.randint(t_size,ds_surf.sizes['time'] - 2*t_size)
    
    ds = preprocess_patch(t,i,j,fftw_filter,ds_surf,ds_uv, size = 256, t_size = 5*24, time_window = 12)

    n_files = len(os.listdir(save_dir))
    ds.to_netcdf(savedir+f'patch{n_files+1}.nc')
    counter += 1
