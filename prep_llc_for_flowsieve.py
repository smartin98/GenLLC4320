import numpy as np
import xarray as xr
import zarr
import os

from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from pyproj import Proj
from glob import glob

from src.preprocess import *
from src.obs import *

import torch
import math
import torch.nn as nn

from torch import Size, Tensor
from tqdm import tqdm
import argparse

from datetime import timedelta

import json

import sys
sys.path.insert(0, "/nobackup/samart18/SwotDB")  # repo root, shouldn't be necessary after pip install but something goes weird with jupyter kernel...
from SwotDB import SWOTSpatialIndex, query_swot_data

def prep_for_flowsieve(ds, dx = 1.5e3, L = 1050e3, variables = ['Pred_U_subinertial', 'Pred_V_subinertial', 'True_U_subinertial', 'True_V_subinertial', 'ObsL4_Eta_subinertial', 'Pred_Eta_subinertial', 'True_Eta_subinertial']):

    # regrid to local Cartesian grid...
    
    # laea projection
    p = Proj(proj='laea', lat_0=float(ds.YC.mean()), lon_0=float(ds.XC.mean()), ellps='WGS84')
    x, y = p(ds.XC.values, ds.YC.values)
    x -= x.mean()
    y -= y.mean()
    
    # target grid
    xi = np.arange(-L/2, L/2, dx)
    yi = np.arange(-L/2, L/2, dx)
    XX, YY = np.meshgrid(xi, yi)
    
    # build triangulation once
    points = np.column_stack([x.ravel(), y.ravel()])
    tri = Delaunay(points)
    
    # interpolate all variables, all timesteps at once
    ds_interp = {}
    for var in variables:
        print(f"interpolating {var}...")
        # shape (n_points, n_times)
        vals = ds[var].values.reshape(ds.sizes['time'], -1).T
        interp_fn = LinearNDInterpolator(tri, vals)
        result = interp_fn(XX, YY)  # shape (ny, nx, n_times)
        result = np.moveaxis(result, -1, 0)  # -> (n_times, ny, nx)
        ds_interp[var] = xr.DataArray(
            result[:, np.newaxis, :, :],
            dims=['time', 'depth', 'latitude', 'longitude'],
            coords={
                'time': ds.time,
                'depth': np.array([-15.0]),
                'latitude': yi,
                'longitude': xi,
            }
        )
    
    ds_out = xr.Dataset(ds_interp)

    # calculate geostrophic currents...

    g = 9.81
    lat0 = float(ds['YC'].mean())
    om = 2 * np.pi / 86461
    f = 2 * om * np.sin(np.deg2rad(lat0))

    if 'ObsL4_Eta_subinertial' in variables:
        # apply slight smoothing to get rid of interpolation artifacts...
        ssh_smooth = gaussian_filter(ds_out['ObsL4_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 3, 3))
        ugeo_l4 = - (g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_l4 = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['ObsL4_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_l4[:,np.newaxis,:,:])
        ds_out['ObsL4_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_l4[:,np.newaxis,:,:])
    if 'SourceObsL4_Eta_subinertial' in variables:
        # apply slight smoothing to get rid of interpolation artifacts...
        ssh_smooth = gaussian_filter(ds_out['SourceObsL4_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 3, 3))
        ugeo_l4 = - (g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_l4 = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['ObsL4_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_l4[:,np.newaxis,:,:])
        ds_out['ObsL4_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_l4[:,np.newaxis,:,:])

    if 'True_Eta_subinertial' in variables:
        ugeo_true = - (g/f) * np.gradient(ds_out['True_Eta_subinertial'].isel(depth = 0).values)[1] / dx
        vgeo_true = (g/f) * np.gradient(ds_out['True_Eta_subinertial'].isel(depth = 0).values)[2] / dx
        ds_out['True_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_true[:,np.newaxis,:,:])
        ds_out['True_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_true[:,np.newaxis,:,:])

    if 'Pred_Eta_subinertial' in variables:
        ssh_smooth = gaussian_filter(ds_out['Pred_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 3, 3))
        ugeo_pred = - (g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_pred = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['Pred_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_pred[:,np.newaxis,:,:])
        ds_out['Pred_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_pred[:,np.newaxis,:,:])

    ds_out.attrs['lat0_deg'] = lat0
    ds_out.attrs['f'] = f
    ds_out.attrs['f_units'] = 's-1'
    ds_out.attrs['dx_m'] = dx

    return ds_out

def preprocess_patch_debug(t,i,j,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = 256, t_size = 5*24, time_window = 12, has_k = True):
    if has_k:
        ds_plot = ds_surf.isel(k=0,
                               i=slice(i,i+size),
                               j=slice(j,j+size),
                               i_g=slice(i,i+size),
                               j_g=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
    else:
        ds_plot = ds_surf.isel(i=slice(i,i+size),
                               j=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
    if ds_fluxes is not None:
        ds_plot_fluxes = ds_fluxes.isel(i=slice(i,i+size),
                               j=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
        ds_plot_SI = ds_SI.isel(i=slice(i,i+size),
                               j=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
    if has_k:
        ds_plot_uv = ds_uv.isel(k=0,
                               i=slice(i,i+size),
                               j=slice(j,j+size),
                               i_g=slice(i,i+size),
                               j_g=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
    else:
        ds_plot_uv = ds_uv.isel(i=slice(i,i+size),
                               j=slice(j,j+size),
                               i_g=slice(i,i+size),
                               j_g=slice(j,j+size),
                               time=slice(t-t_size,t+2*t_size)
                              ).load()
    
    ds_plot['Eta'] = (['time','j','i'],detrend_plane_batch(ds_plot['Eta'])) # remove BT tides
    ds_plot_uv['U'] = (['time','j','i_g'],detrend_plane_batch(ds_plot_uv['U'])) # remove BT tides
    ds_plot_uv['V'] = (['time','j_g','i'],detrend_plane_batch(ds_plot_uv['V'])) # remove BT tides

    # calculate inertial frequency
    g = 9.81
    om = 2 * np.pi/86461
    f = float(2 * om * np.sin(np.deg2rad(ds_plot['YC'].mean())))

    # low-pass filter SSH, u, v at 1.1f
    f_cutoff = np.abs(f) / 1.1 / (2*np.pi)  # Hz
    fftw_filter.set_cutoff(f_cutoff)    
    eta_f = fftw_filter.apply(ds_plot['Eta'].values)
    u_f = fftw_filter.apply(ds_plot_uv['U'].values)
    v_f = fftw_filter.apply(ds_plot_uv['V'].values)
    ds_plot['Eta_subinertial'] = (ds_plot['Eta'].dims, eta_f)
    ds_plot['U_subinertial'] = (ds_plot['Eta'].dims, u_f)
    ds_plot['V_subinertial'] = (ds_plot['Eta'].dims, v_f)
    ds_plot['U'] = (ds_plot['Eta'].dims, ds_plot_uv['U'].values)
    ds_plot['V'] = (ds_plot['Eta'].dims, ds_plot_uv['V'].values)
    if has_k:
        ds_plot['oceTAUX'] = (ds_plot['Eta'].dims, ds_plot['oceTAUX'].values)
        ds_plot['oceTAUY'] = (ds_plot['Eta'].dims, ds_plot['oceTAUY'].values)
        ds_plot['oceQsw'] = (ds_plot['Eta'].dims, ds_plot_fluxes['oceQsw'].values)
        ds_plot['oceFWflx'] = (ds_plot['Eta'].dims, ds_plot_fluxes['oceFWflx'].values)
        ds_plot['SIarea'] = (ds_plot['Eta'].dims, ds_plot_SI['SIarea'].values)
    

    ds_plot = ds_plot.isel(time=slice(t_size,-t_size)) # trim extra time padding added to avoid FFT artifacts
    if has_k:
        ds_plot_coarse = ds_plot.coarsen({'time':time_window}).mean().drop_vars(['i_g','j_g']).drop_dims(['i_g', 'j_g'])#.reset_coords(drop = True)
    else:
        ds_plot_coarse = ds_plot.coarsen({'time':time_window}).mean()

    phases = np.zeros(ds_plot_coarse['time'].shape[0])

    for t in range(ds_plot_coarse['time'].shape[0]):
        t_phase = np.random.randint(time_window)
        phases[t] = t_phase
        ds_plot_coarse['Eta'][t,] = ds_plot['Eta'].isel(time=t*time_window + t_phase) #pick random time step to save unbalanced SSH field

    return ds_plot_coarse, phases
    

def main() -> None:
    # Initialize distributed environment for training

    ring_path = False

    with open('agulhas_normalisations_updated.json', 'r') as file:
        normalisations = json.load(file)

    start = np.datetime64("2011-11-20T00:00:00")
    dates = start + np.arange(0, 350, 4) * np.timedelta64(1, 'D')
    
    if ring_path:
        ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
    else:
        ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
    
    t0_full_list = [int(np.argwhere(ds_surf['time'].values == l)) for l in dates]

    for idx, t0 in enumerate(t0_full_list):

        if ring_path:
            save_dir = f'llc_ground_truth_cascade_ring_path/start_date{str(dates[idx])[:10]}'
        else:
            save_dir = f'llc_ground_truth_cascade_arc/start_date{str(dates[idx])[:10]}'
    
        os.makedirs(save_dir, exist_ok = True)

    
        if ring_path:
            i0, j0 = 10, 10
        else:
            i0, j0 = 1050, 740
        
        t = 5
        h = 256
        w = 256

        if ring_path:
            dx = float(ds_surf['dxF'].mean().values)
        else:
            dx = 1.6e3
     
        B, C, T, H, W = 1, 5, 8, 700, 700
        
        # Temporal coarsening window used in preprocessing
        t_mean_window = 12  # 12-hourly averaging
        
        # Define channels
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']
        
        if ring_path:
            ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
            ds_uv = xr.open_zarr('input_data/ring_path_uv_export_large_chunk_parallel.zarr')
            ds_fluxes = None
            ds_SI = None
        else:
            ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
            ds_uv = xr.open_zarr('input_data/agulhas_llc_uv15m.zarr')
            ds_fluxes = xr.open_zarr('input_data/agulhas_llc_fluxes.zarr')
            ds_SI = xr.open_zarr('input_data/agulhas_llc_SIarea.zarr')
            
        size   = H
        t_size = (T+1)//2 * 24  # timesteps per patch
        
        dt     = (ds_surf['Eta'].time[1] - ds_surf['Eta'].time[0]).dt.total_seconds().item()
        om     = 2 * np.pi / 86461
        f      = float(2 * om * np.sin(np.deg2rad(ds_surf['YC'].isel(i=slice(i0,i0+H), j = slice(j0, j0+W)).mean())))
        f_cutoff = np.abs(f) / (1.1 * 2 * np.pi)
    
        threads = max(1, os.cpu_count())
        
        fftw_filter = FFTWLowpassFilter(
            shape=(3 * t_size, size, size),
            dt=dt, f_cutoff=f_cutoff, threads=threads
        )

        if ring_path:
            ds_patch, phases = preprocess_patch_debug(t0,i0,j0,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = size, t_size = t_size, time_window = 12, has_k = False)
        else:
            ds_patch, phases = preprocess_patch_debug(t0,i0,j0,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = size, t_size = t_size, time_window = 12)
    
        x_patch = np.zeros((T,5,H,W))
        x_patch[:,0] = (ds_patch['Eta_subinertial'].isel(time=slice(0,T)).values - normalisations['Eta_subinertial']['mean'])
        x_patch[:,3] = (ds_patch['U_subinertial'].isel(time=slice(0,T)).values - normalisations['U_subinertial']['mean'])
        x_patch[:,4] = (ds_patch['V_subinertial'].isel(time=slice(0,T)).values - normalisations['V_subinertial']['mean'])
        sst_mean = float(ds_patch['Theta'].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
        x_patch[:,1] = (ds_patch['Theta'].isel(time=slice(0,T)).values - sst_mean)
        sss_mean = float(ds_patch['Salt'].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
        x_patch[:,2] = (ds_patch['Salt'].isel(time=slice(0,T)).values - sss_mean)
        
        ds_output = xr.Dataset(coords=ds_patch.coords)

        ds_output['True_Eta_subinertial'] = (('time', 'j', 'i'), x_patch[:,0,])
        ds_output['True_Theta'] = (('time', 'j', 'i'), x_patch[:,1,])
        ds_output['True_Salt'] = (('time', 'j', 'i'), x_patch[:,2,])
        ds_output['True_U_subinertial'] = (('time', 'j', 'i'), x_patch[:,3,])
        ds_output['True_V_subinertial'] = (('time', 'j', 'i'), x_patch[:,4,])

        ds_output = prep_for_flowsieve(ds_output, variables = ['True_U_subinertial', 'True_V_subinertial','True_Eta_subinertial'], L = 1000e3, dx = 1e3)

        path = os.path.join(save_dir, f"llc4320_truth.nc")

        try: 
            os.remove(path)
        except FileNotFoundError: 
            pass
        ds_output.isel(time=slice(None, None, 4)).to_netcdf(path, mode = 'w') # save out every other day step for ease...


if __name__ == "__main__":
    main()
