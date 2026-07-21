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

def parse_args():
    parser = argparse.ArgumentParser(description="flow sieve prep options")
    parser.add_argument('--ring_path', action='store_true', default=False)
    return parser.parse_args()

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
        ssh_smooth = gaussian_filter(ds_out['ObsL4_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 10, 10))
        ugeo_l4 = - (g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_l4 = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['ObsL4_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_l4[:,np.newaxis,:,:])
        ds_out['ObsL4_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_l4[:,np.newaxis,:,:])
    if 'SourceObsL4_Eta_subinertial' in variables:
        # apply slight smoothing to get rid of interpolation artifacts...
        ssh_smooth = gaussian_filter(ds_out['SourceObsL4_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 10, 10))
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
        ssh_smooth = gaussian_filter(ds_out['Pred_Eta_subinertial'].isel(depth = 0).values, sigma=(0, 10, 10))
        ugeo_pred = - (g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_pred = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['Pred_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_pred[:,np.newaxis,:,:])
        ds_out['Pred_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_pred[:,np.newaxis,:,:])

    ds_out.attrs['lat0_deg'] = lat0
    ds_out.attrs['f'] = f
    ds_out.attrs['f_units'] = 's-1'
    ds_out.attrs['dx_m'] = dx

    return ds_out

def setup_patch_coords(start_date,i,j,ds_surf, H = 256, W = 256, T = 20, t_window = 12, has_k = True):

    times = np.array([start_date + np.timedelta64(t_window * t, 'h') for t in range(T)])
    if has_k:
        ds_plot = ds_surf.isel(k=0,
                               i=slice(i,i+H),
                               j=slice(j,j+W),
                               i_g=slice(i,i+H),
                               j_g=slice(j,j+W),
                               time=0
                              ).load()
    else:
        ds_plot = ds_surf.isel(i=slice(i,i+H),
                               j=slice(j,j+W),
                               time=0
                              ).load()

    ds_output = xr.Dataset(coords=ds_plot.coords).assign_coords(time=("time", times))

    ds_output['Theta'] = (('time', 'j', 'i'), np.ones((times.shape[0], W, H)))

    return ds_output
    

def main() -> None:
    # Initialize distributed environment for training

    args = parse_args()

    ring_path = args.ring_path

    with open('agulhas_normalisations_updated.json', 'r') as file:
        normalisations = json.load(file)

    start = np.datetime64("2023-12-01T00:00:00")
    dates = start + np.arange(0, 365, 4) * np.timedelta64(1, 'D')
    
    if ring_path:
        ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
    else:
        ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
    
    for idx, start_date in enumerate(dates):

        if ring_path:
            save_dir = f'neurost_cascade_ring_path/start_date{str(start_date)[:10]}'
        else:
            save_dir = f'neurost_cascade_arc/start_date{str(start_date)[:10]}'
    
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

        if ring_path:
            ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T, has_k = False)
        else:
            ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T, has_k = True)
    
        x_patch = np.zeros((T,1,H,W))

        ssh_l4, sst_l4, sss_l4, u_l4, v_l4 = fetch_l4_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, device = torch.device('cpu'), sst_dir = None, sss_dir = None)

        x_patch[:,0] = ssh_l4
        
        ds_output = xr.Dataset(coords=ds_patch.coords)

        ds_output['SourceObsL4_Eta_subinertial'] = (('time', 'j', 'i'), x_patch[:,0,])

        ds_output = prep_for_flowsieve(ds_output, variables = ['SourceObsL4_Eta_subinertial'], L = 1000e3, dx = 1e3)

        path = os.path.join(save_dir, f"neurost.nc")

        try: 
            os.remove(path)
        except FileNotFoundError: 
            pass
        ds_output.isel(time=slice(None, None, 4)).to_netcdf(path, mode = 'w') # save out every other day step for ease...


if __name__ == "__main__":
    main()
