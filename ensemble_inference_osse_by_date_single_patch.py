import numpy as np
import xarray as xr
import zarr
import os

from src.dataloaders import *
from src.models import *
from src.embedding import *
from src.distributed_sda import *
from src.preprocess import *
from src.obs import fetch_l3_obs, downsample_btchw, smooth_background, temporal_mean_and_gaussian, override_year
from src.multidiffusion import *

from physicsnemo import Module
import torch
import math
import torch.nn as nn
# from typing import *
from torch import Size, Tensor
from tqdm import tqdm
import argparse

from datetime import timedelta

import json

import sys
#sys.path.insert(0, "/nobackup/samart18/SwotDB")  # repo root, shouldn't be necessary after pip install but something goes weird with jupyter kernel...
from SwotDB import SWOTSpatialIndex, query_swot_data
from physicsnemo.distributed import DistributedManager

def vorticity(u,v):
    return np.gradient(v)[1] - np.gradient(u)[0]


def set_ensemble_seed(base_seed, member, device):
    if torch.distributed.get_rank() == 0:
        seed = (base_seed + member * 10007) % (2**63 - 1)
    else:
        seed = 0

    seed = torch.tensor(seed, device=device)
    torch.distributed.broadcast(seed, src=0)

    seed = int(seed.item())
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    return seed

def second_of_day(dt_array: np.ndarray) -> np.ndarray:
    """Return fractional seconds since midnight for each datetime64[ns]."""
    dt = dt_array.astype('datetime64[s]')
    midnight = dt_array.astype('datetime64[D]')
    return (dt - midnight).astype(float)

def day_of_year(dt_array: np.ndarray) -> np.ndarray:
    """Return day of year (1–366) for each datetime64[ns]."""
    year_start = dt_array.astype('datetime64[Y]')
    return (dt_array.astype('datetime64[D]') - year_start).astype(int) + 1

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

def rank_subset(arr: np.ndarray, rank: int, world_size: int) -> np.ndarray:
    return arr[rank::world_size]


def main() -> None:
    # Initialize distributed environment for training
    DistributedManager.initialize()
    dist = DistributedManager()
    device = dist.device

    rank = dist.rank

    eta_subinertial_ablation = True

    ring_path = True
    if ring_path:
        selected_dates = np.load('input_data/single_patch_ring_path_selected_dates.npy')
        selected_i0s = np.load('input_data/single_patch_ring_path_selected_i0.npy')
        selected_j0s = np.load('input_data/single_patch_ring_path_selected_j0.npy')
    else:
        selected_dates = np.load('input_data/single_patch_arc_selected_dates.npy')
        selected_i0s = np.load('input_data/single_patch_arc_selected_i0.npy')
        selected_j0s = np.load('input_data/single_patch_arc_selected_j0.npy')

    if ring_path:
        # subset to only do ensemble inference on 1/4th of the patches used for cascade for efficiency
        selected_dates = selected_dates[::4]
        selected_i0s = selected_i0s[::4]
        selected_j0s = selected_j0s[::4]
    else:
        # subset to only data from the spinup period that wasn't used during training...
        time_min = np.datetime64('2024-10-01T00:00:00')
        time_max = np.datetime64('2024-11-14T00:00:00')
        indices = np.where((selected_dates >= time_min) & (selected_dates <= time_max))[0]
        selected_dates = selected_dates[indices]
        selected_i0s = selected_i0s[indices]
        selected_j0s = selected_j0s[indices]

    selected_dates = rank_subset(selected_dates, rank = dist.rank, world_size = dist.world_size)
    selected_i0s = rank_subset(selected_i0s, rank = dist.rank, world_size = dist.world_size)
    selected_j0s = rank_subset(selected_j0s, rank = dist.rank, world_size = dist.world_size)
    
    
    llc_dates = []
    if ring_path:
        for t in selected_dates:
            if t < np.datetime64("2024-11-12T00:00:00"):
                llc_dates.append(override_year(np.array([t]), 2012)[0])
            else:
                llc_dates.append(override_year(np.array([t]), 2011)[0])
    else:
        for t in selected_dates:
            llc_dates.append(override_year(np.array([t]), 2011)[0])

    
    
    for idx in range(selected_dates.shape[0]):

        if ring_path:
            ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
        else:
            ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
        
        t0 = [int(np.argwhere(ds_surf['time'].values == l)) for l in llc_dates]
    
        t0 = t0[idx] # select the time for this inference script...
    
        print(f'Inferencing for t0 = {t0}, corresponding to {ds_surf['time'].values[t0]}')
    
        N_ENSEMBLE = 20
        
        torch.manual_seed(42 + rank)

        if ring_path:
            i0, j0 = selected_i0s[idx] + 10, selected_j0s[idx] + 10
        else:
            i0, j0 = selected_i0s[idx] + 1050, selected_j0s[idx] + 740
            
        t0, i0, j0 = int(t0), int(i0), int(j0)
        if ring_path:
            save_dir = f'osse_ensemble_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/osse_preds_ring_path_i0{i0}_j0{j0}_t0{t0}'
        else:
            save_dir = f'osse_ensemble_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/osse_preds_arc_i0{i0}_j0{j0}_t0{t0}'

        if eta_subinertial_ablation:
            parent = os.path.dirname(save_dir)
            final = os.path.basename(save_dir)
            save_dir = os.path.join(parent, 'eta_subinertial_ablation_' + final)
    
        os.makedirs(save_dir, exist_ok = True)
        
        t = 5
        h = 256
        w = 256
    
        # L4 obs operator coarse-graining scales...
        sigma_ssh = 30e3
        sigma_sst = 15e3
        sigma_sss = 30e3
        sigma_uv = 100e3
        if ring_path:
            dx = float(ds_surf['dxF'].mean().values)
        else:
            dx = 1.6e3
        
        sigma_ssh_px = sigma_ssh / dx
        sigma_sst_px = sigma_sst / dx
        sigma_sss_px = sigma_sss / dx
        sigma_uv_px = sigma_uv / dx
        
        B, C, T, H, W = 1, 5, 5, 256, 256
        
        
        # Temporal coarsening window used in preprocessing
        t_mean_window = 12  # 12-hourly averaging
    
        index = SWOTSpatialIndex.load('/nobackup/samart18/SwotDB/swot_index_L3_LR_SSH_EXPERT_2.0')
        
        # Load normalisations
        with open('agulhas_normalisations.json', 'r') as file:
            normalisations = json.load(file)
        
        # Define channels
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']
        condition_channels = ['oceTAUX', 'oceTAUY', 'oceQsw']
        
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
        

        conditionings = torch.from_numpy(np.zeros((1,5,3))).to(device)
    
        size   = H
        t_size = T * 12  # timesteps per patch
        
        dt     = (ds_surf['Eta'].time[1] - ds_surf['Eta'].time[0]).dt.total_seconds().item()
        om     = 2 * np.pi / 86461
        f      = float(2 * om * np.sin(np.deg2rad(ds_surf['YC'].isel(i=slice(i0,i0+H), j = slice(j0, j0+W)).mean())))
        f_cutoff = np.abs(f) / (1.1 * 2 * np.pi)
    
        threads = max(1, os.cpu_count() // 8)
        
        fftw_filter = FFTWLowpassFilter(
            shape=(3 * t_size, size, size),
            dt=dt, f_cutoff=f_cutoff, threads=threads
        )

        if ring_path:
            ds_patch, phases = preprocess_patch_debug(t0,i0,j0,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = size, t_size = t_size, time_window = 12, has_k = False)
        else:
            ds_patch, phases = preprocess_patch_debug(t0,i0,j0,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = size, t_size = t_size, time_window = 12)
    
        x_patch = np.zeros((T,5,H,W))
        if eta_subinertial_ablation:
            x_patch[:,0] = (ds_patch['Eta'].isel(time=slice(0,T)).values - normalisations['Eta_subinertial']['mean'])/normalisations['Eta_subinertial']['std'] # ABLATION WHERE WE OBSERVE TOTAL SSH RATHER THAN SUB-INERTIAL (AS IN REAL WORLD SWOT)
        else:
            x_patch[:,0] = (ds_patch['Eta_subinertial'].isel(time=slice(0,T)).values - normalisations['Eta_subinertial']['mean'])/normalisations['Eta_subinertial']['std']
        x_patch[:,3] = (ds_patch['U_subinertial'].isel(time=slice(0,T)).values - normalisations['U_subinertial']['mean'])/normalisations['U_subinertial']['std']
        x_patch[:,4] = (ds_patch['V_subinertial'].isel(time=slice(0,T)).values - normalisations['V_subinertial']['mean'])/normalisations['V_subinertial']['std']
        sst_mean = float(ds_patch['Theta'].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
        x_patch[:,1] = (ds_patch['Theta'].isel(time=slice(0,T)).values - sst_mean)/normalisations['Theta']['std']
        sss_mean = float(ds_patch['Salt'].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
        x_patch[:,2] = (ds_patch['Salt'].isel(time=slice(0,T)).values - sss_mean)/normalisations['Salt']['std']
        
        x_patch = x_patch[np.newaxis,]
            
        mask = fetch_l3_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, swot_idx=index)
    
        mask = mask[np.newaxis,].astype('bool')
    
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']
    
        std = 0.1
        y = x_patch * mask    
        std = 0.1 * np.ones(y.shape) * mask
    
        x_star = torch.from_numpy(x_patch).to(torch.float32)
        y = torch.from_numpy(y).to(torch.float32)
        std = torch.from_numpy(std).to(torch.float32)

        # coarsen SST to mimic SEVIRI resolution...
        x_seviri = temporal_mean_and_gaussian(x_star, n_t = 1, sigmas = [None, 3, None, None, None]).contiguous()
        
        y = x_seviri * (torch.from_numpy(mask))
    
        y_coarse = temporal_mean_and_gaussian(x_star, n_t = 5, sigmas = [sigma_ssh_px, sigma_sst_px, sigma_sss_px, sigma_uv_px, sigma_uv_px]).contiguous() 
        std_coarse = torch.ones_like(y_coarse) * 0.5

        doy = day_of_year(ds_patch['time'].isel(time=slice(0,T)).values)
        sod = second_of_day(ds_patch['time'].isel(time=slice(0,T)).values)
    
        B = 1
        doy = torch.from_numpy(doy).to(torch.float32).expand(B, -1)
        sod = torch.from_numpy(sod).to(torch.float32).expand(B, -1)
    
        lon = torch.from_numpy(ds_patch['XC'].values).to(torch.float32).expand(B, -1, -1)

        x_star = x_star.to(device)
        y = y.to(device)
        std = std.to(device)
        y_coarse = y_coarse.to(device)
        std_coarse = std_coarse.to(device)
        doy = doy.to(device)
        sod = sod.to(device)
        lon = lon.to(device)
        conditionings = conditionings.to(device)
    
        eta = 1e-4
        gamma = 5e-2

    
        #MoE
        n = 5750016
        model_small = Module.from_checkpoint('outputs/LLC_diffusion_checkpoints/checkpoints_agulhas_llc4320_5step_256x256_small_sigma_expert_1e-3_1_bignet_sigdata1/EDMVideoPrecond.0.'+str(n)+'.mdlus')
        model_small = model_small.to(device)
        
        n = 5750016
        model_large = Module.from_checkpoint('outputs/LLC_diffusion_checkpoints/checkpoints_agulhas_llc4320_5step_256x256_large_sigma_expert_1e-1_200_bignet_sigdata1/EDMVideoPrecond.0.'+str(n)+'.mdlus')
        model_large = model_large.to(device)
    
        model_small.eval()
        model_large.eval()
    
        score_net = eps_edm(
            model_small,
            model_large,
            sigma_divide = 0.5,
            shape = (),
        ).to(device)
        
        posterior_score = SinglePatchGaussianScore(
            y = y.to(device),
            std = std.to(device),
            score_net = score_net,
            gamma = gamma,
            alpha = "cos",
            eta = eta,
            world_size = 1,
            rank = 0,
            t = 5,
            h = 256,
            w = 256,
            s_t = 1,
            s_h = 148,
            s_w = 148,
            batch_per_gpu = 1,
            coarse_sigmas = [sigma_ssh_px, sigma_sst_px, sigma_sss_px, sigma_uv_px, sigma_uv_px],
            y_coarse = y_coarse.to(device),
            std_coarse = std_coarse.to(device),
            coarse_l3 = True,
        )
        
        
        sde = VPSDE(
            posterior_score,
            shape=(1,5,5,256,256),
            eta = eta,
            alpha = 'cos'
        ).to(device)
    
    
        for m in range(N_ENSEMBLE):    
            x = sde.sample((), 
               steps=196, 
               corrections=5, 
               tau=0.2, 
               day_of_year = doy, 
               second_of_day = sod, 
               lon = lon, 
               class_labels = conditionings, 
            ).cpu().numpy()
    
            
            x_output = x.copy()# + x_background.cpu().numpy() # add back in background fields
            x_output[:,:,0] = x_output[:,:,0] * normalisations['Eta_subinertial']['std']
            x_output[:,:,1] = x_output[:,:,1] * normalisations['Theta']['std']
            x_output[:,:,2] = x_output[:,:,2] * normalisations['Salt']['std']
            x_output[:,:,3] = x_output[:,:,3] * normalisations['U_subinertial']['std']
            x_output[:,:,4] = x_output[:,:,4] * normalisations['V_subinertial']['std']
    
            x_star_output = x_star.cpu().numpy() # + x_background.cpu().numpy() # add back in background fields
            x_star_output[:,:,0] = x_star_output[:,:,0] * normalisations['Eta_subinertial']['std']
            x_star_output[:,:,1] = x_star_output[:,:,1] * normalisations['Theta']['std']
            x_star_output[:,:,2] = x_star_output[:,:,2] * normalisations['Salt']['std']
            x_star_output[:,:,3] = x_star_output[:,:,3] * normalisations['U_subinertial']['std']
            x_star_output[:,:,4] = x_star_output[:,:,4] * normalisations['V_subinertial']['std']
    
            y_output = y.cpu().numpy()
            y_output[y_output == 0] = np.nan
            y_output = y_output # + x_background.cpu().numpy() # add back in background fields
            y_output[:,:,0] = y_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_output[:,:,1] = y_output[:,:,1] * normalisations['Theta']['std']
            y_output[:,:,2] = y_output[:,:,2] * normalisations['Salt']['std']
            y_output[:,:,3] = y_output[:,:,3] * normalisations['U_subinertial']['std']
            y_output[:,:,4] = y_output[:,:,4] * normalisations['V_subinertial']['std']
    
            y_coarse_output = y_coarse.cpu().numpy()
            y_coarse_output[y_coarse_output == 0] = np.nan
            y_coarse_output = y_coarse_output #+ x_background.cpu().numpy() # add back in background fields
            y_coarse_output[:,:,0] = y_coarse_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_coarse_output[:,:,1] = y_coarse_output[:,:,1] * normalisations['Theta']['std']
            y_coarse_output[:,:,2] = y_coarse_output[:,:,2] * normalisations['Salt']['std']
            y_coarse_output[:,:,3] = y_coarse_output[:,:,3] * normalisations['U_subinertial']['std']
            y_coarse_output[:,:,4] = y_coarse_output[:,:,4] * normalisations['V_subinertial']['std']
    
            ds_output = xr.Dataset(coords=ds_patch.coords)
            ds_output['Pred_Eta_subinertial'] = (('time', 'j', 'i'), x_output[0,:,0,])
            ds_output['Pred_Theta'] = (('time', 'j', 'i'), x_output[0,:,1,])
            ds_output['Pred_Salt'] = (('time', 'j', 'i'), x_output[0,:,2,])
            ds_output['Pred_U_subinertial'] = (('time', 'j', 'i'), x_output[0,:,3,])
            ds_output['Pred_V_subinertial'] = (('time', 'j', 'i'), x_output[0,:,4,])
    
            ds_output['True_Eta_subinertial'] = (('time', 'j', 'i'), x_star_output[0,:,0,])
            ds_output['True_Theta'] = (('time', 'j', 'i'), x_star_output[0,:,1,])
            ds_output['True_Salt'] = (('time', 'j', 'i'), x_star_output[0,:,2,])
            ds_output['True_U_subinertial'] = (('time', 'j', 'i'), x_star_output[0,:,3,])
            ds_output['True_V_subinertial'] = (('time', 'j', 'i'), x_star_output[0,:,4,])
    
            ds_output['ObsL3_Eta_subinertial'] = (('time', 'j', 'i'), y_output[0,:,0,])
            ds_output['ObsL3_Theta'] = (('time', 'j', 'i'), y_output[0,:,1,])
            ds_output['ObsL3_Salt'] = (('time', 'j', 'i'), y_output[0,:,2,])
            ds_output['ObsL3_U_subinertial'] = (('time', 'j', 'i'), y_output[0,:,3,])
            ds_output['ObsL3_V_subinertial'] = (('time', 'j', 'i'), y_output[0,:,4,])
    
            ds_output['ObsL4_Eta_subinertial'] = (('time', 'j', 'i'), y_coarse_output[0,:,0,])
            ds_output['ObsL4_Theta'] = (('time', 'j', 'i'), y_coarse_output[0,:,1,])
            ds_output['ObsL4_Salt'] = (('time', 'j', 'i'), y_coarse_output[0,:,2,])
            ds_output['ObsL4_U_subinertial'] = (('time', 'j', 'i'), y_coarse_output[0,:,3,])
            ds_output['ObsL4_V_subinertial'] = (('time', 'j', 'i'), y_coarse_output[0,:,4,])
            path = os.path.join(save_dir, f"osse_pred_ens{m:03d}.nc")

            try: 
                os.remove(path)
            except FileNotFoundError: 
                pass
            ds_output.to_netcdf(path, mode = 'w')
        
if __name__ == "__main__":
    main()
