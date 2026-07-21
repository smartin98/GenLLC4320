import numpy as np
import xarray as xr
import zarr
import os

from src.dataloaders import *
from src.models import *
from src.embedding import *
from src.distributed_sda import *
from src.preprocess import *
from src.obs import *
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

def rank_subset(arr: np.ndarray, rank: int, world_size: int) -> np.ndarray:
    return arr[rank::world_size]


def main() -> None:
    DistributedManager.initialize()
    dist = DistributedManager()
    device = dist.device

    rank = dist.rank

    ring_path = False
    if ring_path:
        selected_dates = np.load('input_data/single_patch_ring_path_selected_dates.npy')
        selected_i0s = np.load('input_data/single_patch_ring_path_selected_i0.npy')
        selected_j0s = np.load('input_data/single_patch_ring_path_selected_j0.npy')
    else:
        selected_dates = np.load('input_data/single_patch_arc_selected_dates.npy')
        selected_i0s = np.load('input_data/single_patch_arc_selected_i0.npy')
        selected_j0s = np.load('input_data/single_patch_arc_selected_j0.npy')

    # subset to only do ensemble inference on 1/8th of the patches used for cascade for efficiency
    selected_dates = selected_dates[::8]
    selected_i0s = selected_i0s[::8]
    selected_j0s = selected_j0s[::8]

    selected_dates = rank_subset(selected_dates, rank = dist.rank, world_size = dist.world_size)
    selected_i0s = rank_subset(selected_i0s, rank = dist.rank, world_size = dist.world_size)
    selected_j0s = rank_subset(selected_j0s, rank = dist.rank, world_size = dist.world_size)

    
    for idx in range(selected_dates.shape[0]):

        if ring_path:
            ds_surf = xr.open_zarr('input_data/ring_path_ssh_sst_sss_export_large_chunk_parallel.zarr')
        else:
            ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
        
        start_date = selected_dates[idx]
    
    
        print(f'Inferencing for start_date = {start_date}')
    
        N_ENSEMBLE = 10
        
        torch.manual_seed(42 + rank)

        if ring_path:
            i0, j0 = selected_i0s[idx] + 10, selected_j0s[idx] + 10
        else:
            i0, j0 = selected_i0s[idx] + 1050, selected_j0s[idx] + 740
            
        i0, j0 = int(i0), int(j0)
        if ring_path:
            save_dir = f'real_world_ensemble_preds_drop_center_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_ring_path_i0{i0}_j0{j0}_start{str(start_date)[:10]}'
        else:
            save_dir = f'real_world_ensemble_preds_drop_center_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_arc_i0{i0}_j0{j0}_start{str(start_date)[:10]}'
    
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

        if ring_path:
            ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T, has_k = False)
        else:
            ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T, has_k = True)
        
        index = SWOTSpatialIndex.load('/nobackup/samart18/SwotDB/swot_index_L3_LR_SSH_EXPERT_2.0')

        print('fetching L3 obs')
        
        mask, l3_obs = fetch_l3_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, swot_idx=index, return_obs = True, obs_year = 2024, drop_center = True) # REMOVE SWOT ON THE ODD TIME STEPS FOR EVAL

        mask_no_withheld, l3_obs_no_withheld = fetch_l3_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, swot_idx=index, return_obs = True, obs_year = 2024, drop_center = False) # REMOVE SWOT ON THE ODD TIME STEPS FOR EVAL

        

        # ROLL THE CLOUDS BY ONE TIMESTEP AND ADD TO GENERATE EXTRA CLOUDS:
        # sst_mask = mask[:,1]
        # new_mask = sst_mask + np.roll(sst_mask, 1,axis=0)
        # new_mask[new_mask<2] = 0 # only retain points that are observed both with the real and fake clouds
        # new_mask[new_mask==2] = 1
        # mask[:,1] = new_mask
    
        print('fetching L4 obs')
        
        ssh_l4, sst_l4, sss_l4, u_l4, v_l4 = fetch_l4_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, device = device, obs_year = 2024)

        print('finished fetching obs')

        sst_mean = np.nanmean(sst_l4)
        sss_mean = np.nanmean(sss_l4)
        
        x_patch = l3_obs.copy()
        x_coarse = np.zeros(l3_obs.shape)
        x_coarse[:,0,] = ssh_l4
        x_coarse[:,1,] = sst_l4 - sst_mean # convert to anomalies...
        x_coarse[:,2,] = sss_l4 - sss_mean # convert to anomalies...
        x_coarse[:,3,] = u_l4
        x_coarse[:,4,] = v_l4

        x_patch[:,1] = x_patch[:,1] - sst_mean # convert to anomalies...
        
        x_patch = x_patch[np.newaxis,]
        x_coarse = x_coarse[np.newaxis,]
    
        mask = mask[np.newaxis,].astype('bool')
    
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']
    
        std = 0.1
        y = x_patch * mask    
        std = 0.1 * np.ones(y.shape) * mask
    
        x_star = torch.from_numpy(x_patch).to(torch.float32)
        y = torch.from_numpy(y).to(torch.float32)
        std = torch.from_numpy(std).to(torch.float32)
        x_coarse = torch.from_numpy(x_coarse).to(torch.float32)
    
        y_coarse = temporal_mean_and_gaussian(x_coarse, n_t = 1, sigmas = [0.1 * sigma_ssh_px, 0.1 * sigma_sst_px, 0.1 * sigma_sss_px, sigma_uv_px, sigma_uv_px]).contiguous() 
        std_coarse = torch.ones_like(y_coarse) * 0.5

        doy = day_of_year(ds_patch['time'].isel(time=slice(0,T)).values)
        sod = second_of_day(ds_patch['time'].isel(time=slice(0,T)).values)
    
        B = 1
        doy = torch.from_numpy(doy).to(torch.float32).expand(B, -1)
        sod = torch.from_numpy(sod).to(torch.float32).expand(B, -1)
    
        lon = torch.from_numpy(ds_patch['XC'].values).to(torch.float32).expand(B, -1, -1)

        y[:,:,0] = y[:,:,0] / normalisations['Eta_subinertial']['std']
        y_coarse[:,:,0] = y_coarse[:,:,0] / normalisations['Eta_subinertial']['std']
        y[:,:,1] = y[:,:,1] / normalisations['Theta']['std']
        y_coarse[:,:,1] = y_coarse[:,:,1] / normalisations['Theta']['std']
        y[:,:,2] = y[:,:,2] / normalisations['Salt']['std']
        y_coarse[:,:,2] = y_coarse[:,:,2] / normalisations['Salt']['std']
        y_coarse[:,:,3] = y_coarse[:,:,3] / normalisations['U_subinertial']['std']
        y_coarse[:,:,4] = y_coarse[:,:,4] / normalisations['V_subinertial']['std']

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
    
            
            x_output = x.copy()
            x_output[:,:,0] = x_output[:,:,0] * normalisations['Eta_subinertial']['std']
            x_output[:,:,1] = x_output[:,:,1] * normalisations['Theta']['std'] + sst_mean
            x_output[:,:,2] = x_output[:,:,2] * normalisations['Salt']['std'] + sss_mean
            x_output[:,:,3] = x_output[:,:,3] * normalisations['U_subinertial']['std']
            x_output[:,:,4] = x_output[:,:,4] * normalisations['V_subinertial']['std']
    
            y_output = y.cpu().numpy()
            y_output[y_output == 0] = np.nan
            y_output = y_output # + x_background.cpu().numpy() # add back in background fields
            y_output[:,:,0] = y_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_output[:,:,1] = y_output[:,:,1] * normalisations['Theta']['std'] + sst_mean
            y_output[:,:,2] = y_output[:,:,2] * normalisations['Salt']['std'] + sss_mean
            y_output[:,:,3] = y_output[:,:,3] * normalisations['U_subinertial']['std']
            y_output[:,:,4] = y_output[:,:,4] * normalisations['V_subinertial']['std']
    
            y_coarse_output = y_coarse.cpu().numpy()
            y_coarse_output[y_coarse_output == 0] = np.nan
            y_coarse_output = y_coarse_output 
            y_coarse_output[:,:,0] = y_coarse_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_coarse_output[:,:,1] = y_coarse_output[:,:,1] * normalisations['Theta']['std'] + sst_mean
            y_coarse_output[:,:,2] = y_coarse_output[:,:,2] * normalisations['Salt']['std'] + sss_mean
            y_coarse_output[:,:,3] = y_coarse_output[:,:,3] * normalisations['U_subinertial']['std']
            y_coarse_output[:,:,4] = y_coarse_output[:,:,4] * normalisations['V_subinertial']['std']
    
            ds_output = xr.Dataset(coords=ds_patch.coords)
            ds_output['Pred_Eta_subinertial'] = (('time', 'j', 'i'), x_output[0,:,0,])
            ds_output['Pred_Theta'] = (('time', 'j', 'i'), x_output[0,:,1,])
            ds_output['Pred_Salt'] = (('time', 'j', 'i'), x_output[0,:,2,])
            ds_output['Pred_U_subinertial'] = (('time', 'j', 'i'), x_output[0,:,3,])
            ds_output['Pred_V_subinertial'] = (('time', 'j', 'i'), x_output[0,:,4,])
    
            ds_output['ObsL3_Eta_subinertial'] = (('time', 'j', 'i'), y_output[0,:,0,])
            ds_output['ObsL3_Theta'] = (('time', 'j', 'i'), y_output[0,:,1,])
            ds_output['ObsL3_Salt'] = (('time', 'j', 'i'), y_output[0,:,2,])
            ds_output['ObsL3_U_subinertial'] = (('time', 'j', 'i'), y_output[0,:,3,])
            ds_output['ObsL3_V_subinertial'] = (('time', 'j', 'i'), y_output[0,:,4,])

            ds_output['TotalObsL3_Eta_subinertial'] = (('time', 'j', 'i'), l3_obs_no_withheld[:,0,])
            ds_output['TotalObsL3_Theta'] = (('time', 'j', 'i'), l3_obs_no_withheld[:,1,])
    
            ds_output['SourceObsL4_Eta_subinertial'] = (('time', 'j', 'i'), x_coarse[0,:,0,])
            ds_output['SourceObsL4_Theta'] = (('time', 'j', 'i'), x_coarse[0,:,1,] + sst_mean)
            ds_output['SourceObsL4_Salt'] = (('time', 'j', 'i'), x_coarse[0,:,2,] + sss_mean)
            ds_output['SourceObsL4_U_subinertial'] = (('time', 'j', 'i'), x_coarse[0,:,3,])
            ds_output['SourceObsL4_V_subinertial'] = (('time', 'j', 'i'), x_coarse[0,:,4,])
            path = os.path.join(save_dir, f"ose_pred_ens{m:03d}.nc")

            try: 
                os.remove(path)
            except FileNotFoundError: 
                pass
            ds_output.to_netcdf(path, mode = 'w')
        
if __name__ == "__main__":
    main()
