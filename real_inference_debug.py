#######
# CAUTION: I ZEROED OUT CONDITIONING FLUXES FOR NOW....

#####
import numpy as np
import xarray as xr
import zarr
import os

from src.dataloaders import *
from src.models import *
from src.embedding import *
from src.distributed_sda import *
from src.preprocess import *
from src.obs import * #fetch_l3_obs, fetch_l4_obs, downsample_btchw, smooth_background, temporal_mean_and_gaussian
from src.multidiffusion import *

from physicsnemo import Module
import torch
import math
import torch.nn as nn
# from typing import *
from torch import Size, Tensor
from tqdm import tqdm

import json

import sys
sys.path.insert(0, "/nobackup/samart18/SwotDB")  # repo root, shouldn't be necessary after pip install but something goes weird with jupyter kernel...
from SwotDB import SWOTSpatialIndex, query_swot_data

def vorticity(u,v):
    return np.gradient(v)[1] - np.gradient(u)[0]

from physicsnemo.distributed import DistributedManager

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

def setup_patch_coords(start_date,i,j,ds_surf, H = 256, W = 256, T = 20, t_window = 12):

    times = np.array([start_date + np.timedelta64(t_window * t, 'h') for t in range(T)])
    
    ds_plot = ds_surf.isel(k=0,
                           i=slice(i,i+H),
                           j=slice(j,j+W),
                           i_g=slice(i,i+H),
                           j_g=slice(j,j+W),
                           time=0
                          ).load()

    ds_output = xr.Dataset(coords=ds_plot.coords).assign_coords(time=("time", times))

    ds_output['Theta'] = (('time', 'j', 'i'), np.ones((times.shape[0], W, H)))

    return ds_output


def main() -> None:
    # Initialize distributed environment for training
    N_ENSEMBLE = 1
    BASE_SEED = 123457
    
    DistributedManager.initialize()
    dist = DistributedManager()
    device = dist.device

    if dist.rank == 0:
        seed = torch.seed() % (2**63 - 1)
    else:
        seed = 0
    
    seed = torch.tensor(seed, device=device)
    torch.distributed.broadcast(seed, src=0)
    
    seed = int(seed.item())
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    start_date = np.datetime64('2024-10-04T06:00:00.000000000')

    # Define inference domain
    # i0, j0, t0 = 300, 550, 500  # Starting indices
    i0, j0, t0 = 0, 550 + 836//4 + 50, 500 # Starting indices

    # save_dir = f'osse_preds_i0{i0}_j0{j0}_t0{t0}'
    # os.makedirs(save_dir, exist_ok = True)
    
    t = 5
    h = 256
    w = 256
    s_t = 1
    s_h = 192#96 #192
    s_w = 192#96 #192

    # L4 obs operator coarse-graining scales...
    sigma_ssh = 30e3
    sigma_sst = 15e3
    sigma_sss = 30e3
    sigma_uv = 100e3
    dx = 1.6e3
    sigma_ssh_px = sigma_ssh / dx
    sigma_sst_px = sigma_sst / dx
    sigma_sss_px = sigma_sss / dx
    sigma_uv_px = sigma_uv / dx
    
    # B, C, T, H, W = 1, 5, 10, 836, 836
    B, C, T, H, W = 1, 5, 10, 1800, 3 * 836//4
    
    
    # Temporal coarsening window used in preprocessing
    t_mean_window = 12  # 12-hourly averaging

    coarse_trim = 1

    if dist.rank == 0:
    
        # Load normalisations
        with open('agulhas_normalisations_updated.json', 'r') as file:
            normalisations = json.load(file)
        
        # Define channels
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']
        condition_channels = ['oceTAUX', 'oceTAUY', 'oceQsw']
        
        # Load datasets
        train = False
        if train:
            time_sel = dict(time=slice('2011-11-14', None))
        else:
            time_sel = dict(time=slice(None, '2011-11-14'))
        
        ds_surf = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr').sel(**time_sel)
        ds_uv = xr.open_zarr('input_data/agulhas_llc_uv15m.zarr').sel(**time_sel)
        ds_fluxes = xr.open_zarr('input_data/agulhas_llc_fluxes.zarr').sel(**time_sel)
        ds_SI = xr.open_zarr('input_data/agulhas_llc_SIarea.zarr').sel(**time_sel)
        
        # Extract conditionings
        conditionings, theta_means, salt_means, doy, sod = extract_conditionings(
            ds_surf=ds_surf,
            ds_fluxes=ds_fluxes,
            normalisations=normalisations,
            channels=channels,
            condition_channels=condition_channels,
            i0=i0,
            j0=j0,
            t0=t0,
            T=T,
            H=H,
            W=W,
            t=t,
            h=h,
            w=w,
            s_t=s_t,
            s_h=s_h,
            s_w=s_w,
            t_mean_window=t_mean_window,
        )
        
        print(f"Conditionings shape: {conditionings.shape}")  # (n_patches, t, n_condition_channels)
        
        n_patches = theta_means.shape[0]
        
        # Initialize with dataset mean/std, then update to patch/time varying values for T/S to get back from anomaly space...
        patch_stds = torch.ones(n_patches, t, C)  # Initialize with ones (no scaling by default)
        patch_means = torch.zeros(n_patches, t, C)
        
        for c, channel in enumerate(channels):
            patch_means[:,:,c] = normalisations[channel]['mean']
            patch_stds[:,:,c] = normalisations[channel]['std']
        
        theta_channel_idx = channels.index('Theta') if 'Theta' in channels else None
        salt_channel_idx = channels.index('Salt') if 'Salt' in channels else None
        
        if theta_channel_idx is not None:
            patch_means[:, :, theta_channel_idx] = theta_means
        
        if salt_channel_idx is not None:
            patch_means[:, :, salt_channel_idx] = salt_means
    
        size   = H
        t_size = (T+1)//2 * 24  # timesteps per patch
        
        dt     = (ds_surf['Eta'].time[1] - ds_surf['Eta'].time[0]).dt.total_seconds().item()
        om     = 2 * np.pi / 86461
        f      = float(2 * om * np.sin(np.deg2rad(ds_surf['YC'].mean())))
        f_cutoff = np.abs(f) / (1.1 * 2 * np.pi)
    
        threads = max(1, os.cpu_count() // dist.world_size)
        
        fftw_filter = FFTWLowpassFilter(
            shape=(3 * t_size, size, size),
            dt=dt, f_cutoff=f_cutoff, threads=threads
        )
        ds_patch = setup_patch_coords(start_date,i0,j0,ds_surf, H = H, W = W, T = T)
    
        index = SWOTSpatialIndex.load('/nobackup/samart18/SwotDB/swot_index_L3_LR_SSH_EXPERT_2.0')

        print('fetching L3 obs')
        
        mask, l3_obs = fetch_l3_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, swot_idx=index, return_obs = True, obs_year = 2024)

        print('fetching L4 obs')
        
        ssh_l4, sst_l4, sss_l4, u_l4, v_l4 = fetch_l4_obs(ds_patch['time'].values, ds_patch['XC'].values, ds_patch['YC'].values, device = device, obs_year = 2024)

        print('finished fetching obs')
        
        x_patch = l3_obs.copy()
        x_coarse = np.zeros(l3_obs.shape)
        x_coarse[:,0,] = ssh_l4
        x_coarse[:,1,] = sst_l4 #- 273.15 # convert to C if using REMSS product...
        x_coarse[:,2,] = sss_l4
        x_coarse[:,3,] = u_l4
        x_coarse[:,4,] = v_l4
        
        
        
        x_patch = x_patch[np.newaxis,]
        x_coarse = x_coarse[np.newaxis,]
    
        mask = mask[np.newaxis,].astype('bool')
    
        channels = ['Eta_subinertial', 'Theta', 'Salt', 'U_subinertial', 'V_subinertial']

        sigma_background = 0.5 * 256 # remove large scale background from SST, SSS, and SSH to better match training objective (add it back later)
    
        x_background = smooth_background(torch.from_numpy(x_coarse).to(torch.float32)[0,], sigma = sigma_background, mode = 'reflect').expand(B,-1,-1,-1,-1)
        x_background[:,:,3:] = 0 # don't remove any background for u/v
    
        y = x_patch * mask    
        std = 0.1 * np.ones(y.shape) * mask
    
        y = torch.from_numpy(y).to(torch.float32)
        std = torch.from_numpy(std).to(torch.float32)
        x_coarse = torch.from_numpy(x_coarse).to(torch.float32)
        
        y = (y - x_background) * (torch.from_numpy(mask))

        # further smooth to remove weird small scale OI artifacts...
        y_coarse = temporal_mean_and_gaussian(x_coarse, n_t = 1, sigmas = [sigma_ssh_px, None, sigma_sss_px, sigma_uv_px, sigma_uv_px]).contiguous() 
        std_coarse = torch.ones_like(y_coarse) * 0.5
        y_coarse = y_coarse - x_background
        # provide only coarse SST and SSS...
        # y_coarse[:,:,3] = 0 # U
        # y_coarse[:,:,4] = 0 # V

        y_coarse = torch.nan_to_num(y_coarse, nan=0.0)
        y = torch.nan_to_num(y, nan=0.0)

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
        conditionings = (conditionings * 0).to(device)
        

    else:
        # placeholders (must exist on all ranks)
        y = torch.empty((1, T, 5, H, W), dtype=torch.float32).to(device)
        std = torch.empty_like(y).to(device)
        y_coarse = torch.empty_like(y).to(device)
        std_coarse = torch.empty_like(y).to(device)
        doy = torch.empty((1,T,), dtype=torch.float32).to(device)
        sod = torch.empty((1,T,), dtype=torch.float32).to(device)
        lon = torch.empty((1,H, W), dtype=torch.float32).to(device)
        out_T, out_H, out_W = get_patch_dims(T, H, W, t, h, w, s_t, s_h, s_w)
        conditionings = torch.empty((out_T * out_H * out_W,t,3), dtype=torch.float32).to(device)

    torch.distributed.barrier()

    for tensor in [y, std, y_coarse, std_coarse]:
        torch.distributed.broadcast(tensor, src=0)
    
    torch.distributed.broadcast(doy, src=0)
    torch.distributed.broadcast(sod, src=0)
    torch.distributed.broadcast(lon, src=0)
    torch.distributed.broadcast(conditionings, src=0)

    eta = 1e-4 #1e-3
    gamma = 1e-1 #5e-2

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
    
    posterior_score = DistPatchedGaussianScore(
            y = y.to(device),
            std = std.to(device),
            score_net = score_net,
            gamma = gamma,
            alpha = "cos",
            eta = eta,
            world_size = dist.world_size,
            rank = dist.rank,
            t = 5,
            h = 256,
            w = 256,
            s_t = s_t,
            s_h = s_h,
            s_w = s_w,
            batch_per_gpu = 1,
            coarse_sigmas = [sigma_ssh_px, sigma_sst_px, sigma_sss_px, sigma_uv_px, sigma_uv_px],
            y_coarse = y_coarse.to(device),
            std_coarse = std_coarse.to(device),
            coarse_trim = coarse_trim,
        )
    
    
    sde = VPSDE(
        posterior_score,
        shape= y.shape,#[1:],
        eta = eta,
        alpha = 'cos'
    ).to(device)

    for m in range(N_ENSEMBLE):

        seed = set_ensemble_seed(BASE_SEED, m, device)
    
        if dist.rank == 0:
            print(f"Running ensemble member {m} (seed={seed})")
    
        torch.distributed.barrier()
    
        x = sde.sample(
            (),
            steps=96,
            corrections=3,
            tau=0.1,
            day_of_year=doy.to(device),
            second_of_day=sod.to(device),
            lon=lon.to(device),
            condition=None,
            class_labels=conditionings.to(device),
            force_fp32=False,
            world_size=dist.world_size,
            rank=dist.rank,
        ).cpu().numpy()
    
        torch.distributed.barrier()
    
        if dist.rank == 0:

            x_output = x.copy() #x + x_background.cpu().numpy() # add back in background fields
            x_output[:,:,0] = x_output[:,:,0] * normalisations['Eta_subinertial']['std']
            x_output[:,:,1] = x_output[:,:,1] * normalisations['Theta']['std']
            x_output[:,:,2] = x_output[:,:,2] * normalisations['Salt']['std']
            x_output[:,:,3] = x_output[:,:,3] * normalisations['U_subinertial']['std']
            x_output[:,:,4] = x_output[:,:,4] * normalisations['V_subinertial']['std']

            x_output = x_output + x_background.cpu().numpy()
    
            y_output = y.cpu().numpy()
            y_output[y_output == 0] = np.nan
            y_output[:,:,0] = y_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_output[:,:,1] = y_output[:,:,1] * normalisations['Theta']['std']
            y_output[:,:,2] = y_output[:,:,2] * normalisations['Salt']['std']
            y_output[:,:,3] = y_output[:,:,3] * normalisations['U_subinertial']['std']
            y_output[:,:,4] = y_output[:,:,4] * normalisations['V_subinertial']['std']
            y_output = y_output + x_background.cpu().numpy() # add back in background fields

    
            y_coarse_output = y_coarse.cpu().numpy()
            y_coarse_output[y_coarse_output == 0] = np.nan
            y_coarse_output[:,:,0] = y_coarse_output[:,:,0] * normalisations['Eta_subinertial']['std']
            y_coarse_output[:,:,1] = y_coarse_output[:,:,1] * normalisations['Theta']['std']
            y_coarse_output[:,:,2] = y_coarse_output[:,:,2] * normalisations['Salt']['std']
            y_coarse_output[:,:,3] = y_coarse_output[:,:,3] * normalisations['U_subinertial']['std']
            y_coarse_output[:,:,4] = y_coarse_output[:,:,4] * normalisations['V_subinertial']['std']
            y_coarse_output = y_coarse_output + x_background.cpu().numpy() # add back in background fields
    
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
    
            ds_output['ObsL4_Eta_subinertial'] = (('time', 'XC', 'YC'), y_coarse_output[0,:,0,])
            ds_output['ObsL4_Theta'] = (('time', 'XC', 'YC'), y_coarse_output[0,:,1,])
            ds_output['ObsL4_Salt'] = (('time', 'XC', 'YC'), y_coarse_output[0,:,2,])
            ds_output['ObsL4_U_subinertial'] = (('time', 'XC', 'YC'), y_coarse_output[0,:,3,])
            ds_output['ObsL4_V_subinertial'] = (('time', 'XC', 'YC'), y_coarse_output[0,:,4,])
            # path = os.path.join(save_dir, f"real_pred_ens{m:03d}.nc")
            path = 'real_pred_hero_run.nc'

            try: 
                os.remove(path)
            except FileNotFoundError: 
                pass
            ds_output.to_netcdf(path, mode = 'w')
            
    
        torch.distributed.barrier()

if __name__ == "__main__":
    main()
