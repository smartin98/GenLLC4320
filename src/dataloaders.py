import xarray as xr
import dask
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import os

def second_of_day(dt_array: np.ndarray) -> np.ndarray:
    """Return fractional seconds since midnight for each datetime64[ns]."""
    dt = dt_array.astype('datetime64[s]')
    midnight = dt_array.astype('datetime64[D]')
    return (dt - midnight).astype(float)

def day_of_year(dt_array: np.ndarray) -> np.ndarray:
    """Return day of year (1–366) for each datetime64[ns]."""
    year_start = dt_array.astype('datetime64[Y]')
    return (dt_array.astype('datetime64[D]') - year_start).astype(int) + 1

def daily_average(x):
    N = x.shape[0]
    # Make sure N is even
    if N % 2 != 0:
        x = x[:-1]  # drop last element if N is odd
    return x.reshape(-1, 2, *x.shape[1:]).mean(axis=1)
#    return x.view(-1, 2, *x.shape[1:]).mean(dim=1)
#    new_shape = (x.shape[0] // 2, 2) + x.shape[1:]
#    return x.view(new_shape).mean(dim=1)

class LLC_Diffusion(Dataset):
    def __init__(self, 
                 zarr_path,  
                 channels,
                 normalisations,
                 max_n_examples = None,
                 size = 256, 
                 t_size = 9,
                 video_diffusion = False,
                 daily = False,
                ):
        self.zarr_path = zarr_path
        self.channels = channels
        self.normalisations = normalisations
        self.max_n_examples = max_n_examples
        self.size = size
        self.t_size = t_size
        self.video_diffusion = video_diffusion
        self.daily = daily

        self.ds = xr.open_zarr(self.zarr_path, consolidated=False)        

        self.n_patches = self.ds.sizes['patch']
        if self.max_n_examples is not None:
            self.trim_patches = True
            self.n_patches = self.max_n_examples
        else:
            self.trim_patches = False

        self.ds = None # set ds to None, re-initialize first time in getitem to ensure each worker is working on local copy.    
        
    def __len__(self):
        return self.n_patches
      
    def __getitem__(self, idx):
        # load zarr file first time called:
        if self.ds is None:
            self.ds = xr.open_zarr(self.zarr_path, consolidated=False)
            if self.trim_patches:
                self.ds = self.ds.isel(patches = slice(0, self.n_patches))

        if self.t_size < self.ds.sizes['time']:
            t_start = np.random.randint(0, self.ds.sizes['time'] - self.t_size + 1) #randomize start of time series 
        else:
            t_start = 0

        with dask.config.set(scheduler='single-threaded'):
            data = self.ds.isel(patch = idx, time = slice(t_start, t_start + self.t_size)).load()

        output = np.zeros((self.t_size, len(self.channels), self.size, self.size), dtype=np.float32)

        for t in range(self.t_size):
            for c, channel in enumerate(self.channels):
                if channel == 'Eta_superinertial': #calculate superinertial SSH
                    output[t,c] = data['Eta'].isel(time = t).values - data['Eta_subinertial'].isel(time = t).values
                elif (channel == 'Theta') or (channel == 'Salt'): # remove domain large-scale background T/S
                    mean = float(data[channel].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
                    output[t,c] = data[channel].isel(time = t).values - mean
                elif channel == 'oceQsw': #log transform Qsw before z score normalization
                    output[t,c] = np.log(1 - data[channel].isel(time = t).values)
                else:
                    output[t,c] = data[channel].isel(time = t).values

        for c, channel in enumerate(self.channels):
            if (channel == 'Theta') or (channel == 'Salt'):
                output[:,c] = output[:,c]/self.normalisations[channel]['std']
            else:
                output[:,c] = (output[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']

        if self.daily:
            output = daily_average(output)

        if not self.video_diffusion:
            #if not self.daily:
            return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0).view(-1, self.size, self.size) # flatten time steps as channels
           # else:
             #   return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0).view(-1, self.size, self.size)
        else:
            return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0)


class LLC_Diffusion_Conditioning(Dataset):
    def __init__(self, 
                 zarr_path,  
                 channels,
                 condition_channels,
                 normalisations,
                 max_n_examples = None,
                 size = 256, 
                 t_size = 9,
                 video_diffusion = False,
                 daily = False,
                 uv_anomaly = False,
                ):
        self.zarr_path = zarr_path
        self.channels = channels
        self.condition_channels = condition_channels
        self.normalisations = normalisations
        self.max_n_examples = max_n_examples
        self.size = size
        self.t_size = t_size
        self.video_diffusion = video_diffusion
        self.daily = daily
        self.uv_anomaly = uv_anomaly

        self.ds = xr.open_zarr(self.zarr_path, consolidated=False)     

        ds_coords = xr.open_zarr('input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr')
        self.lon_total = ds_coords['XC'].load()
        self.ds_uv_means = xr.open_dataset('input_data/llc4320_uv_time_means.nc')

        self.n_patches = self.ds.sizes['patch']
        if self.max_n_examples is not None:
            self.trim_patches = True
            self.n_patches = self.max_n_examples
        else:
            self.trim_patches = False

        self.ds = None # set ds to None, re-initialize first time in getitem to ensure each worker is working on local copy.    
        
    def __len__(self):
        return self.n_patches
      
    def __getitem__(self, idx):
        # load zarr file first time called:
        if self.ds is None:
            self.ds = xr.open_zarr(self.zarr_path, consolidated=False)
            if self.trim_patches:
                self.ds = self.ds.isel(patches = slice(0, self.n_patches))

        if self.t_size < self.ds.sizes['time']:
            t_start = np.random.randint(0, self.ds.sizes['time'] - self.t_size + 1) #randomize start of time series 
        else:
            t_start = 0

        with dask.config.set(scheduler='single-threaded'):
            data = self.ds.isel(patch = idx, time = slice(t_start, t_start + self.t_size)).load()

        output = np.zeros((self.t_size, len(self.channels), 256, 256), dtype=np.float32)
        patch_datetimes = data['patch_time'].values
        doy = torch.from_numpy(day_of_year(patch_datetimes)).to(torch.float32)
        sod = torch.from_numpy(second_of_day(patch_datetimes)).to(torch.float32)
        lon = torch.from_numpy(self.lon_total.sel(
                        i = slice(data['patch_i'].values[0],
                                data['patch_i'].values[-1]),
                        j = slice(data['patch_j'].values[0],
                                data['patch_j'].values[-1]),
                    ).values).to(torch.float32)

        if self.uv_anomaly:
            mean_u = self.ds_uv_means['U_mean'].isel(
                j = slice(data['patch_j'].values[0],data['patch_j'].values[-1]),
                i_g = slice(data['patch_i'].values[0],data['patch_i'].values[-1])
            ).values
            mean_v = self.ds_uv_means['V_mean'].isel(
                j_g = slice(data['patch_j'].values[0],data['patch_j'].values[-1]),
                i = slice(data['patch_i'].values[0],data['patch_i'].values[-1])
            ).values
        

        for t in range(self.t_size):
            for c, channel in enumerate(self.channels):
                if channel == 'Eta_superinertial': #calculate superinertial SSH
                    output[t,c] = data['Eta'].isel(time = t).values - data['Eta_subinertial'].isel(time = t).values
                elif (channel == 'Theta') or (channel == 'Salt'): # remove domain large-scale background T/S
                    mean = float(data[channel].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
                    output[t,c] = data[channel].isel(time = t).values - mean
                elif channel == 'oceQsw': #log transform Qsw before z score normalization
                    output[t,c] = np.log(1 - data[channel].isel(time = t).values)
                else:
                    output[t,c] = data[channel].isel(time = t).values

        for c, channel in enumerate(self.channels):
            if (channel == 'Theta') or (channel == 'Salt'):
                output[:,c] = output[:,c]/self.normalisations[channel]['std']
            elif channel == 'U_subinertial':
                if self.uv_anomaly:
                    output[:,c] = (output[:,c] - mean_u)/self.normalisations[channel]['std']
                else:
                    output[:,c] = (output[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']
            elif channel == 'V_subinertial':
                if self.uv_anomaly:
                    output[:,c] = (output[:,c] - mean_v)/self.normalisations[channel]['std']
                else:
                    output[:,c] = (output[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']
            else:
                output[:,c] = (output[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']


        if len(self.condition_channels) > 0:
            output_conditioning = np.zeros((self.t_size, len(self.condition_channels)), dtype=np.float32)

            for t in range(self.t_size):
                for c, channel in enumerate(self.condition_channels):
                    if channel == 'Eta_superinertial': #calculate superinertial SSH
                        output_conditioning[t,c] = np.nanmean(data['Eta'].isel(time = t).values - data['Eta_subinertial'].isel(time = t).values, axis = (-1,-2))
                    elif (channel == 'Theta') or (channel == 'Salt'): # remove domain large-scale background T/S
                        mean = float(data[channel].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
                        output_conditioning[t,c] = np.nanmean(data[channel].isel(time = t).values - mean, axis = (-1,-2))
                    elif channel == 'oceQsw': #log transform Qsw before z score normalization
                        output_conditioning[t,c] = np.nanmean(np.log(1 - data[channel].isel(time = t).values), axis = (-1,-2))
                    else:
                        output_conditioning[t,c] = np.nanmean(data[channel].isel(time = t).values, axis = (-1,-2))

            for c, channel in enumerate(self.condition_channels):
                if (channel == 'Theta') or (channel == 'Salt'):
                    output_conditioning[:,c] = output_conditioning[:,c]/self.normalisations[channel]['std']
                else:
                    output_conditioning[:,c] = (output_conditioning[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']

        else:
            output_conditioning = np.zeros((self.t_size, 1), dtype=np.float32)

        if self.size < 256:
            i_start = np.random.randint(0, 256 - self.size + 1)
            j_start = np.random.randint(0, 256 - self.size + 1)
            output = output[:, :, i_start:i_start + self.size, j_start:j_start + self.size]
            lon = lon[i_start:i_start + self.size, j_start:j_start + self.size]

        if self.daily:
            output = daily_average(output)
            output_conditioning = daily_average(output_conditioning)

        if not self.video_diffusion:
            return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0).view(-1, self.size, self.size), torch.nan_to_num(torch.from_numpy(output_conditioning), nan=0.0, posinf=0.0, neginf=0.0).view(-1, self.t_size * len(self.condition_channels)) # flatten time steps as channels
        else:
            return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0), torch.nan_to_num(torch.from_numpy(output_conditioning), nan=0.0, posinf=0.0, neginf=0.0), doy, sod, lon


class LLC_Diffusion_adjacent_channels(Dataset):
    def __init__(self, 
                 zarr_path,  
                 channels,
                 normalisations,
                 max_n_examples = None,
                 size = 256, 
                 t_size = 9,
                ):
        self.zarr_path = zarr_path
        self.channels = channels
        self.normalisations = normalisations
        self.max_n_examples = max_n_examples
        self.size = size
        self.t_size = t_size
        
        self.ds = xr.open_zarr(self.zarr_path)        

        self.n_patches = self.ds.sizes['patch']
        if self.max_n_examples is not None:
            self.trim_patches = True
            self.n_patches = self.max_n_examples
        else:
            self.trim_patches = False

        self.ds = None # set ds to None, re-initialize first time in getitem to ensure each worker is working on local copy.    
        
    def __len__(self):
        return self.n_patches
      
    def __getitem__(self, idx):
        # load zarr file first time called:
        if self.ds is None:
            self.ds = xr.open_zarr(self.zarr_path)
            if self.trim_patches:
                self.ds = self.ds.isel(patches = slice(0, self.n_patches))

        if self.t_size < self.ds.sizes['time']:
            t_start = np.random.randint(0, self.ds.sizes['time'] - self.t_size + 1) #randomize start of time series 
        else:
            t_start = 0

        with dask.config.set(scheduler='single-threaded'):
            data = self.ds.isel(patch = idx, time = slice(t_start, t_start + self.t_size)).load()

        output = np.zeros((len(self.channels), self.t_size, self.size, self.size), dtype=np.float32)

        for t in range(self.t_size):
            for c, channel in enumerate(self.channels):
                if channel == 'Eta_superinertial': #calculate superinertial SSH
                    output[c,t] = data['Eta'].isel(time = t).values - data['Eta_subinertial'].isel(time = t).values
                elif (channel == 'Theta') or (channel == 'Salt'): # remove domain large-scale background T/S
                    mean = float(data[channel].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
                    output[c,t] = data[channel].isel(time = t).values - mean
                else:
                    output[c,t] = data[channel].isel(time = t).values

        for c, channel in enumerate(self.channels):
            if (channel == 'Theta') or (channel == 'Salt'):
                output[c,] = output[c,]/self.normalisations[channel]['std']
            else:
                output[c,] = (output[c,] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']

        return torch.nan_to_num(torch.from_numpy(output), nan=0.0, posinf=0.0, neginf=0.0).view(-1, self.size, self.size) # flatten time steps as channels
