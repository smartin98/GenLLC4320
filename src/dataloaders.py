import xarray as xr
import dask
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
import os

class LLC_Diffusion(Dataset):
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

        output = np.zeros((self.t_size, len(self.channels), self.size, self.size), dtype=np.float32)

        for t in range(self.t_size):
            for c, channel in enumerate(self.channels):
                if channel == 'Eta_superinertial': #calculate superinertial SSH
                    output[t,c] = data['Eta'].isel(time = t).values - data['Eta_subinertial'].isel(time = t).values
                elif (channel == 'Theta') or (channel == 'Salt'): # remove domain large-scale background T/S
                    mean = float(data[channel].coarsen({'i':48, 'j':48},boundary='trim').mean().mean()) #calculate domain mean
                    output[t,c] = data[channel].isel(time = t).values - mean
                else:
                    output[t,c] = data[channel].isel(time = t).values

        for c, channel in enumerate(self.channels):
            output[:,c] = (output[:,c] - self.normalisations[channel]['mean'])/self.normalisations[channel]['std']

        return torch.nan_to_num(torch.from_numpy(output), nan=0.0).view(-1, self.size, self.size) # flatten time steps as channels
