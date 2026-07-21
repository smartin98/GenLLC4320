import xarray as xr
import dask
from multiprocessing.pool import ThreadPool
from xmitgcm import llcreader
import numpy as np

# THIS WAS RUN ON NASA AMES, see https://www.poseidon-ocean.net/products/datasets/llc4320-dataset for instructions for alternative access to LLC4320.

model = llcreader.PleiadesLLC4320Model()

i_min, i_max = 2000, 3800
j_min, j_max = 4490, 5980

ds = model.get_dataset(varnames=['Theta', 'Salt', 'oceTAUX','oceTAUY','Eta'], k_levels=[0],)
ds = llcreader.faces_dataset_to_latlon(ds)

ds = ds[['Theta', 
         'Salt', 
         'oceTAUX',
         'oceTAUY', 
         'Eta',
         'XC', 
         'YC']].isel(i=slice(i_min,i_max),
                     i_g=slice(i_min,i_max),
                     j=slice(j_min,j_max),
                     j_g=slice(j_min,j_max),
                    )

ds = ds.chunk({'time':24,'k':1,'i':250,'i_g':250,'j':250,'j_g':250})
# there seem to be missing data files at end of data set on Pleiades??
n_t = ds['time'].shape[0] - 17
ds = ds.isel(time = slice(0,n_t))

zarr_path = '/nobackup/samart18/GenLLC4320/input_data/agulhas_llc_ssh_sst_sss_taux_tauy.zarr'

ds.to_zarr(zarr_path, mode = 'w', consolidated = True)

ds = model.get_dataset(varnames=['U','V'], k_levels=[8],)
ds = llcreader.faces_dataset_to_latlon(ds)

ds = ds[['U', 
         'V', 
         'XC', 
         'YC']].isel(i=slice(i_min,i_max),
                     i_g=slice(i_min,i_max),
                     j=slice(j_min,j_max),
                     j_g=slice(j_min,j_max),
                    )

ds = ds.chunk({'time':24,'k':1,'i':250,'i_g':250,'j':250,'j_g':250})
# there seem to be missing data files at end of data set on Pleiades??
n_t = ds['time'].shape[0] - 17
ds = ds.isel(time = slice(0,n_t))

zarr_path = '/nobackup/samart18/GenLLC4320/input_data/agulhas_llc_uv15m.zarr'

ds.to_zarr(zarr_path, mode = 'w', consolidated = True)

ds = model.get_dataset(varnames=['oceFWflx', 'oceQnet', 'oceQsw','oceSflux'], k_levels=[0],)
ds = llcreader.faces_dataset_to_latlon(ds)

ds = ds[['oceFWflx', 
         'oceQnet', 
         'oceQsw',
         'oceSflux',
         'XC', 
         'YC']].isel(i=slice(i_min,i_max),
                     j=slice(j_min,j_max),
                    )

ds = ds.chunk({'time':24,'i':250,'j':250})
# there seem to be missing data files at end of data set on Pleiades??
n_t = ds['time'].shape[0] - 17
ds = ds.isel(time = slice(0,n_t))

zarr_path = '/nobackup/samart18/GenLLC4320/input_data/agulhas_llc_fluxes.zarr'

ds.to_zarr(zarr_path, mode = 'w', consolidated = True)


ds = model.get_dataset(varnames=['SIarea'], k_levels=[0],)
ds = llcreader.faces_dataset_to_latlon(ds)

ds = ds[['SIarea',
         'XC', 
         'YC']].isel(i=slice(i_min,i_max),
                     j=slice(j_min,j_max),
                    )

ds = ds.chunk({'time':24,'i':250,'j':250})
# there seem to be missing data files at end of data set on Pleiades??
n_t = ds['time'].shape[0] - 17
ds = ds.isel(time = slice(0,n_t))

zarr_path = '/nobackup/samart18/GenLLC4320/input_data/agulhas_llc_SIarea.zarr'

ds.to_zarr(zarr_path, mode = 'w', consolidated = True)
