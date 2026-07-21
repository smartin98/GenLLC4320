import numpy as np
import xarray as xr
from glob import glob
import os
import matplotlib.pyplot as plt
import cmocean
import pandas as pd

def load_scale_files(dir_root, scale, mode='true', osse=True, scale_max=None):
    files = glob(dir_root + '*/cascade_' + mode + f'/*{scale}km.nc')
    
    if scale_max is not None:
        files = [f for f in files 
                 if glob('/'.join(f.split('/')[:-2]) + f'/cascade_{mode}/*{scale_max}km.nc')]
    
    print(f'Found {len(files)} valid dirs with scale_max={scale_max}km')
    
    datasets = []
    times = []
    for i, f in enumerate(files):
        if i % 10 == 0:
            print(f'{i} / {len(files)}')
        parent = '/'.join(f.split('/')[:-2])
        if osse:
            time_ds = xr.open_dataset(os.path.join(parent, 'osse_pred_ens000.nc'))
        else:
            time_ds = xr.open_dataset(os.path.join(parent, 'ose_pred_ens000.nc'))
        times.append(time_ds['time'].values)
        time_ds.close()
        ds = xr.open_dataset(f)[['Pi']].load()
        ds = ds.drop_vars('time')
        ds.close()
        datasets.append(ds)
    
    # sort by first timestep of each patch
    sort_idx = sorted(range(len(times)), key=lambda i: times[i][0])
    datasets = [datasets[i] for i in sort_idx]
    times = [times[i] for i in sort_idx]
    
    combined = xr.concat(datasets, dim='patch_idx', join='override')
    combined.coords['time'] = xr.DataArray(times, dims=['patch_idx', 'time'])
    return combined

def subset_valid_region(ds, scale):
    return ds.sel(longitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3), latitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3),)
    


scales = np.array([3,5,10,20,30,40,50,60,70,80,90,100])

dir_root = 'osse_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/osse_preds_ring_path'
for s,scale in enumerate(scales):
    print(scale)
    mode = 'pred'
    ds = load_scale_files(dir_root, scale, mode='pred', osse = True,scale_max = 100)
    ds_pred = subset_valid_region(ds, scale)
    if s == 0:
        pi_pred = np.zeros((ds_pred['time'].values.shape[0], scales.shape[0]))
    pi_pred[:,s] = ds_pred['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values
    ds = load_scale_files(dir_root, scale, mode='true', osse = True,scale_max = 100)
    ds_true = subset_valid_region(ds, scale)
    if s == 0:
        pi_true = np.zeros((ds_true['time'].values.shape[0], scales.shape[0]))
    pi_true[:,s] = ds_true['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

#    ds = load_scale_files(dir_root, scale, mode='geo_obsl4', osse = True,scale_max = 100)
#    ds_obsl4 = subset_valid_region(ds, scale)
#    if s == 0:
#        pi_obsl4 = np.zeros((ds_obsl4['time'].values.shape[0], scales.shape[0]))
#    pi_obsl4[:,s] = ds_obsl4['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

ds_output_pred = xr.Dataset(coords={'time': ds_pred['time'].isel(time=2).values, 'scale':scales})
ds_output_true = xr.Dataset(coords={'time': ds_true['time'].isel(time=2).values, 'scale':scales})
#ds_output_obsl4 = xr.Dataset(coords={'time': ds_obsl4['time'].isel(time=2).values, 'scale':scales})

ds_output_pred['Pi'] = (('time', 'scale'), pi_pred)
ds_output_true['Pi'] = (('time', 'scale'), pi_true)
#ds_output_obsl4['Pi'] = (('time', 'scale'), pi_obsl4)

mask = ds_output_pred['Pi'].isnull().any(dim='scale')
ds_output_pred = ds_output_pred.isel(time=~mask)

mask = ds_output_true['Pi'].isnull().any(dim='scale')
ds_output_true = ds_output_true.isel(time=~mask)

#mask = ds_output_obsl4['Pi'].isnull().any(dim='scale')
#ds_output_obsl4 = ds_output_obsl4.isel(time=~mask)

ds_output_pred.to_netcdf('llc_cascade_ring_path_genllc4320_pred.nc')
ds_output_true.to_netcdf('llc_cascade_ring_path_llc4320_true.nc')
#ds_output_obsl4.to_netcdf('llc_cascade_ring_path_obsl4.nc')


dir_root = 'osse_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/osse_preds_arc'
for s,scale in enumerate(scales):
    print(scale)
    mode = 'pred'
    ds = load_scale_files(dir_root, scale, mode='pred', osse = True,scale_max = 100)
    ds_pred = subset_valid_region(ds, scale)
    if s == 0:
        pi_pred = np.zeros((ds_pred['time'].values.shape[0], scales.shape[0]))
    pi_pred[:,s] = ds_pred['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values
    ds = load_scale_files(dir_root, scale, mode='true', osse = True,scale_max = 100)
    ds_true = subset_valid_region(ds, scale)
    if s == 0:
        pi_true = np.zeros((ds_true['time'].values.shape[0], scales.shape[0]))
    pi_true[:,s] = ds_true['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

#    ds = load_scale_files(dir_root, scale, mode='geo_obsl4', osse = True,scale_max = 100)
#    ds_obsl4 = subset_valid_region(ds, scale)
#    if s == 0:
#        pi_obsl4 = np.zeros((ds_obsl4['time'].values.shape[0], scales.shape[0]))
#    pi_obsl4[:,s] = ds_obsl4['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

ds_output_pred = xr.Dataset(coords={'time': ds_pred['time'].isel(time=2).values, 'scale':scales})
ds_output_true = xr.Dataset(coords={'time': ds_true['time'].isel(time=2).values, 'scale':scales})
#ds_output_obsl4 = xr.Dataset(coords={'time': ds_obsl4['time'].isel(time=2).values, 'scale':scales})

ds_output_pred['Pi'] = (('time', 'scale'), pi_pred)
ds_output_true['Pi'] = (('time', 'scale'), pi_true)
#ds_output_obsl4['Pi'] = (('time', 'scale'), pi_obsl4)

mask = ds_output_pred['Pi'].isnull().any(dim='scale')
ds_output_pred = ds_output_pred.isel(time=~mask)

mask = ds_output_true['Pi'].isnull().any(dim='scale')
ds_output_true = ds_output_true.isel(time=~mask)

#mask = ds_output_obsl4['Pi'].isnull().any(dim='scale')
#ds_output_obsl4 = ds_output_obsl4.isel(time=~mask)

ds_output_pred.to_netcdf('llc_cascade_arc_genllc4320_pred.nc')
ds_output_true.to_netcdf('llc_cascade_arc_llc4320_true.nc')
#ds_output_obsl4.to_netcdf('llc_cascade_arc_obsl4.nc')
