from glob import glob
import xarray as xr

def subset_vars(path):
    ds = xr.open_dataset(path)
    if 'OkuboWeiss' in ds.data_vars:
        ds = ds[['Pi','filtered_KE','fine_KE','div_Jtransport','Z']]
        ds.load()
        ds.close()
        ds.to_netcdf(path, mode = 'w')
    else:
        ds.close()


files = glob('/nobackup/samart18/GenLLC4320/real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch_no_high_res/*/cascade*/*km.nc')

for i, f in enumerate(files):
    if i % 100 == 0:
        print(f'{i} / {len(files)}')
    subset_vars(f)

files = glob('/nobackup/samart18/GenLLC4320/real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch_only_sst/*/cascade*/*km.nc')

for i, f in enumerate(files):
    if i % 100 == 0:
        print(f'{i} / {len(files)}')
    subset_vars(f)
