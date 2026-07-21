from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from pyproj import Proj
import numpy as np
import xarray as xr
from glob import glob
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="flow sieve prep options")
    parser.add_argument('--pred_dir', required=True, type=str, help='specify directory to prep for flowsieve')
    parser.add_argument('--osse', action='store_true', default=False)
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

args = parse_args()

if args.osse:
    files = glob(args.pred_dir +'/*/osse_pred*.nc')
    variables = ['Pred_U_subinertial', 'Pred_V_subinertial', 'True_U_subinertial', 'True_V_subinertial', 'ObsL4_Eta_subinertial', 'Pred_Eta_subinertial', 'True_Eta_subinertial']
else:
    files = glob(args.pred_dir +'/*/ose_pred*.nc')
    variables = ['Pred_U_subinertial', 'Pred_V_subinertial', 'SourceObsL4_Eta_subinertial', 'Pred_Eta_subinertial']

files = [f for f in files if 'flowsieve_format' not in f]

for f in files:
    print('formatting file ' + f)
    ds = xr.open_dataset(f)
    ds_out = prep_for_flowsieve(ds, variables = variables, L = 400e3, dx = 1e3)
    ds_out.to_netcdf(f[:-3]+'_flowsieve_format.nc', mode = 'w')
    

