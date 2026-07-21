import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 12,
})

from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from pyproj import Proj
import numpy as np
import xarray as xr
from glob import glob
import os
import matplotlib.pyplot as plt
import cmocean


def prep_for_flowsieve(ds, dx=1.5e3, L=1050e3, variables=['Pred_Theta', 'Pred_Salt', 'Pred_U_subinertial', 'Pred_V_subinertial', 'True_Theta', 'True_Salt', 'True_U_subinertial', 'True_V_subinertial']):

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
        # print(f"interpolating {var}...")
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
        ssh_smooth = gaussian_filter(ds_out['ObsL4_Eta_subinertial'].isel(depth=0).values, sigma=(0, 3, 3))
        ugeo_l4 = -(g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_l4 = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['ObsL4_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_l4[:, np.newaxis, :, :])
        ds_out['ObsL4_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_l4[:, np.newaxis, :, :])

    if 'SourceObsL4_Eta_subinertial' in variables:
        ssh_smooth = gaussian_filter(ds_out['SourceObsL4_Eta_subinertial'].isel(depth=0).values, sigma=(0, 3, 3))
        ugeo_l4 = -(g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_l4 = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['ObsL4_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_l4[:, np.newaxis, :, :])
        ds_out['ObsL4_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_l4[:, np.newaxis, :, :])

    if 'True_Eta_subinertial' in variables:
        ugeo_true = -(g/f) * np.gradient(ds_out['True_Eta_subinertial'].isel(depth=0).values)[1] / dx
        vgeo_true = (g/f) * np.gradient(ds_out['True_Eta_subinertial'].isel(depth=0).values)[2] / dx
        ds_out['True_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_true[:, np.newaxis, :, :])
        ds_out['True_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_true[:, np.newaxis, :, :])

    if 'Pred_Eta_subinertial' in variables:
        ssh_smooth = gaussian_filter(ds_out['Pred_Eta_subinertial'].isel(depth=0).values, sigma=(0, 3, 3))
        ugeo_pred = -(g/f) * np.gradient(ssh_smooth)[1] / dx
        vgeo_pred = (g/f) * np.gradient(ssh_smooth)[2] / dx
        ds_out['Pred_U_geo'] = (("time", "depth", "latitude", "longitude"), ugeo_pred[:, np.newaxis, :, :])
        ds_out['Pred_V_geo'] = (("time", "depth", "latitude", "longitude"), vgeo_pred[:, np.newaxis, :, :])

    ds_out.attrs['lat0_deg'] = lat0
    ds_out.attrs['f'] = f
    ds_out.attrs['f_units'] = 's-1'
    ds_out.attrs['dx_m'] = dx

    return ds_out


parent_dir = 'real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'

pairs = []
for subdir in sorted(glob(os.path.join(parent_dir, 'ose_preds_ring_path*'))):
    pred_path = os.path.join(subdir, 'ose_pred_ens000.nc')
    cascade_path = os.path.join(subdir, 'cascade_pred', 'filter_5km.nc')
    if os.path.exists(pred_path) and os.path.exists(cascade_path):
        pairs.append((pred_path, cascade_path))

print(f"Found {len(pairs)} pairs")

pi_5km = []
pi_20km = []
grad_b = []
div = []
alph = []

for p in range(len(pairs)):
    print(p)
    ds_all = xr.open_dataset(pairs[p][0])
    dx = float(ds_all['dxF'].mean().values)
    dy = float(ds_all['dyF'].mean().values)
    g = 9.81
    lat0 = float(ds_all['YC'].mean().values)
    om = 2 * np.pi / 86461
    f = 2 * om * np.sin(np.deg2rad(lat0))
    
    ds_interp = prep_for_flowsieve(ds_all, L=400e3, dx=1e3, variables=['Pred_Theta', 'Pred_Salt', 'Pred_U_subinertial', 'Pred_V_subinertial'])
    ds_cascade = xr.open_dataset(pairs[p][1])
    ds_cascade_upscale = xr.open_dataset(pairs[p][1][:-6]+'20km.nc')

    g     = 9.81
    alpha = 2e-4   # thermal expansion (K⁻¹), typical for ~20°C seawater
    beta  = 7.4e-4 # haline contraction (psu⁻¹)
    
    sst_anom = ds_interp['Pred_Theta'].isel(time=2, depth=0)
    sss_anom = ds_interp['Pred_Salt'].isel(time=2, depth=0)
    u = ds_interp['Pred_U_subinertial'].isel(time=2, depth=0)
    v = ds_interp['Pred_V_subinertial'].isel(time=2, depth=0)
    
    b = g * (alpha * sst_anom - beta * sss_anom)
    dx, dy = 1e3, 1e3
    
    # gradient
    db_dx, db_dy = np.gradient(b, dx, dy)
    grad_b_mag = np.sqrt(db_dx**2 + db_dy**2)
    
    dsst_dx, dsst_dy = np.gradient(sst_anom, dx, dy)
    grad_sst_mag = np.sqrt(dsst_dx**2 + dsst_dy**2)
    
    dsss_dx, dsss_dy = np.gradient(sss_anom, dx, dy)
    grad_sss_mag = np.sqrt(dsss_dx**2 + dsss_dy**2)
    
    du_dy, du_dx = np.gradient(u, dx, dy)
    dv_dy, dv_dx = np.gradient(v, dx, dy)
    
    delta = du_dx + dv_dy
    strain = np.sqrt((du_dx - dv_dy) ** 2 + (dv_dx + du_dy) ** 2)

    pi_5km.append(ds_cascade['Pi'].isel(time=2,depth=0).values[10:-10,10:-10].ravel())
    pi_20km.append(ds_cascade_upscale['Pi'].isel(time=2,depth=0).values[10:-10,10:-10].ravel())
    div.append(delta[10:-10,10:-10].ravel())
    alph.append(strain[10:-10,10:-10].ravel())
    grad_b.append(grad_b_mag[10:-10,10:-10].ravel())

    

pi_5km = np.array(pi_5km)
pi_20km = np.array(pi_20km)
grad_b = np.array(grad_b)
div = np.array(div)
alph = np.array(alph)





ds_all = xr.open_dataset('real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_ring_path_i010_j0214_start2024-10-10/ose_pred_ens000.nc')
ds_cascade = xr.open_dataset('real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_ring_path_i010_j0214_start2024-10-10/cascade_pred/filter_5km.nc')
ds_cascade_upscale = xr.open_dataset('real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_ring_path_i010_j0214_start2024-10-10/cascade_pred/filter_20km.nc')

dx = float(ds_all['dxF'].mean().values)
dy = float(ds_all['dyF'].mean().values)
g = 9.81
lat0 = float(ds_all['YC'].mean().values)
om = 2 * np.pi / 86461
f = 2 * om * np.sin(np.deg2rad(lat0))

ds_interp = prep_for_flowsieve(ds_all, L=400e3, dx=1e3, variables=['Pred_Theta', 'Pred_Salt', 'Pred_U_subinertial', 'Pred_V_subinertial', 'Pred_Eta_subinertial'])

g     = 9.81
alpha = 2e-4   # thermal expansion (K⁻¹), typical for ~20°C seawater
beta  = 7.4e-4 # haline contraction (psu⁻¹)

sst_anom = ds_interp['Pred_Theta'].isel(time=2, depth=0)
sss_anom = ds_interp['Pred_Salt'].isel(time=2, depth=0)
u = ds_interp['Pred_U_subinertial'].isel(time=2, depth=0)
v = ds_interp['Pred_V_subinertial'].isel(time=2, depth=0)

b = g * (alpha * sst_anom - beta * sss_anom)
dx, dy = 1e3, 1e3

# gradient
db_dx, db_dy = np.gradient(b, dx, dy)
grad_b_mag = np.sqrt(db_dx**2 + db_dy**2)

dsst_dx, dsst_dy = np.gradient(sst_anom, dx, dy)
grad_sst_mag = np.sqrt(dsst_dx**2 + dsst_dy**2)

dsss_dx, dsss_dy = np.gradient(sss_anom, dx, dy)
grad_sss_mag = np.sqrt(dsss_dx**2 + dsss_dy**2)

du_dy, du_dx = np.gradient(u, dx, dy)
dv_dy, dv_dx = np.gradient(v, dx, dy)

delta = du_dx + dv_dy
zeta = dv_dx - du_dy
strain = np.sqrt((du_dx - dv_dy) ** 2 + (dv_dx + du_dy) ** 2)




# ============================================================
# Shared helper
# ============================================================
def cumulative_flux_fraction(x, y, thresholds, sign='positive'):
    flux_mask = (y > 0) if sign == 'positive' else (y < 0)
    gross = y[flux_mask].sum()
    idx = np.argsort(x)
    xs, ys, fm = x[idx], y[idx], flux_mask[idx]
    flux_contrib = np.where(fm, ys, 0.0)
    cumflux_from_right = (gross - np.cumsum(flux_contrib)) / gross * 100
    cumarea_from_right = (len(x) - np.arange(len(x))) / len(x) * 100
    frac = np.interp(thresholds, xs, cumflux_from_right)
    area = np.interp(thresholds, xs, cumarea_from_right)
    return frac, area

# ============================================================
# Pre-compute — Panel (d): Pi_5km vs delta/|f|
# ============================================================
threshold = 10000

x_d = div.ravel() / np.abs(f)
y_d = 1e6 * pi_5km.ravel()
mask_d = np.isfinite(x_d) & np.isfinite(y_d)
x_d, y_d = x_d[mask_d], y_d[mask_d]
bins_d = np.linspace(-0.5, 0.5, 51)
bin_centers_d = 0.5 * (bins_d[:-1] + bins_d[1:])
bin_indices_d = np.digitize(x_d, bins_d)
counts_d, _ = np.histogram(x_d, bins=bins_d)
valid_d = counts_d >= threshold
cond_mean_d = np.array([y_d[bin_indices_d == i].mean() for i in range(1, len(bins_d))])
dbin_d = np.diff(bins_d)
pdf_d = counts_d / (mask_d.sum() * dbin_d)

q16_d = np.array([
    np.nanpercentile(y_d[bin_indices_d == i], 15.9) if np.any(bin_indices_d == i) else np.nan
    for i in range(1, len(bins_d))
])
q84_d = np.array([
    np.nanpercentile(y_d[bin_indices_d == i], 84.1) if np.any(bin_indices_d == i) else np.nan
    for i in range(1, len(bins_d))
])

thresholds_d = np.linspace(np.percentile(x_d, 0.01), np.percentile(x_d, 99.99), 500)

# ============================================================
# Pre-compute — Panel (e): Pi_20km vs sigma/|f|
# ============================================================
x_e = alph.ravel() / np.abs(f)
y_e = 1e6 * pi_20km.ravel()
mask_e = np.isfinite(x_e) & np.isfinite(y_e)
x_e, y_e = x_e[mask_e], y_e[mask_e]
bins_e = np.linspace(0, 1.0, 101)
bin_centers_e = 0.5 * (bins_e[:-1] + bins_e[1:])
bin_indices_e = np.digitize(x_e, bins_e)
counts_e, _ = np.histogram(x_e, bins=bins_e)
valid_e = counts_e >= threshold
cond_mean_e = np.array([y_e[bin_indices_e == i].mean() for i in range(1, len(bins_e))])
dbin_e = np.diff(bins_e)
pdf_e = counts_e / (mask_e.sum() * dbin_e)

q16_e = np.array([
    np.nanpercentile(y_e[bin_indices_e == i], 15.9) if np.any(bin_indices_e == i) else np.nan
    for i in range(1, len(bins_e))
])
q84_e = np.array([
    np.nanpercentile(y_e[bin_indices_e == i], 84.1) if np.any(bin_indices_e == i) else np.nan
    for i in range(1, len(bins_e))
])

thresholds_e = np.linspace(np.percentile(x_e, 0.01), np.percentile(x_e, 99.99), 500)

# ============================================================
# SSH contour levels
# ============================================================
eta = ds_interp['Pred_Eta_subinertial'].isel(time=2, depth=0).values
vmin_eta, vmax_eta = np.nanpercentile(eta * 100, [5, 95])
eta_levels = np.linspace(vmin_eta, vmax_eta, 7)

lon = ds_interp['longitude'] / 1e3
lat = ds_interp['latitude'] / 1e3 - 50

# ============================================================
# Figure
# ============================================================
fig = plt.figure(figsize=(22, 12))
gs = fig.add_gridspec(2, 3, left=0.10, right=0.95, bottom=0.08, top=0.97, wspace=0.42, hspace=0.32)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
ax_d = fig.add_subplot(gs[1, 0])
ax_e = fig.add_subplot(gs[1, 1])
ax_f = fig.add_subplot(gs[1, 2])

# (a) Pi_5km snapshot
im_a = ax_a.pcolormesh(lon, lat, 1e6 * ds_cascade['Pi'].isel(time=2, depth=0),
                        cmap='RdBu_r', vmin=-10, vmax=10, rasterized=True)
ax_a.contourf(lon, lat, grad_b_mag, levels=[1e-7, grad_b_mag.max()], colors=['k'], alpha=0.25)
cs_a = ax_a.contour(lon, lat, eta * 100, levels=eta_levels, colors='k', linewidths=0.8)
ax_a.clabel(cs_a, fmt='%d cm', fontsize=9)
ax_a.set_xlim([-100, 100]); ax_a.set_ylim([-100, 100])
ax_a.set_aspect('equal')
ax_a.set_xlabel('x (km)'); ax_a.set_ylabel('y (km)')
ax_a.tick_params(direction='in', top=True, right=True)
pos = ax_a.get_position()
cax_a = fig.add_axes([pos.x0 - 0.06, pos.y0 + 0.15 * pos.height, 0.008, 0.70 * pos.height])
cb_a = fig.colorbar(im_a, cax=cax_a)
cax_a.yaxis.set_label_position('left'); cax_a.yaxis.tick_left()
cb_a.set_label(r'$\Pi_{5,\mathrm{km}}$ ($\mu$W m$^{-3}$)')

# (b) Pi_5km conditional mean vs divergence
ax_b.fill_between(bin_centers_d[valid_d], q16_d[valid_d], q84_d[valid_d], color='0.85', alpha=0.7, zorder=1)
ax_b.plot(bin_centers_d[valid_d], cond_mean_d[valid_d], color='k', lw=1.8, zorder=2)
ax_b.axhline(0, color='gray', ls='--', lw=0.8); ax_b.axvline(0, color='gray', ls='--', lw=0.8)
ax_b.set_xlabel(r'$\delta/|f|$')
ax_b.set_ylabel(r'$\langle \Pi_{5,\mathrm{km}} \rangle$ ($\mu$W m$^{-3}$)')
ax_b.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_b.tick_params(direction='in', top=True, right=True)

# (c) Downscale flux concentration vs divergence
frac_down, area_down = cumulative_flux_fraction(x_d, y_d, thresholds_d, sign='positive')
frac_down = 100 - frac_down; area_down = 100 - area_down
ax_c.plot(thresholds_d, frac_down, 'k-', lw=1.5, label=r'% gross downscale $\Pi_{5\mathrm{km}}$')
ax_c.plot(thresholds_d, area_down, 'k--', lw=1.5, label='% domain area')
ax_c.set_xlabel(r'$\delta/|f|$ threshold'); ax_c.set_ylabel(r'% with $\delta/|f| <$ threshold')
ax_c.legend(fontsize=10)
ax_c.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_c.tick_params(direction='in', top=True, right=True)

# (d) Pi_20km snapshot
im_d = ax_d.pcolormesh(lon, lat, 1e6 * ds_cascade_upscale['Pi'].isel(time=2, depth=0),
                        cmap='RdBu_r', vmin=-30, vmax=30, rasterized=True)
ax_d.contourf(lon, lat, strain / np.abs(f), levels=[0.25, (strain / np.abs(f)).max()], colors=['k'], alpha=0.25)
cs_d = ax_d.contour(lon, lat, eta * 100, levels=eta_levels, colors='k', linewidths=0.8)
ax_d.clabel(cs_d, fmt='%d cm', fontsize=9)
ax_d.set_xlim([-100, 100]); ax_d.set_ylim([-100, 100])
ax_d.set_aspect('equal')
ax_d.set_xlabel('x (km)'); ax_d.set_ylabel('y (km)')
ax_d.tick_params(direction='in', top=True, right=True)
pos = ax_d.get_position()
cax_d = fig.add_axes([pos.x0 - 0.06, pos.y0 + 0.15 * pos.height, 0.008, 0.70 * pos.height])
cb_d = fig.colorbar(im_d, cax=cax_d)
cax_d.yaxis.set_label_position('left'); cax_d.yaxis.tick_left()
cb_d.set_label(r'$\Pi_{20,\mathrm{km}}$ ($\mu$W m$^{-3}$)')

# (e) Pi_20km conditional mean vs strain
ax_e.fill_between(bin_centers_e[valid_e], q16_e[valid_e], q84_e[valid_e], color='0.85', alpha=0.7, zorder=1)
ax_e.plot(bin_centers_e[valid_e], cond_mean_e[valid_e], color='k', lw=1.8, zorder=2)
ax_e.axhline(0, color='gray', ls='--', lw=0.8); ax_e.axvline(0, color='gray', ls='--', lw=0.8)
ax_e.set_xlabel(r'$\sigma/|f|$')
ax_e.set_ylabel(r'$\langle \Pi_{20,\mathrm{km}} \rangle$ ($\mu$W m$^{-3}$)')
ax_e.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_e.tick_params(direction='in', top=True, right=True)

# (f) Upscale flux concentration vs strain
frac_e, area_e = cumulative_flux_fraction(x_e, y_e, thresholds_e, sign='negative')
frac_e = 100 - frac_e; area_e = 100 - area_e
ax_f.plot(thresholds_e, frac_e, 'k-', lw=1.5, label=r'% gross upscale $\Pi_{20\mathrm{km}}$')
ax_f.plot(thresholds_e, area_e, 'k--', lw=1.5, label='% domain area')
ax_f.set_xlabel(r'$\sigma/|f|$ threshold'); ax_f.set_ylabel(r'% with $\sigma/|f| <$ threshold')
ax_f.legend(fontsize=10)
ax_f.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_f.tick_params(direction='in', top=True, right=True)

for ax, label in zip([ax_a, ax_b, ax_c, ax_d, ax_e, ax_f], ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']):
    ax.text(-0.12, 1.02, label, transform=ax.transAxes, fontsize=20, fontweight='bold')

plt.savefig('paper_figs/cascade_spatial_organization_main_text.png', dpi=300, bbox_inches='tight')

plt.close('all')

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 12,
})

# ============================================================
# Shared helper
# ============================================================
def cumulative_flux_fraction(x, y, thresholds, sign='positive'):
    flux_mask = (y > 0) if sign == 'positive' else (y < 0)
    gross = y[flux_mask].sum()
    idx = np.argsort(x)
    xs, ys, fm = x[idx], y[idx], flux_mask[idx]
    flux_contrib = np.where(fm, ys, 0.0)
    cumflux_from_right = (gross - np.cumsum(flux_contrib)) / gross * 100
    cumarea_from_right = (len(x) - np.arange(len(x))) / len(x) * 100
    frac = np.interp(thresholds, xs, cumflux_from_right)
    area = np.interp(thresholds, xs, cumarea_from_right)
    return frac, area

# ============================================================
# Pre-compute — Pi_5km vs sigma/|f|
# ============================================================
threshold = 10000

x_e = alph.ravel() / np.abs(f)
y_e = 1e6 * pi_5km.ravel()
mask_e = np.isfinite(x_e) & np.isfinite(y_e)
x_e, y_e = x_e[mask_e], y_e[mask_e]
bins_e = np.linspace(0, 1.0, 101)
bin_centers_e = 0.5 * (bins_e[:-1] + bins_e[1:])
bin_indices_e = np.digitize(x_e, bins_e)
counts_e, _ = np.histogram(x_e, bins=bins_e)
valid_e = counts_e >= threshold
cond_mean_e = np.array([y_e[bin_indices_e == i].mean() for i in range(1, len(bins_e))])
q16_e = np.array([
    np.nanpercentile(y_e[bin_indices_e == i], 15.9) if np.any(bin_indices_e == i) else np.nan
    for i in range(1, len(bins_e))
])
q84_e = np.array([
    np.nanpercentile(y_e[bin_indices_e == i], 84.1) if np.any(bin_indices_e == i) else np.nan
    for i in range(1, len(bins_e))
])
thresholds_e = np.linspace(np.percentile(x_e, 0.01), np.percentile(x_e, 99.99), 500)

# ============================================================
# Pre-compute — Pi_20km vs delta/|f|
# ============================================================
x_d = div.ravel() / np.abs(f)
y_d = 1e6 * pi_20km.ravel()
mask_d = np.isfinite(x_d) & np.isfinite(y_d)
x_d, y_d = x_d[mask_d], y_d[mask_d]
bins_d = np.linspace(-0.5, 0.5, 51)
bin_centers_d = 0.5 * (bins_d[:-1] + bins_d[1:])
bin_indices_d = np.digitize(x_d, bins_d)
counts_d, _ = np.histogram(x_d, bins=bins_d)
valid_d = counts_d >= threshold
cond_mean_d = np.array([y_d[bin_indices_d == i].mean() for i in range(1, len(bins_d))])
q16_d = np.array([
    np.nanpercentile(y_d[bin_indices_d == i], 15.9) if np.any(bin_indices_d == i) else np.nan
    for i in range(1, len(bins_d))
])
q84_d = np.array([
    np.nanpercentile(y_d[bin_indices_d == i], 84.1) if np.any(bin_indices_d == i) else np.nan
    for i in range(1, len(bins_d))
])
thresholds_d = np.linspace(np.percentile(x_d, 0.01), np.percentile(x_d, 99.99), 500)

# ============================================================
# Figure — 2x2
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
ax_a, ax_b = axes[0]
ax_c, ax_d = axes[1]

# (a) Pi_5km conditional mean vs sigma/|f|
ax_a.fill_between(bin_centers_e[valid_e], q16_e[valid_e], q84_e[valid_e], color='0.85', alpha=0.7, zorder=1)
ax_a.plot(bin_centers_e[valid_e], cond_mean_e[valid_e], lw=1.5, color='k', zorder=2)
ax_a.axhline(0, color='gray', ls='--', lw=0.8)
ax_a.axvline(0, color='gray', ls='--', lw=0.8)
ax_a.set_xlabel(r'$\sigma/|f|$')
ax_a.set_ylabel(r'$\langle \Pi_{5,\mathrm{km}} \rangle$ ($\mu$W m$^{-3}$)')
ax_a.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_a.tick_params(which='both', direction='in', top=True, right=True)

# (b) Downscale flux concentration vs sigma/|f|
frac_e, area_e = cumulative_flux_fraction(x_e, y_e, thresholds_e, sign='negative')
frac_e = 100 - frac_e; area_e = 100 - area_e
ax_b.plot(thresholds_e, frac_e, 'k-', lw=1.5, label=r'% gross downscale $\Pi_{5\mathrm{km}}$')
ax_b.plot(thresholds_e, area_e, 'k--', lw=1.5, label='% domain area')
ax_b.set_xlabel(r'$\sigma/|f|$ threshold')
ax_b.set_ylabel(r'% with $\sigma/|f| <$ threshold')
ax_b.legend(fontsize=10)
ax_b.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_b.tick_params(which='both', direction='in', top=True, right=True)

# (c) Pi_20km conditional mean vs delta/|f|
ax_c.fill_between(bin_centers_d[valid_d], q16_d[valid_d], q84_d[valid_d], color='0.85', alpha=0.7, zorder=1)
ax_c.plot(bin_centers_d[valid_d], cond_mean_d[valid_d], lw=1.5, color='k', zorder=2)
ax_c.axhline(0, color='gray', ls='--', lw=0.8)
ax_c.axvline(0, color='gray', ls='--', lw=0.8)
ax_c.set_xlabel(r'$\delta/|f|$')
ax_c.set_ylabel(r'$\langle \Pi_{20,\mathrm{km}} \rangle$ ($\mu$W m$^{-3}$)')
ax_c.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_c.tick_params(which='both', direction='in', top=True, right=True)

# (d) Upscale flux concentration vs delta/|f|
frac_d, area_d = cumulative_flux_fraction(x_d, y_d, thresholds_d, sign='negative')
frac_d = 100 - frac_d; area_d = 100 - area_d
ax_d.plot(thresholds_d, frac_d, 'k-', lw=1.5, label=r'% gross upscale $\Pi_{20\mathrm{km}}$')
ax_d.plot(thresholds_d, area_d, 'k--', lw=1.5, label='% domain area')
ax_d.set_xlabel(r'$\delta/|f|$ threshold')
ax_d.set_ylabel(r'% with $\delta/|f| <$ threshold')
ax_d.legend(fontsize=10)
ax_d.grid(True, ls='--', lw=0.4, alpha=0.5)
ax_d.tick_params(which='both', direction='in', top=True, right=True)

for ax, label in zip([ax_a, ax_b, ax_c, ax_d], ['(a)', '(b)', '(c)', '(d)']):
    ax.text(-0.12, 1.02, label, transform=ax.transAxes, fontsize=20, fontweight='bold')

plt.tight_layout()
plt.savefig('paper_figs/cascade_div20km_strain5km_combined.pdf', dpi=300, bbox_inches='tight')

plt.close('all')