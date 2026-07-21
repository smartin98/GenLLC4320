import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cmocean
from glob import glob
import os
from scipy.ndimage import gaussian_filter

def vorticity(u,v, dx, dy):
    return np.gradient(v)[1]/dx - np.gradient(u)[0]/dy

def vorticity_ssh(eta, dx, dy, f, g = 9.81):
    grad_eta = np.gradient(eta)
    return (g/f) * (np.gradient(grad_eta[0])[0]/dy**2 + np.gradient(grad_eta[1])[1]/dx**2)

base_dir = 'real_world_ensemble_preds_drop_center_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'
run_dirs = os.listdir(base_dir)
run_dirs = [r for r in run_dirs if 'arc' in r]

path = os.path.join(base_dir,'ose_preds_arc_i01474_j01224_start2024-09-02')

files = sorted(glob(path+ '/*.nc'))
ds = xr.open_mfdataset(files, concat_dim='member',combine='nested')

dx = float(ds['dxF'].mean().values)
dy = float(ds['dyF'].mean().values)
g = 9.81
lat0 = float(ds['YC'].mean().values)
om = 2 * np.pi / 86461
f = 2 * om * np.sin(np.deg2rad(lat0))

x_coords = dx * (np.arange(128) - 64)/1e3
y_coords = dy * (np.arange(128) - 64)/1e3

fig, axs = plt.subplots(4, 5, figsize=(13, 9))
i0, i1 = 40, 40 + 128
j0, j1 = 80, 80 + 128
vort_lim = 1

for t in range(5):
    mask = ds['ObsL3_Eta_subinertial'].isel(time=t, member=0)
    mask = mask.where(mask != 0)
    mask = mask.where(mask.isnull(), other=1)

    spread = ds['Pred_Eta_subinertial'].isel(time=t).std('member').values[i0:i1, j0:j1] / 0.179
    im_spread = axs[0, t].pcolormesh(x_coords, y_coords, spread,
                                     cmap='Spectral_r', clim=(0, 0.5), rasterized=True)

    vort = vorticity(ds['Pred_U_subinertial'].isel(time=t, member=0).values,
                     ds['Pred_V_subinertial'].isel(time=t, member=0).values, dx, dy)
    im_vort = axs[1, t].pcolormesh(x_coords, y_coords, vort[i0:i1, j0:j1] / np.abs(f),
                                   cmap=cmocean.cm.balance, clim=(-vort_lim, vort_lim), rasterized=True)

    vort = vorticity(ds['Pred_U_subinertial'].isel(time=t, member=1).values,
                     ds['Pred_V_subinertial'].isel(time=t, member=1).values, dx, dy)
    axs[2, t].pcolormesh(x_coords, y_coords, vort[i0:i1, j0:j1] / np.abs(f),
                         cmap=cmocean.cm.balance, clim=(-vort_lim, vort_lim), rasterized=True)

    vort_ssh = vorticity_ssh(
        gaussian_filter(ds['SourceObsL4_Eta_subinertial'].isel(time=t, member=0).values, sigma=3),
        dx, dy, f, g)
    axs[3, t].pcolormesh(x_coords, y_coords, vort_ssh[i0:i1, j0:j1] / np.abs(f),
                         cmap=cmocean.cm.balance, clim=(-vort_lim, vort_lim), rasterized=True)

    for i in range(4):
        axs[i, t].contourf(x_coords, y_coords, mask[i0:i1, j0:j1].fillna(0).values,
                           levels=[0.5, 1.5], hatches=['////'], colors='none', alpha=0.0)

# ── Axes formatting ───────────────────────────────────────────────────────────
row_labels = ['Ensemble Spread\nGenLLC', 'Member 1\nGenLLC', 'Member 2\nGenLLC', 'NeurOST']
panel_labels = iter('abcdefghijklmnopqrstu')

for i in range(4):
    for j in range(5):
        ax = axs[i, j]
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7, length=3, pad=2)

        if i < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('$y$ [km]', fontsize=8)

        if j > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('$x$ [km]', fontsize=8)

        # Panel label — placed just ABOVE the axes in axes coordinates (y > 1)
        label = f'({next(panel_labels)})'
        ax.text(-0.1, 1.02, label,
                transform=ax.transAxes,
                fontsize=10,
                va='bottom', ha='left', color='k')

    # Row label
    axs[i, 0].text(-0.4, 0.5, row_labels[i],
                   transform=axs[i, 0].transAxes,
                   fontsize=10, fontweight='bold',
                   va='center', ha='center', rotation=90)

# Column titles — pushed up a touch to leave room for panel labels
col_titles = [f't = {12 * t} hrs' for t in range(5)]
for t, title in enumerate(col_titles):
    axs[0, t].set_title(title, fontsize=10, pad=14, fontweight='bold',)  # extra pad clears the (a) label

# ── Layout ────────────────────────────────────────────────────────────────────
plt.subplots_adjust(left=0.10, right=0.87, top=0.93, bottom=0.08,
                    hspace=0.22, wspace=0.08)

fig.canvas.draw()

# ── Colorbars ─────────────────────────────────────────────────────────────────
CBAR_W    = 0.013
CBAR_GAP  = 0.012
CBAR_FRAC = 0.70

# Spread cbar (row 0)
p0          = axs[0, 4].get_position()
cbar_full_h = p0.height
cbar_h      = cbar_full_h * CBAR_FRAC
cbar_y0     = p0.y0 + (cbar_full_h - cbar_h) / 2

cbar_ax_spr = fig.add_axes([p0.x1 + CBAR_GAP, cbar_y0, CBAR_W, cbar_h])
cb_spr = fig.colorbar(im_spread, cax=cbar_ax_spr)
cb_spr.set_label(r'SSH ens. std / $\sigma_\eta$', fontsize=11, labelpad=4)
cb_spr.set_ticks([0, 0.25, 0.5])
cb_spr.ax.tick_params(labelsize=9, length=3)

# Vorticity cbar (rows 1–3)
p1_top      = axs[1, 4].get_position()
p3_bot      = axs[3, 4].get_position()
cbar_full_h = p1_top.y1 - p3_bot.y0
cbar_h      = cbar_full_h * CBAR_FRAC
cbar_y0     = p3_bot.y0 + (cbar_full_h - cbar_h) / 2

cbar_ax_vort = fig.add_axes([p3_bot.x1 + CBAR_GAP, cbar_y0, CBAR_W, cbar_h])
cb_vort = fig.colorbar(im_vort, cax=cbar_ax_vort)
cb_vort.set_label(r'$\zeta / f$', fontsize=11, labelpad=4)
cb_vort.set_ticks([-1, -0.5, 0, 0.5, 1])
cb_vort.ax.tick_params(labelsize=9, length=3)

fig.savefig('paper_figs/schematic_time_series.png', dpi=300, bbox_inches='tight')