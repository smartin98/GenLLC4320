import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cmocean
import seaborn
import zarr
import sys

from SwotDB import SWOTSpatialIndex, query_swot_data
import os
from src.obs import *

import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ----------------------------------------------------------------------
# 0. Style / constants
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "mathtext.default": "regular",
})


files_ring = [f for f in os.listdir('input_data/seviri_geostationary/') if '20240920' in f]
files_arc = [f for f in os.listdir('input_data/seviri_geostationary/') if '20241005' in f]

ds_sst_ring = xr.open_dataset('input_data/seviri_geostationary/' + files_ring[1])
ds_sst_arc = xr.open_dataset('input_data/seviri_geostationary/' + files_arc[1])

lat_min = -60
lat_max = -20
lon_min = -20
lon_max = 60

index = SWOTSpatialIndex.load('/nobackup/samart18/SwotDB/swot_index_L3_LR_SSH_EXPERT_2.0')

time_min = '2024-09-20'
time_max = '2024-09-21'

ds_swot_ring = query_swot_data(index,
                              lat_min, 
                              lat_max, 
                              lon_min, 
                              lon_max,
                              time_start = pd.Timestamp(time_min), 
                              time_end= pd.Timestamp(time_max),
                              variables=['ssha_unfiltered'],
                              mask_nadir = True,
                              
                             )

time_min = '2024-10-05'
time_max = '2024-10-06'

ds_swot_arc = query_swot_data(index,
                              lat_min, 
                              lat_max, 
                              lon_min, 
                              lon_max,
                              time_start = pd.Timestamp(time_min), 
                              time_end= pd.Timestamp(time_max),
                              variables=['ssha_unfiltered'],
                              mask_nadir = True,
                              
                             )

ds_neurost = xr.open_dataset('/nobackup/samart18/GenLLC4320/input_data/neurost_ssh/NeurOST_SSH-SST_20240921_20250206.nc').isel(longitude=slice(0,-1))

mask_nan = (np.isnan(ds_neurost['ugos'].isel(time = 0).values))

ds_neurost['longitude'] = (ds_neurost['longitude'] + 180) % 360 - 180
ds_neurost = ds_neurost.sortby('longitude')

PROJ = ccrs.PlateCarree()

# Study boxes:  [lon_min, lon_max, lat_min, lat_max]
RING_BOX = [-7.8, 6.8, -38.1, -26.8]
ARC_BOX  = [25.5, 40.0, -45.9, -35.7]

# Region accent colours — reuse across the paper
RING_C = "#2ca6a4"   # teal   -> Ring Path (quiescent)
ARC_C  = "#e3692a"   # orange -> Return Current (energetic)

LAND_C = "0.82"
COAST_LW = 0.5
REGION_EXTENT = [-15, 60, -55, -20]

# ---- Manual colour limits (edit) -------------------------------------
SPEED_VMAX = 1.2                      # m/s, panel (a)
SSHA_VMIN, SSHA_VMAX = -0.3, 0.3      # m, SWOT swaths
# Separate SST limits per region (set to your data's units/range)
SST_RING_VMIN, SST_RING_VMAX = 290.0, 300.0
SST_ARC_VMIN,  SST_ARC_VMAX  = 284.0, 296.0


def _box_xy(box):
    lo0, lo1, la0, la1 = box
    return ([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0])


def _outline(lw=3.4):
    return [pe.Stroke(linewidth=lw, foreground="white"), pe.Normal()]


# ----------------------------------------------------------------------
# 1. Figure scaffold — shared plot span so (a) aligns with (b)+(c)
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(7.4, 6.4))

# Shared horizontal plotting span for ALL panels' map boxes.
# Colourbars live outside this span (left of it, right of it, or below).
PLOT_LEFT, PLOT_RIGHT = 0.13, 0.88

# (a) top, full plotting width; its colourbar sits just right of PLOT_RIGHT
A_BOTTOM, A_TOP = 0.60, 0.97
ax_a = fig.add_axes([PLOT_LEFT, A_BOTTOM, PLOT_RIGHT - PLOT_LEFT,
                     A_TOP - A_BOTTOM], projection=PROJ)
cax_a = fig.add_axes([PLOT_RIGHT + 0.015, A_BOTTOM + 0.03, 0.014,
                      (A_TOP - A_BOTTOM) - 0.06])

# (b)+(c): outer edges match PLOT_LEFT/PLOT_RIGHT so they align under (a)
B_BOTTOM, B_TOP = 0.18, 0.50
GAP = 0.07
COL_W = (PLOT_RIGHT - PLOT_LEFT - GAP) / 2.0
ax_b = fig.add_axes([PLOT_LEFT, B_BOTTOM, COL_W, B_TOP - B_BOTTOM],
                    projection=PROJ)
ax_c = fig.add_axes([PLOT_LEFT + COL_W + GAP, B_BOTTOM, COL_W, B_TOP - B_BOTTOM],
                    projection=PROJ)

# SST colourbars: (b) just LEFT of PLOT_LEFT, (c) just RIGHT of PLOT_RIGHT
cax_sst_b = fig.add_axes([PLOT_LEFT - 0.065, B_BOTTOM + 0.03, 0.014,
                          (B_TOP - B_BOTTOM) - 0.06])
cax_sst_c = fig.add_axes([PLOT_RIGHT + 0.015, B_BOTTOM + 0.03, 0.014,
                          (B_TOP - B_BOTTOM) - 0.06])

# SWOT SSHA colourbar — horizontal, centred under the (b)+(c) block,
# raised close to the panels to remove the white gap
cax_swot = fig.add_axes([PLOT_LEFT + 0.10, B_BOTTOM - 0.045,
                         (PLOT_RIGHT - PLOT_LEFT) - 0.20, 0.015])

# ----------------------------------------------------------------------
# 2. Panel (a) — regional context
# ----------------------------------------------------------------------
def panel_regional(ax, ds_neurost, t=0):
    speed = np.sqrt((ds_neurost["ugos"]**2 + ds_neurost["vgos"]**2).isel(time=t))
    im = ax.pcolormesh(ds_neurost["longitude"], ds_neurost["latitude"], speed,
                       cmap=cmocean.cm.ice, vmin=0, vmax=SPEED_VMAX,
                       transform=PROJ, rasterized=True, shading="auto")
    ax.add_feature(cfeature.LAND, facecolor=LAND_C, zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=COAST_LW, zorder=4)
    ax.set_extent(REGION_EXTENT, crs=PROJ)

    for box, c, name in [(RING_BOX, RING_C, "Ring Path"),
                         (ARC_BOX, ARC_C, "Return Current")]:
        xs, ys = _box_xy(box)
        ax.plot(xs, ys, lw=2.2, color=c, transform=PROJ, zorder=6,
                path_effects=_outline())
        lo0, lo1, la0, la1 = box
        ax.text((lo0+lo1)/2, la1+1.0, name, color=c, fontsize=9,
                fontweight="bold", ha="center", va="bottom", transform=PROJ,
                zorder=7,
                path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6",
                      alpha=0.5, linestyle=":")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 8}; gl.ylabel_style = {"size": 8}

    cb = fig.colorbar(im, cax=cax_a, extend="max")
    cb.set_label("Surface current speed (m s$^{-1}$)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    ax.set_title("(a)", loc="left", fontsize=11, fontweight="bold", pad=4)


# ----------------------------------------------------------------------
# 3. Panels (b)/(c) — SST background + SWOT swaths
# ----------------------------------------------------------------------
def panel_sampling(ax, box, accent, label, ds_sst, ds_swot,
                   sst_vmin, sst_vmax, t=0):
    lo0, lo1, la0, la1 = box

    sst = ds_sst["sea_surface_temperature"].isel(time=t)
    im_sst = ax.pcolormesh(ds_sst["lon"], ds_sst["lat"], sst,
                           cmap=cmocean.cm.thermal, vmin=sst_vmin, vmax=sst_vmax,
                           transform=PROJ, rasterized=True, shading="auto")

    sc = ax.scatter(np.asarray(ds_swot["longitude"]).ravel(),
                    np.asarray(ds_swot["latitude"]).ravel(),
                    c=np.asarray(ds_swot["ssha_unfiltered"]).ravel(), s=1.2,
                    cmap=cmocean.cm.balance, vmin=SSHA_VMIN, vmax=SSHA_VMAX,
                    transform=PROJ, rasterized=True, zorder=4)

    ax.add_feature(cfeature.LAND, facecolor=LAND_C, zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=COAST_LW, zorder=6)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Rectangle((lo0, la0), lo1-lo0, la1-la0, fill=False,
                           edgecolor=accent, lw=2.4, zorder=8, transform=PROJ))
    ax.set_extent([lo0, lo1, la0, la1], crs=PROJ)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6",
                      alpha=0.4, linestyle=":")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 7.5}; gl.ylabel_style = {"size": 7.5}
    ax.set_title(label, loc="left", fontsize=11, fontweight="bold", pad=4,
                 color=accent)
    return im_sst, sc


# ----------------------------------------------------------------------
# 4. Build
# ----------------------------------------------------------------------
def make_figure(ds_neurost, ds_sst_ring, ds_swot_ring,
                ds_sst_arc, ds_swot_arc, t=0, savepath=None):
    panel_regional(ax_a, ds_neurost, t=t)

    im_sst_b, _ = panel_sampling(ax_b, RING_BOX, RING_C, "(b)  Ring Path",
                                 ds_sst_ring, ds_swot_ring,
                                 np.nanmin(ds_sst_ring['sea_surface_temperature']), np.nanmax(ds_sst_ring['sea_surface_temperature']), t=t)
    im_sst_c, sc_c = panel_sampling(ax_c, ARC_BOX, ARC_C, "(c)  Return Current",
                                    ds_sst_arc, ds_swot_arc,
                                    np.nanmin(ds_sst_arc['sea_surface_temperature']), np.nanmax(ds_sst_arc['sea_surface_temperature']), t=t)

    # (b) SST colourbar on the LEFT, ticks/label on the left side
    cb_b = fig.colorbar(im_sst_b, cax=cax_sst_b, extend="both")
    cb_b.set_label("Ring Path SST (K)", fontsize=8)
    cb_b.ax.tick_params(labelsize=7.5)
    cax_sst_b.yaxis.set_ticks_position("left")
    cax_sst_b.yaxis.set_label_position("left")

    # (c) SST colourbar on the RIGHT
    cb_c = fig.colorbar(im_sst_c, cax=cax_sst_c, extend="both")
    cb_c.set_label("Return Current SST (K)", fontsize=8)
    cb_c.ax.tick_params(labelsize=7.5)

    # shared SWOT SSHA colourbar — horizontal along the bottom
    cb_s = fig.colorbar(sc_c, cax=cax_swot, orientation="horizontal",
                        extend="both")
    cb_s.set_label("SWOT SSHA (m)", fontsize=8)
    cb_s.ax.tick_params(labelsize=7.5)

    if savepath:
        fig.savefig(savepath, dpi=350, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------
# 5. Example call
# ----------------------------------------------------------------------
fig = make_figure(
    ds_neurost=ds_neurost,
    ds_sst_ring=ds_sst_ring.sel(lon=slice(RING_BOX[0]-0.1, RING_BOX[1]+0.1),
                           lat=slice(RING_BOX[2]-0.1, RING_BOX[3]+0.1)),
    ds_swot_ring=ds_swot_ring,
    ds_sst_arc=ds_sst_arc.sel(lon=slice(ARC_BOX[0]-0.1, ARC_BOX[1]+0.1),
                          lat=slice(ARC_BOX[2]-0.1, ARC_BOX[3]+0.1)),
    ds_swot_arc=ds_swot_arc,
    t=0,
    savepath="paper_figs/figure1_study_region.png",
)
