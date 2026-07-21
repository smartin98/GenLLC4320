import numpy as np
import xarray as xr
from glob import glob
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
import cmocean
from scipy.ndimage import convolve

def build_tophat_kernel(l_km, dx_km, dy_km):
    """
    Build the smoothed top-hat kernel G_l(r) from Storer et al. (2022), Eq. 20.
    
    G_l(r) = (A/2) * (1 - tanh[10 * (|r|/(l/2) - 1)])
    
    Parameters
    ----------
    l_km  : filter scale in km (the 'l' in the paper)
    dx_km : grid spacing in x (km)
    dy_km : grid spacing in y (km)
    
    Returns
    -------
    kernel : 2D numpy array, normalized to sum to 1
    """
    # Kernel needs to be wide enough to capture the taper — use 1.5*l as half-width
    half_nx = int(np.ceil(0.75 * l_km / dx_km))
    half_ny = int(np.ceil(0.75 * l_km / dy_km))
    
    # Build coordinate arrays (in km) centred on 0
    x = np.arange(-half_nx, half_nx + 1) * dx_km   # (2*half_nx+1,)
    y = np.arange(-half_ny, half_ny + 1) * dy_km   # (2*half_ny+1,)
    xx, yy = np.meshgrid(x, y)                      # (ny_k, nx_k)
    
    r = np.sqrt(xx**2 + yy**2)   # distance from centre in km
    
    # Smoothed top-hat (un-normalized)
    kernel = 0.5 * (1.0 - np.tanh(10.0 * (r / (l_km / 2.0) - 1.0)))
    
    # Normalize so kernel sums to 1 (discrete equivalent of integrating to unity)
    kernel /= kernel.sum()
    
    return kernel


def lowpass_filter(ds, l_km=100.0):
    """
    Apply a smoothed top-hat low-pass spatial filter to ugos and vgos,
    using the kernel from Storer et al. (2022) Eq. 20.
    
    Parameters
    ----------
    ds   : xr.Dataset with ugos, vgos, latitude, longitude, time
    l_km : filter scale l in km (the cutoff length scale from the paper)
    
    Returns
    -------
    (ugos_filtered, vgos_filtered) as xr.DataArrays
    """
    # --- Grid spacing in km -------------------------------------------
    lat_mean = float(ds.latitude.mean())
    dy_km = float(np.diff(ds.latitude.values).mean()) * 111.32
    dx_km = float(np.diff(ds.longitude.values).mean()) * 111.32 * np.cos(np.radians(lat_mean))

    # --- Build kernel -------------------------------------------------
    kernel = build_tophat_kernel(l_km, dx_km, dy_km)
    print(f"Grid spacing: dx={dx_km:.2f} km, dy={dy_km:.2f} km")
    print(f"Kernel size: {kernel.shape[0]} x {kernel.shape[1]} grid cells for l={l_km} km")

    # --- NaN-aware convolution ----------------------------------------
    def _filter_2d(arr):
        """Convolve a (lat, lon) slice with G_l, ignoring NaNs."""
        nan_mask = np.isnan(arr)
        filled   = np.where(nan_mask, 0.0, arr)
        valid    = (~nan_mask).astype(float)          # 1 where data exists

        smoothed = convolve(filled, kernel, mode="reflect")
        weights  = convolve(valid,  kernel, mode="reflect")

        with np.errstate(invalid="ignore"):
            result = np.where(weights > 0.05, smoothed / weights, np.nan)
        return result

    # --- Apply over time ----------------------------------------------
    def filter_dataarray(da):
        filtered = np.empty_like(da.values)
        for t in range(da.sizes["time"]):
            filtered[:, :, t] = _filter_2d(da.values[:, :, t])
        return xr.DataArray(
            filtered,
            coords=da.coords,
            dims=da.dims,
            attrs={
                **da.attrs,
                "long_name": da.attrs.get("long_name", "") + f" (top-hat l={l_km} km)",
                "filter_scale_km": l_km,
                "filter_type": "smoothed top-hat (Storer et al. 2022 Eq. 20)",
            },
        )

    return filter_dataarray(ds["ugosa"]), filter_dataarray(ds["vgosa"])


def plot_pi_vs_scale_combined(ds_main, ds_secondary, month_ranges, n_bootstrap=1000, ci=95, ax=None):
    """
    Plots ds_main (solid + shading) and ds_secondary (dashed, no shading) on same axes.
    month_ranges: dict of label -> (start_month, end_month)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    
    months_main = ds_main['time'].dt.month.values
    months_sec  = ds_secondary['time'].dt.month.values
    scales      = ds_main['scale'].values

    # Use a color cycle so both datasets share colors per season
    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    
    for i, (label, (m_start, m_end)) in enumerate(month_ranges.items()):
        color = prop_cycle[i]
        
        def season_mask(months):
            if m_start <= m_end:
                return (months >= m_start) & (months <= m_end)
            else:
                return (months >= m_start) | (months <= m_end)
        
        # --- GenLLC (solid + shading) ---
        pi_main = ds_main['Pi'].isel(time=season_mask(months_main)).values
        mean_main = pi_main.mean(axis=0)
        boot_means = np.array([
            pi_main[np.random.randint(0, len(pi_main), len(pi_main))].mean(axis=0)
            for _ in range(n_bootstrap)
        ])
        lo = np.percentile(boot_means, (100 - ci) / 2, axis=0)
        hi = np.percentile(boot_means, 100 - (100 - ci) / 2, axis=0)
        
        ax.semilogx(1/scales, 1e6 * mean_main, color=color, linestyle='-', label=f'GenLLC ({label})')
        ax.fill_between(1/scales, 1e6 * lo, 1e6 * hi, color=color, alpha=0.3)
        
        # --- NeurOST (dashed, no shading) ---
        pi_sec = ds_secondary['Pi'].isel(time=season_mask(months_sec)).values
        mean_sec = pi_sec.mean(axis=0)
        
        ax.semilogx(1/scales, 1e6 * mean_sec, color=color, linestyle='--', label=f'NeurOST ({label})')
    
    ax.legend(loc='center right')
    return ax

def load_scale_files(dir_root, scale, mode='true', osse=True, scale_max=None, months=None, variable = 'Pi'):
    """
    months: list of ints (1-12), e.g. [1, 2, 3] for Jan-Mar. If None, loads all months.
    """
    files = glob(dir_root + '*/cascade_' + mode + f'/*{scale}km.nc')
    
    if months is not None:
        def extract_month(f):
            # Extract date from parent dir name, e.g. '...start2024-08-07'
            parent = '/'.join(f.split('/')[:-2])
            dirname = os.path.basename(parent)
            date_str = dirname.split('start')[-1]  # '2024-08-07'
            return int(date_str.split('-')[1])
        
        files = [f for f in files if extract_month(f) in months]
    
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
        ds = xr.open_dataset(f)[[variable]].load()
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

def vorticity(u,v, dx, dy):
    return np.gradient(v)[1]/dx - np.gradient(u)[0]/dy

def grad_mag(psi, dx, dy):
    grad = np.gradient(psi)
    return np.sqrt((grad[1]/dx)**2 + (grad[0]/dy)**2)


def vorticity_ssh(eta, dx, dy, f, g = 9.81):
    grad_eta = np.gradient(eta)
    return (g/f) * (np.gradient(grad_eta[0])[0]/dy**2 + np.gradient(grad_eta[1])[1]/dx**2)

def subset_valid_region(ds, scale):
    return ds.sel(longitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3), latitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3),)

def subset_valid_region(ds, scale):
    return ds.sel(longitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3), latitude = slice(-200e3 + scale*1e3,200e3 - scale*1e3),)

dir_root = 'real_world_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch/ose_preds_ring_path'

scales = np.array([3,5,10,20,30,40,50,60,70,80,90,100])

# --- Cache paths for the (slow) Pi-vs-scale extraction ---------------------
# Named after dir_root's basename so different runs/experiments don't clash.
cache_dir = 'cache'
os.makedirs(cache_dir, exist_ok=True)
run_tag = os.path.basename(os.path.normpath(dir_root))
cache_pred_path     = os.path.join(cache_dir, f'ds_output_pred_{run_tag}.nc')
cache_neurost_path  = os.path.join(cache_dir, f'ds_output_neurost_{run_tag}.nc')

if os.path.exists(cache_pred_path) and os.path.exists(cache_neurost_path):
    print(f'Loading cached Pi(scale) datasets from {cache_pred_path} and {cache_neurost_path}')
    ds_output_pred = xr.open_dataset(cache_pred_path).load()
    ds_output_neurost = xr.open_dataset(cache_neurost_path).load()
else:
    for s,scale in enumerate(scales):
        print(scale)
        mode = 'pred'
        ds = load_scale_files(dir_root, scale, mode='pred', osse = False,scale_max = 100)
        ds = subset_valid_region(ds, scale)
        if s == 0:
            pi_pred = np.zeros((ds['time'].values.shape[0], scales.shape[0]))

        pi_pred[:,s] = ds['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

        
        ds = load_scale_files(dir_root, scale, mode='geo_obsl4', osse = False,scale_max = 100)
        ds = subset_valid_region(ds, scale)
        if s == 0:
            pi_neurost = np.zeros((ds['time'].values.shape[0], scales.shape[0]))
        pi_neurost[:,s] = ds['Pi'].isel(depth=0).mean(['time','longitude','latitude']).values

    ds_output_pred = xr.Dataset(coords={'time': ds['time'].isel(time=2).values, 'scale':scales})
    ds_output_neurost = xr.Dataset(coords={'time': ds['time'].isel(time=2).values, 'scale':scales})

    ds_output_pred['Pi'] = (('time', 'scale'), pi_pred)
    ds_output_neurost['Pi'] = (('time', 'scale'), pi_neurost)
    ds_output_pred['time'] = ds['time'].isel(time=2).values
    ds_output_neurost['time'] = ds['time'].isel(time=2).values
    mask = ds_output_pred['Pi'].isnull().any(dim='scale')
    ds_output_pred = ds_output_pred.isel(time=~mask)
    mask = ds_output_neurost['Pi'].isnull().any(dim='scale')
    ds_output_neurost = ds_output_neurost.isel(time=~mask)

    print(f'Saving Pi(scale) datasets to {cache_pred_path} and {cache_neurost_path}')
    ds_output_pred.to_netcdf(cache_pred_path)
    ds_output_neurost.to_netcdf(cache_neurost_path)


month_ranges = {
    'Winter/Spring': (6, 11),
    'Summer/Autumn': (12, 5),
}

# --- Load / compute the time-series data used in panel (b) ----------------
dir_neurost = '/nobackup/samart18/GenLLC4320/input_data/neurost_ssh/'
ds_ts = xr.open_mfdataset(sorted(glob(dir_neurost+'*.nc')))

ds_ts['longitude'] = (ds_ts['longitude'] + 180) % 360 - 180
ds_ts = ds_ts.sortby('longitude')
ds_ts = ds_ts.sel(longitude=slice(-7.8,6.8), latitude = slice(-38.1,-26.8)).load()

u_coarse,  v_coarse  = lowpass_filter(ds_ts, l_km=80.0)

# ── Compute ────────────────────────────────────────────────────────────────
ke = (
    1000 * 0.5 * (u_coarse**2 + v_coarse**2)
    .sel(time=slice("2023-12-01", None))
    .mean(["longitude", "latitude"])
)
time_vals = ke.time.values
ke_vals   = ke.values

# 30-day centred rolling mean
ke_smooth = ke.rolling(time=30, center=True, min_periods=15).mean().values

# bootstrap 95% CI on the rolling mean (optional — remove if too slow)
n_boot = 500
boot = np.array([
    ke.rolling(time=30, center=True, min_periods=15)
      .mean()
      .values[np.random.randint(0, len(ke_vals))]
    for _ in range(n_boot)
])

# ── Combined Figure: (a) Pi vs scale | (b) KE time series ─────────────────
plt.rcdefaults()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

# --- Panel (a): energy cascade Pi vs inverse length scale -----------------
ax_a = axes[0]
plot_pi_vs_scale_combined(ds_output_pred, ds_output_neurost, month_ranges, ax=ax_a)

ax_a.hlines(0,
            np.min(1/ds_output_pred['scale'].values),
            np.max(1/ds_output_pred['scale'].values),
            linestyle='--', color='gray')
ax_a.set_xlabel('Inverse Length Scale [1/km]')
ax_a.set_ylabel('$\Pi_l$ [$\mu Wm^{-3}$]')
ax_a.set_title('(a)', loc='left', fontweight='bold')

# --- Panel (b): mesoscale KE time series ----------------------------------
ax_b = axes[1]
prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
color = prop_cycle[0]

# Daily signal — thin, same color
ax_b.plot(time_vals, ke_vals,
          color=color, linewidth=0.7, alpha=0.4)

# 30-day mean — bold
ax_b.plot(time_vals, ke_smooth,
          color=color, linewidth=1.8,
          label=r"30-day mean  ($l = 80\ \mathrm{km}$)")

ax_b.set_ylabel(r"Mesoscale KE  $[\mathrm{J\,m^{-3}}]$")

def smart_date_fmt(x, pos):
    dt = mdates.num2date(x)
    if dt.month == 1:
        return dt.strftime("%b\n%Y")   # Jan gets year on second line
    else:
        return dt.strftime("%b")[0]    # other months → single letter

ax_b.xaxis.set_major_locator(mdates.MonthLocator())
ax_b.xaxis.set_major_formatter(ticker.FuncFormatter(smart_date_fmt))
plt.setp(ax_b.get_xticklabels(), rotation=0, ha="center")  # no rotation needed

ax_b.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))

ax_b.legend(loc="upper right")
ax_b.set_ylim([5,20])
ax_b.set_title('(b)', loc='left', fontweight='bold')

fig.savefig('paper_figs/combined_cascade_and_ke_ring_path.pdf')
