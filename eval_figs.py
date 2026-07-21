import numpy as np
import xarray as xr
from glob import glob
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerPatch
import matplotlib.patches as mpatches
import cmocean
import torch
from physicsnemo.metrics.general.crps import kcrps
from scipy.ndimage import gaussian_filter
from src.metrics import *


def detrend_plane(data):
    """
    Remove a least-squares linear plane (trend in x and y) from each time step
    of an array with shape (T, H, W).
    
    Returns detrended array of same shape.
    """
    T, H, W = data.shape

    # Build coordinate grids, normalised to [-1, 1] for numerical stability
    y = np.linspace(-1, 1, H)
    x = np.linspace(-1, 1, W)
    xx, yy = np.meshgrid(x, y)          # both (H, W)

    # Design matrix: [1, x, y] flattened over spatial dims → (H*W, 3)
    ones = np.ones(H * W)
    A = np.column_stack([ones, xx.ravel(), yy.ravel()])   # (H*W, 3)

    # Reshape data to (T, H*W) and solve for all time steps at once
    d = data.reshape(T, H * W)          # (T, H*W)

    # Least-squares fit: coeffs (3, T)
    coeffs, _, _, _ = np.linalg.lstsq(A, d.T, rcond=None)   # (3, T)

    # Reconstruct plane for each time step and subtract
    plane = (A @ coeffs).T              # (T, H*W)
    detrended = d - plane

    return detrended.reshape(T, H, W)

def has_enough_files(base, run_dir, min_files=5):
    files = glob(os.path.join(base, run_dir, '*.nc'))
    return len(files) >= min_files

def vorticity(u,v, dx, dy):
    return np.gradient(v)[1]/dx - np.gradient(u)[0]/dy

def vorticity_ssh(eta, dx, dy, f, g = 9.81):
    grad_eta = np.gradient(eta)
    return (g/f) * (np.gradient(grad_eta[0])[0]/dy**2 + np.gradient(grad_eta[1])[1]/dx**2)

base_dir     = 'real_world_ensemble_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'
base_dir_ssh = 'real_world_ensemble_preds_drop_center_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'

run_dirs     = [r for r in os.listdir(base_dir)     if 'ose_preds_arc' in r[:20] and has_enough_files(base_dir,     r)]
run_dirs_ssh = [r for r in os.listdir(base_dir_ssh) if 'ose_preds_arc' in r[:20] and has_enough_files(base_dir_ssh, r)]

n_regions     = len(run_dirs)
n_regions_ssh = len(run_dirs_ssh)

device = torch.device('cpu')
crop = 10
H, W = 256 - 2 * crop, 256 - 2 * crop
n_members = 10
n_times = 5
N_PATCHES = 20  # number of patches to use per variable

# --- helpers ---

def sl(da, **isel_kwargs):
    return da.isel(i=slice(crop, -crop), j=slice(crop, -crop), **isel_kwargs)

def make_withheld_mask(obs_l3_da, total_obs_l3_da):
    assimilated = ~np.isnan(sl(obs_l3_da, member=0).values)
    total = sl(total_obs_l3_da, member=0).values != 0
    withheld = total & ~assimilated
    return np.where(withheld, 1.0, np.nan)  # (n_times, H, W)

def compute_metrics_realworld(pred, obs_withheld, obsl4, mask):
    """
    pred         : (n_stable_members, n_times, H, W)
    obs_withheld : (n_times, H, W)
    obsl4        : (n_times, H, W)
    mask         : (n_times, H, W) — 1.0 where withheld, NaN elsewhere
    """
    pred_m    = pred * mask[np.newaxis]
    pred_mean = pred.mean(0) * mask
    obsl4_m   = obsl4 * mask

    crps_field = kcrps(
        torch.from_numpy(pred).to(device),
        torch.from_numpy(obs_withheld).to(device),
        biased=False).cpu().numpy() * mask

    return dict(
        crps         = crps_field,
        sq_err       = (pred_m    - obs_withheld) ** 2,
        sq_err_mean  = (pred_mean - obs_withheld) ** 2,
        ae           = np.abs(pred_m    - obs_withheld),
        ae_mean      = np.abs(pred_mean - obs_withheld),
        obsl4_sq_err = (obsl4_m   - obs_withheld) ** 2,
        obsl4_ae     = np.abs(obsl4_m   - obs_withheld),
    )

def is_stable(ds_member):
    return float(ds_member['Pred_U_subinertial'].std().values) < 2.0

# --- variable config, now including per-variable base_dir and run_dirs ---

VARIABLES = {
    'ssh': dict(
        base_dir      = base_dir_ssh,
        run_dirs      = run_dirs_ssh,
        pred_key      = 'Pred_Eta_subinertial',
        obs_key       = 'ObsL3_Eta_subinertial',
        total_obs_key = 'TotalObsL3_Eta_subinertial',
        obsl4_key     = 'SourceObsL4_Eta_subinertial',
    ),
    'sst': dict(
        base_dir      = base_dir,
        run_dirs      = run_dirs,
        pred_key      = 'Pred_Theta',
        obs_key       = 'ObsL3_Theta',
        total_obs_key = 'TotalObsL3_Theta',
        obsl4_key     = 'SourceObsL4_Theta',
    ),
}

METRIC_KEYS    = ['crps', 'sq_err', 'sq_err_mean', 'ae', 'ae_mean', 'obsl4_sq_err', 'obsl4_ae']
MEMBER_METRICS = {'sq_err', 'ae'}

# --- main loop — per variable ---

summary_real = {}

for var_name, cfg in VARIABLES.items():
    print(f"\n=== {var_name.upper()} ===")

    run_dirs_var = cfg['run_dirs']
    base_dir_var = cfg['base_dir']
    n_runs = 0  # will count accepted patches

    # pre-allocate for N_PATCHES (upper bound); trim after
    results = {
        k: np.full((N_PATCHES, n_members, n_times, H, W), np.nan)
           if k in MEMBER_METRICS
           else np.full((N_PATCHES, n_times, H, W), np.nan)
        for k in METRIC_KEYS
    }

    for run_dir in run_dirs_var:
        if n_runs >= N_PATCHES:
            break

        print(f"  {run_dir}")
        path = os.path.join(base_dir_var, run_dir)
        files = sorted(glob(os.path.join(path, '*.nc')))
        ds = xr.open_mfdataset(files, concat_dim='member', combine='nested')

        # stability check
        stable_mask = [is_stable(ds.isel(member=m)) for m in range(n_members)]
        stable_idxs = [m for m, ok in enumerate(stable_mask) if ok]
        n_stable = len(stable_idxs)
        print(f"    stable members: {n_stable}/{n_members} {stable_idxs}")

        if n_stable < 5:
            print(f"    WARNING: too few stable members, skipping.")
            continue

        obs_l3_da       = ds[cfg['obs_key']]
        total_obs_l3_da = ds[cfg['total_obs_key']]

        mask         = make_withheld_mask(obs_l3_da, total_obs_l3_da)
        obs_withheld = sl(total_obs_l3_da, member=0).values * mask
        obsl4        = sl(ds[cfg['obsl4_key']], member=0).values

        pred_all    = sl(ds[cfg['pred_key']]).values
        pred_stable = pred_all[stable_idxs]

        n_withheld = np.sum(~np.isnan(mask))
        print(f"    withheld obs locations: {n_withheld}")

        if n_withheld == 0:
            print(f"    WARNING: no withheld obs, skipping.")
            continue

        metrics = compute_metrics_realworld(pred_stable, obs_withheld, obsl4, mask)

        run_idx = n_runs
        for k, v in metrics.items():
            if k in MEMBER_METRICS:
                results[k][run_idx, :n_stable] = v
            else:
                results[k][run_idx] = v

        n_runs += 1

    print(f"  accepted patches: {n_runs}")

    # --- aggregate ---
    summary_real[var_name] = {}
    for k, arr in results.items():
        arr = arr[:n_runs]  # trim to accepted patches only
        if 'sq_err' in k:
            summary_real[var_name][k.replace('sq_err', 'rmse')] = np.sqrt(np.nanmean(arr))
        else:
            summary_real[var_name][k] = np.nanmean(arr)


base_dir_llc = 'osse_cascade_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'
run_dirs_llc = [r for r in os.listdir(base_dir_llc) if 'osse_preds_arc' in r[:21]]

path_llc = os.path.join(base_dir_llc, run_dirs_llc[0])
ds = xr.open_dataset(os.path.join(path_llc, 'osse_pred_ens000.nc'))
ssh_true = ds['True_Eta_subinertial'].values
dx = float(ds['dxF'].mean().values)
dy = float(ds['dyF'].mean().values)
_, _, k_tmp, spec_tmp = scalar_spectrum(detrend_plane(ssh_true), dx, dy)
kr, _ = azimuthal_1d_spectrum(k_tmp, spec_tmp)
n_kr = len(kr)

spectra_accum = {
    'KE':  {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
    'SSH': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
    'SST': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
    'SSS': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
}
n_accepted = 0

def scalar_psdr(field):
    _, _, k, spec = scalar_spectrum(detrend_plane(field), dx, dy)
    _, psdr = azimuthal_1d_spectrum(k, spec)
    return psdr

def ke_psdr(u, v):
    _, _, k, spec = KE_spectrum(detrend_plane(u), detrend_plane(v), dx, dy)
    _, psdr = azimuthal_1d_spectrum(k, spec)
    return psdr

# ── Loop ─────────────────────────────────────────────────────────────────────
for run_idx in range(20):
    print(run_idx)
    path = os.path.join(base_dir_ssh, run_dirs_ssh[run_idx])
    files = sorted(glob(path + '/*.nc'))
    ds = xr.open_mfdataset(files, concat_dim='member', combine='nested')
    dx = float(ds['dxF'].mean().values)
    dy = float(ds['dyF'].mean().values)

    # stability filter
    stable_idxs = [m for m in range(n_members) if is_stable(ds.isel(member=m))]
    n_stable = len(stable_idxs)
    print(f"  stable members: {n_stable}/{n_members} {stable_idxs}")

    if n_stable < 5:
        print(f"  WARNING: too few stable members, skipping.")
        continue

    path_llc = os.path.join(base_dir_llc, run_dirs_llc[run_idx])
    ds_llc = xr.open_dataset(os.path.join(path_llc, 'osse_pred_ens000.nc'))

    u_true = ds_llc['True_U_subinertial'].values
    v_true = ds_llc['True_V_subinertial'].values

    u_pred_all  = ds['Pred_U_subinertial'].values   # (n_members, ...)
    v_pred_all  = ds['Pred_V_subinertial'].values
    u_pred      = u_pred_all[stable_idxs[0]]        # single stable member for member spectrum
    v_pred      = v_pred_all[stable_idxs[0]]
    u_pred_mean = u_pred_all[stable_idxs].mean(0)   # mean over stable members only
    v_pred_mean = v_pred_all[stable_idxs].mean(0)

    u_obsl4 = ds['SourceObsL4_U_subinertial'].isel(member=0).values
    v_obsl4 = ds['SourceObsL4_V_subinertial'].isel(member=0).values

    ssh_pred_all  = ds['Pred_Eta_subinertial'].values
    ssh_true      = ds_llc['True_Eta_subinertial'].values
    ssh_pred      = ssh_pred_all[stable_idxs[0]]
    ssh_pred_mean = ssh_pred_all[stable_idxs].mean(0)
    ssh_obsl4     = ds['SourceObsL4_Eta_subinertial'].isel(member=0).values

    sst_pred_all  = ds['Pred_Theta'].values
    sst_true      = ds_llc['True_Theta'].values
    sst_pred      = sst_pred_all[stable_idxs[0]]
    sst_pred_mean = sst_pred_all[stable_idxs].mean(0)
    sst_obsl4     = ds['SourceObsL4_Theta'].isel(member=0).values

    sss_pred_all  = ds['Pred_Salt'].values
    sss_true      = ds_llc['True_Salt'].values
    sss_pred      = sss_pred_all[stable_idxs[0]]
    sss_pred_mean = sss_pred_all[stable_idxs].mean(0)
    sss_obsl4     = ds['SourceObsL4_Salt'].isel(member=0).values

    spectra_accum['KE']['true']      += ke_psdr(u_true, v_true)
    spectra_accum['KE']['pred']      += ke_psdr(u_pred, v_pred)
    spectra_accum['KE']['pred_mean'] += ke_psdr(u_pred_mean, v_pred_mean)
    spectra_accum['KE']['obs']       += ke_psdr(u_obsl4, v_obsl4)

    for var, true, pred, pred_mean, obs in [
        ('SSH', ssh_true, ssh_pred, ssh_pred_mean, ssh_obsl4),
        ('SST', sst_true, sst_pred, sst_pred_mean, sst_obsl4),
        ('SSS', sss_true, sss_pred, sss_pred_mean, sss_obsl4),
    ]:
        spectra_accum[var]['true']      += scalar_psdr(true)
        spectra_accum[var]['pred']      += scalar_psdr(pred)
        spectra_accum[var]['pred_mean'] += scalar_psdr(pred_mean)
        spectra_accum[var]['obs']       += scalar_psdr(obs)

    n_accepted += 1

print(f"Accepted patches: {n_accepted}/20")

# ── Average ───────────────────────────────────────────────────────────────────
spectra_real = {
    var: {
        'truth':  accum['true']      / n_accepted,
        'member': accum['pred']      / n_accepted,
        'mean':   accum['pred_mean'] / n_accepted,
        'obs':    accum['obs']       / n_accepted,
        'ylabel': {
            'KE':  r'KE PSD (m$^2$ s$^{-2}$ / cpkm)',
            'SSH': r'SSH PSD (m$^2$ / cpkm)',
            'SST': r'SST PSD (°C$^2$ / cpkm)',
            'SSS': r'SSS PSD (psu$^2$ / cpkm)',
        }[var],
    }
    for var, accum in spectra_accum.items()
}

# ── Pull scores from summary ───────────────────────────────────────────────────
ssh_obsl4_mae   = summary_real['ssh']['obsl4_ae']
ssh_pred_mean_mae = summary_real['ssh']['ae_mean']
ssh_pred_crps   = summary_real['ssh']['crps']

sst_obsl4_mae   = summary_real['sst']['obsl4_ae']
sst_pred_mean_mae = summary_real['sst']['ae_mean']
sst_pred_crps   = summary_real['sst']['crps']

# ── Pull spectra ───────────────────────────────────────────────────────────────
n_runs_spec = 20  # number of patches used in spectra accumulation

ssh_psdr_llc4320  = spectra_real['SSH']['truth']
ssh_psdr_pred     = spectra_real['SSH']['member']
ssh_psdr_pred_mean= spectra_real['SSH']['mean']
ssh_psdr_obsl4    = spectra_real['SSH']['obs']

sst_psdr_llc4320  = spectra_real['SST']['truth']
sst_psdr_pred     = spectra_real['SST']['member']
sst_psdr_pred_mean= spectra_real['SST']['mean']
sst_psdr_obsl4    = spectra_real['SST']['obs']

sss_psdr_llc4320  = spectra_real['SSS']['truth']
sss_psdr_pred     = spectra_real['SSS']['member']
sss_psdr_pred_mean= spectra_real['SSS']['mean']
sss_psdr_obsl4    = spectra_real['SSS']['obs']

ke_psdr_llc4320   = spectra_real['KE']['truth']
ke_psdr_pred      = spectra_real['KE']['member']
ke_psdr_pred_mean = spectra_real['KE']['mean']
ke_psdr_obsl4     = spectra_real['KE']['obs']

# ── Colors ────────────────────────────────────────────────────────────────────
c_truth  = '#2C2C2C'
c_member = '#C44E52'
c_mean   = '#C44E52'
c_obs    = '#4C72B0'
c_det    = '#4C72B0'
c_ens    = '#C44E52'

wn = 1e3 * kr / (2 * np.pi)

# ── Spectra ───────────────────────────────────────────────────────────────────
spectra_plot = {
    'SSH': {
        'truth':  ssh_psdr_llc4320,
        'member': ssh_psdr_pred,
        'mean':   ssh_psdr_pred_mean,
        'obs':    ssh_psdr_obsl4,
        'ylabel': r'SSH PSD (m$^2$ / cpkm)',
    },
    'SST': {
        'truth':  sst_psdr_llc4320,
        'member': sst_psdr_pred,
        'mean':   sst_psdr_pred_mean,
        'obs':    sst_psdr_obsl4,
        'ylabel': r'SST PSD (°C$^2$ / cpkm)',
    },
    'SSS': {
        'truth':  sss_psdr_llc4320,
        'member': sss_psdr_pred,
        'mean':   sss_psdr_pred_mean,
        'obs':    sss_psdr_obsl4,
        'ylabel': r'SSS PSD (psu$^2$ / cpkm)',
    },
    'KE': {
        'truth':  ke_psdr_llc4320,
        'member': ke_psdr_pred,
        'mean':   ke_psdr_pred_mean,
        'obs':    ke_psdr_obsl4,
        'ylabel': r'KE PSD (m$^2$ s$^{-2}$ / cpkm)',
    },
}

# ── Scores — SSH and SST only ──────────────────────────────────────────────────
scores = {
    'SSH': {'det_mae': ssh_obsl4_mae,   'ens_mae': ssh_pred_mean_mae,   'ens_crps': ssh_pred_crps},
    'SST': {'det_mae': sst_obsl4_mae,   'ens_mae': sst_pred_mean_mae,   'ens_crps': sst_pred_crps},
}
score_units = {'SSH': 'm', 'SST': '°C'}


#### OSSE METRICS ####

base_dir = 'osse_ensemble_preds_seviri_sst_196steps_5corr_tau0.2_gamma0.05_fixed_swot_single_patch'
run_dirs = os.listdir(base_dir)
run_dirs = [r for r in run_dirs if 'osse_preds_arc' in r]
run_dirs_ablation = [r for r in run_dirs if 'eta_subinertial' in r]
run_dirs = [r for r in run_dirs if 'eta_subinertial' not in r]
n_regions = len(run_dirs)

# ── Pre-allocate ──────────────────────────────────────────────────────────────
# Run a dummy spectrum once to get the length of kr
path = os.path.join(base_dir, run_dirs[0])
files = sorted(glob(path+ '/*.nc'))[:n_members]
if len(files) == n_members:
    ds = xr.open_mfdataset(files, concat_dim='member',combine='nested')
ssh_true = ds['True_Eta_subinertial'].values
_,_, k_tmp, spec_tmp = scalar_spectrum(detrend_plane(ssh_true[0]), dx, dy)
kr, _ = azimuthal_1d_spectrum(k_tmp, spec_tmp)
n_kr = len(kr)

spectra_accum = {
    'KE':  {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': None},
    'SSH': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
    'SST': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
    'SSS': {'true': np.zeros(n_kr), 'pred': np.zeros(n_kr), 'pred_mean': np.zeros(n_kr), 'obs': np.zeros(n_kr)},
}

def scalar_psdr(field):
    _, _, k, spec = scalar_spectrum(detrend_plane(field), dx, dy)
    _, psdr = azimuthal_1d_spectrum(k, spec)
    return psdr

def ke_psdr(u, v):
    _, _, k, spec = KE_spectrum(detrend_plane(u), detrend_plane(v), dx, dy)
    _, psdr = azimuthal_1d_spectrum(k, spec)
    return psdr

counter = 0


# ── Loop ─────────────────────────────────────────────────────────────────────
for run_idx, run_dir in enumerate(run_dirs):
    print(run_dir)
    path = os.path.join(base_dir, run_dir)
    files = sorted(glob(path+ '/*.nc'))[:n_members]
    if len(files) == n_members:
        counter += 1
        ds = xr.open_mfdataset(files, concat_dim='member',combine='nested')
        dx = float(ds['dxF'].mean().values)
        dy = float(ds['dyF'].mean().values)
    
        u_true = ds['True_U_subinertial'].values
        v_true = ds['True_V_subinertial'].values
    
        u_pred = ds['Pred_U_subinertial'].values
        v_pred = ds['Pred_V_subinertial'].values
    
        u_pred_mean = ds['True_U_subinertial'].mean('member').values
        v_pred_mean = ds['True_V_subinertial'].mean('member').values
    
        ssh_true = ds['True_Eta_subinertial'].values
        ssh_pred = ds['Pred_Eta_subinertial'].values
        ssh_pred_mean = ds['Pred_Eta_subinertial'].mean('member').values
        ssh_obsl4 = ds['ObsL4_Eta_subinertial'].isel(member=0).values
    
        sst_true = ds['True_Theta'].values
        sst_pred = ds['Pred_Theta'].values
        sst_pred_mean = ds['Pred_Theta'].mean('member').values
        sst_obsl4 = ds['ObsL4_Theta'].isel(member=0).values
    
        sss_true = ds['True_Salt'].values
        sss_pred = ds['Pred_Salt'].values
        sss_pred_mean = ds['Pred_Salt'].mean('member').values
        sss_obsl4 = ds['ObsL4_Salt'].isel(member=0).values
        
        spectra_accum['KE']['true']      += ke_psdr(u_true[0], v_true[0])
        spectra_accum['KE']['pred']      += ke_psdr(u_pred[0], v_pred[0])
        spectra_accum['KE']['pred_mean'] += ke_psdr(u_pred_mean, v_pred_mean)
    
        for var, true, pred, pred_mean, obs in [
            ('SSH', ssh_true[0], ssh_pred[0], ssh_pred_mean, ssh_obsl4),
            ('SST', sst_true[0], sst_pred[0], sst_pred_mean, sst_obsl4),
            ('SSS', sss_true[0], sss_pred[0], sss_pred_mean, sss_obsl4),
        ]:
            spectra_accum[var]['true']      += scalar_psdr(true)
            spectra_accum[var]['pred']      += scalar_psdr(pred)
            spectra_accum[var]['pred_mean'] += scalar_psdr(pred_mean)
            spectra_accum[var]['obs']       += scalar_psdr(obs)

# ── Average ───────────────────────────────────────────────────────────────────
spectra_osse = {
    var: {
        'truth':  accum['true']      / counter,
        'member': accum['pred']      / counter,
        'mean':   accum['pred_mean'] / counter,
        'obs':    accum['obs'] / n_runs if accum['obs'] is not None else None,
        'ylabel': {
            'KE':  r'KE PSD (m$^2$ s$^{-2}$ / cpkm)',
            'SSH': r'SSH PSD (m$^2$ / cpkm)',
            'SST': r'SST PSD (°C$^2$ / cpkm)',
            'SSS': r'SSS PSD (psu$^2$ / cpkm)',
        }[var],
    }
    for var, accum in spectra_accum.items()
}

device = torch.device('cpu')
crop = 10
H, W = 256 - 2 * crop, 256 - 2 * crop
n_runs = len(run_dirs)


# --- helpers ---

def sl(da, **isel_kwargs):
    return da.isel(i=slice(crop, -crop), j=slice(crop, -crop), **isel_kwargs)

def make_mask(obs_l3_da):
    mask = sl(obs_l3_da, member=0).values.copy()
    mask = np.where(np.isnan(mask), 1.0, np.nan)
    return mask

def compute_metrics(pred, true, obsl4, mask=None):
    """
    All inputs:
      pred   : (n_members, n_times, H, W)
      true   : (n_times, H, W)
      obsl4  : (n_times, H, W)
      mask   : (n_times, H, W) or None  -- 1 where unobserved, NaN where observed
    Returns dict of full (n_times, H, W) arrays, unreduced.
    rmse fields store squared error (sqrt applied after aggregation across runs).
    """
    m = mask if mask is not None else np.ones_like(true)

    pred_m    = pred * m[np.newaxis]
    pred_mean = pred.mean(0) * m
    obsl4_m   = obsl4 * m

    crps_field = kcrps(
        torch.from_numpy(pred).to(device),
        torch.from_numpy(true).to(device),
        biased=False).cpu().numpy() * m

    return dict(
        crps       = crps_field,
        sq_err     = (pred_m    - true) ** 2,
        sq_err_mean= (pred_mean - true) ** 2,
        ae         = np.abs(pred_m    - true),
        ae_mean    = np.abs(pred_mean - true),
        obsl4_sq_err = (obsl4_m - true) ** 2,
        obsl4_ae     = np.abs(obsl4_m  - true),
    )

# --- variable config ---

VARIABLES = {
    'ssh': dict(
        pred_key  = 'Pred_Eta_subinertial',
        true_key  = 'True_Eta_subinertial',
        obs_key   = 'ObsL4_Eta_subinertial',
        mask_key  = 'ObsL3_Eta_subinertial',
        is_vort   = False,
    ),
    'sst': dict(
        pred_key  = 'Pred_Theta',
        true_key  = 'True_Theta',
        obs_key   = 'ObsL4_Theta',
        mask_key  = 'ObsL3_Theta',
        is_vort   = False,
    ),
    'sss': dict(
        pred_key  = 'Pred_Salt',
        true_key  = 'True_Salt',
        obs_key   = 'ObsL4_Salt',
        mask_key  = 'ObsL3_Salt',
        is_vort   = False,
    ),
    'vort': dict(
        pred_key  = ('Pred_U_subinertial', 'Pred_V_subinertial'),
        true_key  = ('True_U_subinertial', 'True_V_subinertial'),
        obs_key   = 'ObsL4_Eta_subinertial',
        mask_key  = None,
        is_vort   = True,
        obs_sigma = (0, 0, 0),
    ),
}

METRIC_KEYS = ['crps', 'sq_err', 'sq_err_mean', 'ae', 'ae_mean', 'obsl4_sq_err', 'obsl4_ae']
MEMBER_METRICS = {'sq_err', 'ae'}  # computed over ensemble members before reduction

results = {
    var: {
        k: np.full((n_runs, n_members, n_times, H, W), np.nan)
           if k in MEMBER_METRICS
           else np.full((n_runs, n_times, H, W), np.nan)
        for k in METRIC_KEYS
    }
    for var in VARIABLES
}

# --- main loop ---

for run_idx, run_dir in enumerate(run_dirs):
    print(run_dir)
    path = os.path.join(base_dir, run_dir)
    files = sorted(glob(path+ '/*.nc'))[:n_members]
    if len(files) == n_members:
        ds = xr.open_mfdataset(files, concat_dim='member',combine='nested')
        dx = float(ds['dxF'].mean().values)
        dy = float(ds['dyF'].mean().values)
        g = 9.81
        lat0 = float(ds['YC'].mean().values)
        om = 2 * np.pi / 86461
        f = 2 * om * np.sin(np.deg2rad(lat0))
    
        for var_name, cfg in VARIABLES.items():
            if cfg['is_vort']:
                u_key, v_key   = cfg['pred_key']
                tu_key, tv_key = cfg['true_key']
    
                true  = vorticity(
                    sl(ds[tu_key], member=0).values,
                    sl(ds[tv_key], member=0).values, dx, dy)
    
                pred  = vorticity(
                    sl(ds[u_key]).values,
                    sl(ds[v_key]).values, dx, dy)
    
                obsl4 = vorticity_ssh(
                    gaussian_filter(sl(ds[cfg['obs_key']], member=0).values,
                                    sigma=cfg['obs_sigma']),
                    dx, dy, f)
    
                mask = None
    
            else:
                true  = sl(ds[cfg['true_key']], member=0).values
                pred  = sl(ds[cfg['pred_key']]).values
                obsl4 = sl(ds[cfg['obs_key']], member=0).values
                mask  = make_mask(ds[cfg['mask_key']]) if cfg['mask_key'] else None
    
            metrics = compute_metrics(pred, true, obsl4, mask=mask)
    
            for k, v in metrics.items():
                results[var_name][k][run_idx] = v

# --- aggregate across all runs, times, and space ---

summary_osse = {}
for var, metrics_dict in results.items():
    summary_osse[var] = {}
    for k, arr in metrics_dict.items():       # arr: (n_runs, n_times, H, W)
        if 'sq_err' in k:
            summary_osse[var][k.replace('sq_err', 'rmse')] = np.sqrt(np.nanmean(arr))
        else:
            summary_osse[var][k] = np.nanmean(arr)

# ── Pull scores from summary ───────────────────────────────────────────────────
osse_ssh_obsl4_mae   = summary_osse['ssh']['obsl4_ae']
osse_ssh_pred_mean_mae = summary_osse['ssh']['ae_mean']
osse_ssh_pred_crps   = summary_osse['ssh']['crps']

osse_sst_obsl4_mae   = summary_osse['sst']['obsl4_ae']
osse_sst_pred_mean_mae = summary_osse['sst']['ae_mean']
osse_sst_pred_crps   = summary_osse['sst']['crps']

osse_sss_obsl4_mae   = summary_osse['sss']['obsl4_ae']
osse_sss_pred_mean_mae = summary_osse['sss']['ae_mean']
osse_sss_pred_crps   = summary_osse['sss']['crps']

osse_vort_obsl4_mae   = summary_osse['vort']['obsl4_ae'] / np.abs(f)
osse_vort_pred_mean_mae = summary_osse['vort']['ae_mean'] / np.abs(f)
osse_vort_pred_crps   = summary_osse['vort']['crps'] / np.abs(f)

osse_ssh_psdr_llc4320  = spectra_osse['SSH']['truth']
osse_ssh_psdr_pred     = spectra_osse['SSH']['member']
osse_ssh_psdr_pred_mean= spectra_osse['SSH']['mean']
osse_ssh_psdr_obsl4    = spectra_osse['SSH']['obs']

osse_sst_psdr_llc4320  = spectra_osse['SST']['truth']
osse_sst_psdr_pred     = spectra_osse['SST']['member']
osse_sst_psdr_pred_mean= spectra_osse['SST']['mean']
osse_sst_psdr_obsl4    = spectra_osse['SST']['obs']

osse_sss_psdr_llc4320  = spectra_osse['SSS']['truth']
osse_sss_psdr_pred     = spectra_osse['SSS']['member']
osse_sss_psdr_pred_mean= spectra_osse['SSS']['mean']
osse_sss_psdr_obsl4    = spectra_osse['SSS']['obs']

osse_ke_psdr_llc4320   = spectra_osse['KE']['truth']
osse_ke_psdr_pred      = spectra_osse['KE']['member']
osse_ke_psdr_pred_mean = spectra_osse['KE']['mean']
osse_ke_psdr_obsl4     = spectra_osse['KE']['obs']


kr_osse = kr
kr_real = kr
f_osse = f


# ── Colors ────────────────────────────────────────────────────────────────────
c_truth  = '#2C2C2C'
c_member = '#C44E52'
c_mean   = '#C44E52'
c_obs    = '#4C72B0'
 
# ── Wavenumber axes (cycles per km) — computed separately per dataset ─────────
wn_real = 1e3 * kr_real / (2 * np.pi)
wn_osse = 1e3 * kr_osse / (2 * np.pi)
 
spec_vars = ['SSH', 'SST', 'SSS', 'KE']
row_specs = [
    ('Real-World', wn_real, spectra_real),
    ('OSSE',       wn_osse, spectra_osse),
]
 
# ══════════════════════════════════════════════════════════════════════════════
# Layout: 2 rows (Real-World / OSSE) x 4 cols (SSH, SST, SSS, KE)
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 8))
 
gs = gridspec.GridSpec(
    2, 4,
    figure=fig,
    left=0.07, right=0.98,
    top=0.90,  bottom=0.08,
    wspace=0.32, hspace=0.42,
)
 
axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)])
 
panel_labels = iter(['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)'])
 
for row_idx, (row_label, wn, spectra_dict) in enumerate(row_specs):
    for col_idx, var in enumerate(spec_vars):
        ax = axes[row_idx, col_idx]
        s = spectra_dict[var]
 
        if s['obs'] is not None:
            ax.loglog(wn, s['obs'], color=c_obs, lw=1.2, ls='-.',
                      alpha=0.9, label='Coarse L4 obs', zorder=2)
 
        ax.loglog(wn, s['member'], color=c_member, lw=1.2, ls='--',
                  alpha=0.85, label='GenLLC (member)', zorder=3)
        ax.loglog(wn, s['mean'],   color=c_mean,   lw=1.2, ls=':',
                  alpha=0.85, label='GenLLC (mean)', zorder=3)
        ax.loglog(wn, s['truth'],  color=c_truth,  lw=1.4,
                  alpha=0.9, label='Truth (LLC4320)', zorder=4)
 
        ax.set_title(var, fontsize=10, fontweight='bold', pad=4)
        ax.set_xlabel('Wavenumber (cpkm)', fontsize=8.5)
        ax.set_ylabel(s['ylabel'], fontsize=8)
        ax.tick_params(labelsize=8, width=0.5, length=3)
        ax.grid(True, which='major', linewidth=0.3, color='0.88', zorder=0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
 
        ax.text(-0.18, 1.08, next(panel_labels), transform=ax.transAxes,
                 fontsize=14, fontweight='bold')
 
    # bold row label to the left of each row
    row_ax = axes[row_idx, 0]
    pos = row_ax.get_position()
    fig.text(0.015, (pos.y0 + pos.y1) / 2, row_label,
              fontsize=13, fontweight='bold', va='center', ha='left',
              rotation=90, color='0.15')
 
axes[0, 0].legend(
    fontsize=7.5,
    frameon=True, framealpha=0.9, edgecolor='0.85',
    borderpad=0.8, labelspacing=0.5,
    handlelength=2.2,
    loc='lower left',
)
 
fig.savefig('paper_figs/spectra_realworld_vs_osse_combined.png', dpi=300, bbox_inches='tight')


plt.close('all')

# ── Colors ────────────────────────────────────────────────────────────────────
c_det = '#4C72B0'
c_ens = '#C44E52'
 
# ── Score data ────────────────────────────────────────────────────────────────
# Real-world only has SSH/SST scores available (no ground truth for SSS or
# a vorticity-consistent field in the real-world pipeline).
scores_real = {
    'SSH': {'det_mae': summary_real['ssh']['obsl4_ae'],
            'ens_mae': summary_real['ssh']['ae_mean'],
            'ens_crps': summary_real['ssh']['crps']},
    'SST': {'det_mae': summary_real['sst']['obsl4_ae'],
            'ens_mae': summary_real['sst']['ae_mean'],
            'ens_crps': summary_real['sst']['crps']},
}
score_units_real = {'SSH': 'm', 'SST': '°C'}
 
scores_osse = {
    'SSH': {'det_mae': summary_osse['ssh']['obsl4_ae'],
            'ens_mae': summary_osse['ssh']['ae_mean'],
            'ens_crps': summary_osse['ssh']['crps']},
    'SST': {'det_mae': summary_osse['sst']['obsl4_ae'],
            'ens_mae': summary_osse['sst']['ae_mean'],
            'ens_crps': summary_osse['sst']['crps']},
    'SSS': {'det_mae': summary_osse['sss']['obsl4_ae'],
            'ens_mae': summary_osse['sss']['ae_mean'],
            'ens_crps': summary_osse['sss']['crps']},
    'Vorticity': {'det_mae':  summary_osse['vort']['obsl4_ae']  / np.abs(f_osse),
                  'ens_mae':  summary_osse['vort']['ae_mean']   / np.abs(f_osse),
                  'ens_crps': summary_osse['vort']['crps']      / np.abs(f_osse)},
}
score_units_osse = {'SSH': 'm', 'SST': '°C', 'SSS': 'psu', 'Vorticity': 'Ro'}
 
real_vars = ['SSH', 'SST']
osse_vars = ['SSH', 'SST', 'SSS', 'Vorticity']
 
# ── Bar geometry ──────────────────────────────────────────────────────────────
gap   = 0.10
bar_w = 0.24
x_det  = 0.0
x_emae = x_det  + bar_w + gap
x_crps = x_emae + bar_w
 
# ── Custom legend handler for hatched CRPS patch ─────────────────────────────
class HandlerHatchedPatch(HandlerPatch):
    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        p1 = mpatches.FancyBboxPatch(
            (-xdescent, -ydescent), width, height,
            boxstyle='square,pad=0',
            facecolor=orig_handle.get_facecolor(),
            edgecolor='none', alpha=0.25, transform=trans)
        p2 = mpatches.FancyBboxPatch(
            (-xdescent, -ydescent), width, height,
            boxstyle='square,pad=0',
            facecolor='none',
            edgecolor=orig_handle.get_edgecolor(),
            hatch='////', transform=trans)
        return [p1, p2]
 
def draw_score_bar(ax, s, units_label):
    ymax = max(s['det_mae'], s['ens_mae'], s['ens_crps'])
 
    ax.bar(x_det,  s['det_mae'],  width=bar_w * 0.88,
           color=c_det, alpha=0.88, zorder=3, linewidth=0.6, edgecolor='white')
    ax.bar(x_emae, s['ens_mae'],  width=bar_w * 0.88,
           color=c_ens, alpha=0.88, zorder=3, linewidth=0.6, edgecolor='white')
    ax.bar(x_crps, s['ens_crps'], width=bar_w * 0.88,
           color=c_ens, alpha=0.25, zorder=3, linewidth=0, edgecolor='none')
    ax.bar(x_crps, s['ens_crps'], width=bar_w * 0.88,
           color='none', zorder=4, linewidth=0.8, edgecolor=c_ens, hatch='////')
    ax.axvspan(x_emae - bar_w * 0.55, x_crps + bar_w * 0.55,
               color=c_ens, alpha=0.06, zorder=0)
 
    for xpos, val in [(x_det,  s['det_mae']),
                      (x_emae, s['ens_mae']),
                      (x_crps, s['ens_crps'])]:
        ax.text(xpos, val + ymax * 0.03, f'{val:.3f}',
                ha='center', va='bottom', fontsize=7, fontweight='bold',
                color=c_det if xpos == x_det else c_ens)
 
    ax.set_ylabel(f'Score ({units_label})', fontsize=8.5)
    ax.set_xticks([x_det, (x_emae + x_crps) / 2])
    ax.set_xticklabels(['Coarse L4\nObs', 'GenLLC'], fontsize=7.5)
    ax.tick_params(axis='x', length=0)
    ax.tick_params(axis='y', labelsize=8, width=0.5, length=3)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, min_n_ticks=3))
    ax.set_xlim(-bar_w, x_crps + bar_w)
    ax.set_ylim(0, ymax * 1.28)
    ax.yaxis.grid(True, linewidth=0.3, color='0.88', zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right', 'bottom']:
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
 
# ══════════════════════════════════════════════════════════════════════════════
# Layout: 2 rows x 4 cols.
#   Row 0 (Real-World): only SSH/SST exist -> centered in cols 1-2
#   Row 1 (OSSE): SSH, SST, SSS, Vorticity across all 4 cols
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 7))
 
gs = gridspec.GridSpec(
    2, 4,
    figure=fig,
    left=0.07, right=0.98,
    top=0.90,  bottom=0.08,
    wspace=0.42, hspace=0.48,
)
 
panel_labels = iter(['(a)', '(b)', '(c)', '(d)', '(e)', '(f)'])
 
# --- Row 0: real-world, centered in cols 1-2 ---
real_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
for ax, var in zip(real_axes, real_vars):
    draw_score_bar(ax, scores_real[var], score_units_real[var])
    ax.set_title(var, fontsize=10, fontweight='bold', pad=4)
    ax.text(-0.28, 1.10, next(panel_labels), transform=ax.transAxes,
             fontsize=14, fontweight='bold')
 
for col in [0, 3]:
    ax_blank = fig.add_subplot(gs[0, col])
    ax_blank.axis('off')
fig.text(0.855, (real_axes[0].get_position().y0 + real_axes[0].get_position().y1) / 2,
          'No ground truth\navailable for\nSSS or Vorticity\nfrom satellites',
          ha='center', va='center', fontsize=11, color='0.6', style='italic')
 
# --- Row 1: OSSE, all 4 cols ---
osse_axes = [fig.add_subplot(gs[1, c]) for c in range(4)]
for ax, var in zip(osse_axes, osse_vars):
    draw_score_bar(ax, scores_osse[var], score_units_osse[var])
    ax.set_title(var, fontsize=10, fontweight='bold', pad=4)
    ax.text(-0.28, 1.10, next(panel_labels), transform=ax.transAxes,
             fontsize=14, fontweight='bold')
 
# ── Row labels ────────────────────────────────────────────────────────────────
pos0 = real_axes[0].get_position()
fig.text(0.015, (pos0.y0 + pos0.y1) / 2, 'Real-World', fontsize=13,
          fontweight='bold', va='center', ha='left', rotation=90, color='0.15')
 
pos1 = osse_axes[0].get_position()
fig.text(0.015, (pos1.y0 + pos1.y1) / 2, 'OSSE', fontsize=13,
          fontweight='bold', va='center', ha='left', rotation=90, color='0.15')
 
# ── Legend ────────────────────────────────────────────────────────────────────
crps_patch = Patch(facecolor=c_ens, edgecolor=c_ens, label='Ensemble CRPS')
legend_elements = [
    Patch(facecolor=c_det, alpha=0.88, label='MAE (Coarse L4)'),
    Patch(facecolor=c_ens, alpha=0.88, label='Ensemble mean MAE'),
    crps_patch,
]
fig.legend(
    handles=legend_elements,
    handler_map={crps_patch: HandlerHatchedPatch()},
    loc='upper left',
    bbox_to_anchor=(0.015, 0.99),
    fontsize=8,
    frameon=True, framealpha=0.9, edgecolor='0.85',
    borderpad=0.8, labelspacing=0.5,
    title='Score type', title_fontsize=8.5,
)
 
fig.savefig('paper_figs/scores_realworld_vs_osse_combined.png', dpi=300, bbox_inches='tight')

plt.close('all')