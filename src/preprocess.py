import xarray as xr
import numpy as np
import pyfftw
from scipy.fft import rfftfreq


# super fast temporal filtering for filtering sub-inertial motions
class FFTWLowpassFilter:
    def __init__(self, shape, dt, f_cutoff, threads=4):
        """
        Pre-plan FFTW transforms for fixed shape and allow dynamic cutoff.
        shape: (nt, ny, nx)
        dt: time step (seconds)
        f_cutoff: initial cutoff frequency (Hz)
        threads: number of FFTW threads
        """
        self.nt, self.ny, self.nx = shape
        self.dt = dt
        self.threads = threads

        # Aligned buffers
        self.a       = pyfftw.empty_aligned((self.nt, self.ny, self.nx), dtype='float64')
        self.fft_out = pyfftw.empty_aligned((self.nt//2+1, self.ny, self.nx), dtype='complex128')
        self.ifft_out= pyfftw.empty_aligned((self.nt, self.ny, self.nx), dtype='float64')

        # Plan the transforms once
        self.fft_obj  = pyfftw.FFTW(self.a,       self.fft_out,
                                    axes=(0,), direction='FFTW_FORWARD',
                                    threads=self.threads, flags=('FFTW_MEASURE',))
        self.ifft_obj = pyfftw.FFTW(self.fft_out, self.ifft_out,
                                    axes=(0,), direction='FFTW_BACKWARD',
                                    threads=self.threads, flags=('FFTW_MEASURE',))

        # Precompute freqs and initial mask
        self.freqs = rfftfreq(self.nt, d=self.dt)
        self.set_cutoff(f_cutoff)

    def set_cutoff(self, f_cutoff):
        """Update cutoff frequency (Hz) without re-planning FFTs."""
        self.f_cutoff = f_cutoff
        self.mask = self.freqs < f_cutoff

    def apply(self, data):
        nt, ny, nx = data.shape
        assert (nt,ny,nx) == (self.nt,self.ny,self.nx)
    
        # Build a fresh copy so nothing ever lingers
        a = np.where(np.isnan(data), 0.0, data).astype('float64')
        fft_out = np.zeros((self.nt//2+1, ny, nx), dtype='complex128')
    
        # Forward FFT
        fftw = pyfftw.FFTW(a, fft_out, axes=(0,), direction='FFTW_FORWARD', threads=self.threads)
        fftw()
        # Mask
        fft_out[~self.mask, :, :] = 0
    
        # Inverse
        ifft_out = np.zeros_like(a)
        ifftw = pyfftw.FFTW(fft_out, ifft_out, axes=(0,), direction='FFTW_BACKWARD', threads=self.threads)
        ifftw()
    
        out = ifft_out #/ self.nt
        # restore NaNs
        invalid = np.isnan(data).any(axis=0)
        out[:, invalid] = np.nan
        return out

# remove 2D surface to take out barotropic tides
def detrend_plane_batch(Z):
    Z = Z.values
    nsamples, ny, nx = Z.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    X = np.c_[x.ravel(), y.ravel(), np.ones(ny * nx)]  # (ny*nx, 3)

    # Precompute pseudoinverse of design matrix
    X_pinv = np.linalg.pinv(X)  # (3, ny*nx)

    # Reshape Z for batch operation: (nsamples, ny*nx)
    Z_flat = Z.reshape(nsamples, -1)

    # Fit coefficients: (nsamples, 3)
    coeffs = Z_flat @ X_pinv.T

    # Evaluate plane and subtract
    plane = coeffs @ X.T  # (nsamples, ny*nx)

    return (Z_flat - plane).reshape(nsamples, ny, nx)

def preprocess_patch(t,i,j,fftw_filter,ds_surf,ds_uv, ds_fluxes, ds_SI, size = 256, t_size = 5*24, time_window = 12):
    ds_plot = ds_surf.isel(k=0,
                           i=slice(i,i+size),
                           j=slice(j,j+size),
                           i_g=slice(i,i+size),
                           j_g=slice(j,j+size),
                           time=slice(t-t_size,t+2*t_size)
                          ).load()
    ds_plot_fluxes = ds_fluxes.isel(i=slice(i,i+size),
                           j=slice(j,j+size),
                           time=slice(t-t_size,t+2*t_size)
                          ).load()
    ds_plot_SI = ds_SI.isel(i=slice(i,i+size),
                           j=slice(j,j+size),
                           time=slice(t-t_size,t+2*t_size)
                          ).load()
    ds_plot_uv = ds_uv.isel(k=0,
                           i=slice(i,i+size),
                           j=slice(j,j+size),
                           i_g=slice(i,i+size),
                           j_g=slice(j,j+size),
                           time=slice(t-t_size,t+2*t_size)
                          ).load()
    
    ds_plot['Eta'] = (['time','j','i'],detrend_plane_batch(ds_plot['Eta'])) # remove BT tides
    ds_plot_uv['U'] = (['time','j','i_g'],detrend_plane_batch(ds_plot_uv['U'])) # remove BT tides
    ds_plot_uv['V'] = (['time','j_g','i'],detrend_plane_batch(ds_plot_uv['V'])) # remove BT tides

    # calculate inertial frequency
    g = 9.81
    om = 2 * np.pi/86461
    f = float(2 * om * np.sin(np.deg2rad(ds_plot['YC'].mean())))

    # low-pass filter SSH, u, v at 1.1f
    f_cutoff = np.abs(f) / 1.1 / (2*np.pi)  # Hz
    fftw_filter.set_cutoff(f_cutoff)    
    eta_f = fftw_filter.apply(ds_plot['Eta'].values)
    u_f = fftw_filter.apply(ds_plot_uv['U'].values)
    v_f = fftw_filter.apply(ds_plot_uv['V'].values)
    ds_plot['Eta_subinertial'] = (ds_plot['Eta'].dims, eta_f)
    ds_plot['U_subinertial'] = (ds_plot['Eta'].dims, u_f)
    ds_plot['V_subinertial'] = (ds_plot['Eta'].dims, v_f)
    ds_plot['U'] = (ds_plot['Eta'].dims, ds_plot_uv['U'].values)
    ds_plot['V'] = (ds_plot['Eta'].dims, ds_plot_uv['V'].values)
    ds_plot['oceTAUX'] = (ds_plot['Eta'].dims, ds_plot['oceTAUX'].values)
    ds_plot['oceTAUY'] = (ds_plot['Eta'].dims, ds_plot['oceTAUY'].values)
    ds_plot['oceQsw'] = (ds_plot['Eta'].dims, ds_plot_fluxes['oceQsw'].values)
    ds_plot['oceFWflx'] = (ds_plot['Eta'].dims, ds_plot_fluxes['oceFWflx'].values)
    ds_plot['SIarea'] = (ds_plot['Eta'].dims, ds_plot_SI['SIarea'].values)
    

    ds_plot = ds_plot.isel(time=slice(t_size,-t_size)) # trim extra time padding added to avoid FFT artifacts
    ds_plot_coarse = ds_plot.coarsen({'time':time_window}).mean().drop_vars(['i_g','j_g']).drop_dims(['i_g', 'j_g'])#.reset_coords(drop = True)

    phases = np.zeros(ds_plot_coarse['time'].shape[0])

    for t in range(ds_plot_coarse['time'].shape[0]):
        t_phase = np.random.randint(time_window)
        phases[t] = t_phase
        ds_plot_coarse['Eta'][t,] = ds_plot['Eta'].isel(time=t*time_window + t_phase) #pick random time step to save unbalanced SSH field

    return ds_plot_coarse, phases
