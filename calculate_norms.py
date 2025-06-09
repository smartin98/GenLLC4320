import numpy as np
from src.dataloaders import *
import json

base_normalisations = {'Eta_subinertial': {'mean':0,'std':1},
                  'Eta_superinertial': {'mean':0,'std':1},
                  'Theta': {'mean':0,'std':1},
                  'Salt': {'mean':0,'std':1},
                  'U_subinertial': {'mean':0,'std':1},
                  'V_subinertial': {'mean':0,'std':1},
                  'oceTAUX': {'mean':0,'std':1},
                  'oceTAUY': {'mean':0,'std':1},
                  'oceQsw': {'mean':0,'std':1},
}

channels = ['Eta_subinertial', 
            'Eta_superinertial', 
            'Theta', 
            'Salt',
            'U_subinertial',
            'V_subinertial',
            'oceTAUX',
            'oceTAUY',
            'oceQsw',
           ]

dataset = LLC_Diffusion('input_data/train_agulhas_updated.zarr',
                        channels = channels,
                        normalisations = base_normalisations, 
                       )

n_samples = 1000 # number of samples to calculate norm stats over


n_channels = len(channels)  # adjust based on your data
n_pixels_total = [0] * n_channels
mean = [0.0] * n_channels
M2 = [0.0] * n_channels

for i in range(n_samples):
    img = dataset.__getitem__(i)
    img = img.numpy()

#    print(i)

    for c in range(n_channels):
 #       print(img[c].shape)
        x = img[c,].flatten()
        n = x.size

        # Update per-channel stats
        delta = x.mean() - mean[c]
        n_pixels_total[c] += n
        mean[c] += delta * (n / n_pixels_total[c])
        M2[c] += x.var(ddof=0) * n + delta**2 * (n * (n_pixels_total[c] - n) / n_pixels_total[c])

# Finalize per-channel stats
global_mean = [m for m in mean]
global_std = [np.sqrt(m2 / (n - 1)) for m2, n in zip(M2, n_pixels_total)]

normalisations = {
    name: {'mean': float(mean), 'std': float(std)}
    for name, mean, std in zip(channels, global_mean, global_std)
}

with open('agulhas_normalisations_updated.json', 'w') as f:
    json.dump(normalisations, f, indent=2)
