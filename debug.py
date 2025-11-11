import torch
import numpy as np
import matplotlib.pyplot as plt
from src.models import *
from src.preconditioning import *

time_steps = 5

model_args = {  # default parameters for all networks
    "img_channels": 5,
    "img_resolution": 256,
    "use_fp16": False,
    "label_dim": 0,
    # "checkpoint_level": songunet_checkpoint_level,
    "num_blocks": 2,
    "model_channels": 64,
    "attn_resolutions": [32,16,],
    "temporal_attn_resolutions": [32,16,],
    "channel_mult": [1,2,2,3,4],
    "time_length": time_steps,
    "add_positional_encoding": True,
    "add_calendar_embedding": True,
}

model = EDMVideoPrecond(
    sigma_min = 0.002, # following Karras et al. to prevent instability at zero noise level.
    sigma_max = 80,
    **model_args,
)

device = torch.device('cuda')
batch_size = 8


x = torch.randn((batch_size,time_steps,5,256,256)).to(device).to(torch.float32)
sigma = 0.1 * torch.ones((batch_size,time_steps)).to(device).to(torch.float32)
day_of_year = 365.25 * torch.rand((batch_size,time_steps)).to(device).to(torch.float32)
second_of_day = 86400 * torch.rand((batch_size,time_steps)).to(device).to(torch.float32)
lon = np.linspace(0,10,256)
lat = np.linspace(-40,-30,256)
lon, lat = np.meshgrid(lon, lat)
lon = torch.from_numpy(lon).unsqueeze(0).expand(batch_size,-1,-1).to(device).to(torch.float32)
model = model.to(device)
y = model(x, sigma = sigma, day_of_year = day_of_year, second_of_day = second_of_day, lon = lon)
print(y.shape)
torch.cuda.empty_cache()
del x,y