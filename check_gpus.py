import torch
print(torch.cuda.is_available(), torch.version.cuda, torch.cuda.device_count())
