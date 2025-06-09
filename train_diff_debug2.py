import os, time, psutil, hydra, torch, json

from src.dataloaders import *
# import torch.multiprocessing as mp
# mp.set_start_method("spawn", force=True)

from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter
from hydra.core.hydra_config import HydraConfig
from physicsnemo import Module
from physicsnemo.models.diffusion import SongUNet, EDMPrecond
from physicsnemo.distributed import DistributedManager
from physicsnemo.utils.generative import InfiniteSampler

from physicsnemo.metrics.diffusion import EDMLoss

from physicsnemo.launch.logging import PythonLogger, RankZeroLoggingWrapper
from physicsnemo.launch.utils import (
    load_checkpoint,
    save_checkpoint,
)
import fsspec
import fsspec.utils
import copy

from helpers.train_helpers import (
    set_seed,
    configure_cuda_for_consistent_precision,
    compute_num_accumulation_rounds,
    handle_and_clip_gradients,
    is_time_for_periodic_task,
)

def get_checkpoint_dir(base_dir: str, model_name: str) -> str:
    top_level_dir = f"checkpoints_{model_name}"
    protocol = fsspec.utils.get_protocol(base_dir)
    if protocol == "msc":
        if not base_dir.endswith("/"):
            base_dir += "/"
        return base_dir + top_level_dir
    else:
        return os.path.join(base_dir, top_level_dir)

@hydra.main(version_base="1.2", config_path="conf", config_name="config_training_LLC4320")
def main(cfg: DictConfig) -> None:
    seed = 0
    prefetch = 6
    workers = 10
    ema_halflife_kimg = 500
    ema_rampup_ratio = 0.05

    DistributedManager.initialize()
    dist = DistributedManager()

    if dist.rank == 0:
        writer = SummaryWriter(log_dir="outputs/tensorboard/" + cfg.job.name)
    logger = PythonLogger("main")
    logger0 = RankZeroLoggingWrapper(logger, dist)

    OmegaConf.resolve(cfg)
    logger0.info(f"Using dataset: LLC4320")

    fp_optimizations = cfg.training.perf.fp_optimizations
    fp16 = fp_optimizations == "fp16"
    enable_amp = fp_optimizations.startswith("amp")
    amp_dtype = torch.float16 if (fp_optimizations == "amp-fp16") else torch.bfloat16

    checkpoint_dir = get_checkpoint_dir(
        str(cfg.training.io.get("checkpoint_dir", "./outputs/LLC_diffusion_checkpoints/")), cfg.job.name
    )
    if cfg.training.hp.batch_size_per_gpu == "auto":
        cfg.training.hp.batch_size_per_gpu = (
            cfg.training.hp.total_batch_size // dist.world_size
        )

    set_seed(dist.rank)
    configure_cuda_for_consistent_precision()

    with open('agulhas_normalisations.json', 'r') as file:
        normalisations = json.load(file)

    dataset_train = LLC_Diffusion('input_data/train_agulhas_fixed.zarr',
        channels=['Eta_subinertial', 'Eta_superinertial', 'Theta', 'Salt','U_subinertial','V_subinertial'],
        normalisations=normalisations)

    dataset_val = LLC_Diffusion('input_data/val_agulhas_fixed.zarr',
        channels=['Eta_subinertial', 'Eta_superinertial', 'Theta', 'Salt','U_subinertial','V_subinertial'],
        normalisations=normalisations)

    def worker_init_fn(worker_id):
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
        os.environ['NUMEXPR_NUM_THREADS'] = '1'
        import dask
        dask.config.set(scheduler='single-threaded')
        import xarray as xr
        xr.set_options(use_bottleneck=False)

    train_sampler = InfiniteSampler(dataset=dataset_train, rank=dist.rank, num_replicas=dist.world_size, seed=seed, shuffle=False)
    train_iterator = iter(torch.utils.data.DataLoader(
        dataset=dataset_train,
        sampler=train_sampler,
        batch_size=cfg.training.hp.batch_size_per_gpu,
        worker_init_fn=worker_init_fn,
        prefetch_factor=prefetch,
        num_workers=workers,
        persistent_workers=True,
        pin_memory=True,
    ))

    val_sampler = InfiniteSampler(dataset=dataset_val, rank=dist.rank, num_replicas=dist.world_size, seed=seed, shuffle=False)
    val_iterator = iter(torch.utils.data.DataLoader(
        dataset=dataset_val,
        sampler=val_sampler,
        batch_size=cfg.training.hp.batch_size_per_gpu,
        worker_init_fn=worker_init_fn,
        prefetch_factor=2,
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
    ))

    _ = next(train_iterator)
    _ = next(val_iterator)

    model_args = {
        "img_channels": dataset_train.t_size * len(dataset_train.channels),
        "img_resolution": dataset_train.size,
        "use_fp16": fp16,
        "num_blocks": 2,
        "model_channels": 128,
        "attn_resolutions": [32, 16],
        "channel_mult": [1, 2, 2, 2, 2],
    }

    model = EDMPrecond(sigma_min=0.002, sigma_max=80, **model_args)
    model.train().requires_grad_(True).to(dist.device)

    if dist.world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[dist.local_rank],
            broadcast_buffers=True,
            output_device=dist.device,
            find_unused_parameters=dist.find_unused_parameters,
        )

    loss_fn = EDMLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.hp.lr, betas=[0.9, 0.999], eps=1e-8)
    batch_gpu_total, num_accumulation_rounds = compute_num_accumulation_rounds(
        cfg.training.hp.total_batch_size,
        cfg.training.hp.batch_size_per_gpu,
        dist.world_size,
    )

    if dist.rank == 0:
        logger0.info(f"Using {num_accumulation_rounds} gradient accumulation rounds")
        ema = copy.deepcopy(model).eval().requires_grad_(False)

    if dist.world_size > 1:
        torch.distributed.barrier()
    try:
        cur_nimg = load_checkpoint(checkpoint_dir, model, optimizer, dist.device)
        cur_nimg = load_checkpoint(checkpoint_dir + '_ema', ema, optimizer, dist.device)
    except:
        cur_nimg = 0

    average_loss_running_mean = 0
    n_average_loss_running_mean = 1
    done = False

    while not done:
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0
        for _ in range(num_accumulation_rounds):
            img_clean = next(train_iterator).to(dist.device).float().contiguous()
            with torch.autocast("cuda", dtype=amp_dtype, enabled=enable_amp):
                loss = loss_fn(net=model, images=img_clean)
            loss = loss.sum() / (cfg.training.hp.batch_size_per_gpu * len(dataset_train.channels) * dataset_train.size ** 2)
            loss_accum += loss / num_accumulation_rounds
            loss.backward()

        loss_sum = torch.tensor([loss_accum], device=dist.device)
        if dist.world_size > 1:
            torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM)
        average_loss = (loss_sum / dist.world_size).cpu().item()

        average_loss_running_mean += (average_loss - average_loss_running_mean) / n_average_loss_running_mean
        n_average_loss_running_mean += 1

        if dist.rank == 0:
            writer.add_scalar("training_loss", average_loss, cur_nimg)
            writer.add_scalar("training_loss_running_mean", average_loss_running_mean, cur_nimg)

        if is_time_for_periodic_task(cur_nimg, cfg.training.io.print_progress_freq, done, cfg.training.hp.total_batch_size, dist.rank, rank_0_only=True):
            average_loss_running_mean = 0
            n_average_loss_running_mean = 1

        for g in optimizer.param_groups:
            if cfg.training.hp.lr_rampup > 0:
                g["lr"] = cfg.training.hp.lr * min(cur_nimg / cfg.training.hp.lr_rampup, 1)
            if cur_nimg >= cfg.training.hp.lr_rampup:
                g["lr"] *= cfg.training.hp.lr_decay ** ((cur_nimg - cfg.training.hp.lr_rampup) // 1e6)
        handle_and_clip_gradients(model, grad_clip_threshold=cfg.training.hp.grad_clip_threshold)
        optimizer.step()

        if dist.rank == 0:
            ema_halflife_nimg = min(ema_halflife_kimg * 1000, cur_nimg * ema_rampup_ratio)
            ema_beta = 0.5 ** (cfg.training.hp.total_batch_size / max(ema_halflife_nimg, 1e-8))
            for p_ema, p_net in zip(ema.parameters(), model.parameters()):
                p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

        cur_nimg += cfg.training.hp.total_batch_size
        done = cur_nimg >= cfg.training.hp.training_duration

        do_validation = is_time_for_periodic_task(cur_nimg, cfg.training.io.validation_freq, done, cfg.training.hp.total_batch_size, dist.rank)
        valid_loss_accum = 0.0

        if val_iterator is not None and do_validation:
            logger0.info("starting validation")
            with torch.no_grad():
                for _ in range(cfg.training.io.validation_steps):
                    img_clean_valid = next(val_iterator).to(dist.device).float().contiguous()
                    loss_valid = loss_fn(net=model, images=img_clean_valid)
                    loss_valid = (loss_valid.sum() / (cfg.training.hp.batch_size_per_gpu * len(dataset_train.channels) * dataset_train.size ** 2)).cpu().item()
                    valid_loss_accum += loss_valid / cfg.training.io.validation_steps

            valid_loss_sum = torch.tensor([valid_loss_accum], device=dist.device)
            if dist.world_size > 1:
                torch.distributed.all_reduce(valid_loss_sum, op=torch.distributed.ReduceOp.SUM)
            average_valid_loss = valid_loss_sum / dist.world_size
            if dist.rank == 0:
                writer.add_scalar("validation_loss", average_valid_loss, cur_nimg)

if __name__ == "__main__":
    main()

