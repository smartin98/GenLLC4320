import os, time, psutil, hydra, torch, json

from src.dataloaders import *

from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter
from hydra.core.hydra_config import HydraConfig
from physicsnemo import Module
# from physicsnemo.models.diffusion import SongUNet, EDMPrecond

from physicsnemo.distributed import DistributedManager
from physicsnemo.utils.generative import InfiniteSampler

# from physicsnemo.metrics.diffusion import EDMLoss
from src.models import *
from src.preconditioning import *
from src.losses import *


from physicsnemo.launch.logging import PythonLogger, RankZeroLoggingWrapper
from physicsnemo.launch.utils import (
    load_checkpoint,
    save_checkpoint,
    # get_checkpoint_dir,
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

def checkpoint_list(path, suffix=".mdlus"):
    """Helper function to return sorted list, in ascending order, of checkpoints in a path"""
    checkpoints = []
    for file in os.listdir(path):
        if file.endswith(suffix):
            # Split the filename and extract the index
            try:
                index = int(file.split(".")[-2])
                checkpoints.append((index, file))
            except ValueError:
                continue

    # Sort by index and return filenames
    checkpoints.sort(key=lambda x: x[0])
    return [file for _, file in checkpoints]

def get_checkpoint_dir(base_dir: str, model_name: str) -> str:
    """Get a checkpoint directory based on a given base directory and model name

    Parameters
    ----------
    base_dir : str
        Path to the base directory where checkpoints are stored
    model_name: str, optional
        Name of the model which is generating the checkpoint

    Returns
    -------
    str
        Checkpoint directory
    """
    top_level_dir = f"checkpoints_{model_name}"
    protocol = fsspec.utils.get_protocol(base_dir)
    if protocol == "msc":
        if not base_dir.endswith("/"):
            base_dir += "/"
        return base_dir + top_level_dir
    else:
        return os.path.join(base_dir, top_level_dir)


# Train the CorrDiff model using the configurations in "conf/config_training.yaml"
@hydra.main(version_base="1.2", config_path="conf", config_name="config_training_LLC4320_video")
def main(cfg: DictConfig) -> None:
    seed = 0

    prefetch = 6
    workers = 12

    ema_halflife_kimg=500
    ema_rampup_ratio=0.05

    

    # Initialize distributed environment for training
    DistributedManager.initialize()
    dist = DistributedManager()

    # Initialize loggers
    if dist.rank == 0:
        writer = SummaryWriter(log_dir="outputs/tensorboard/"+cfg.job.name)
    logger = PythonLogger("main")  # General python logger
    logger0 = RankZeroLoggingWrapper(logger, dist)  # Rank 0 logger

    # Resolve and parse configs
    OmegaConf.resolve(cfg)

    sigma_min = cfg.training.hp.sigma_min
    sigma_max = cfg.training.hp.sigma_max

    # dataset_cfg = OmegaConf.to_container(cfg.dataset)  # TODO needs better handling

    # Register custom dataset if specified in config
    # register_dataset(cfg.dataset.type)
    logger0.info(f"Using dataset: LLC4320")

    
    fp_optimizations = cfg.training.perf.fp_optimizations
    songunet_checkpoint_level = cfg.training.perf.songunet_checkpoint_level
    fp16 = fp_optimizations == "fp16"
    enable_amp = fp_optimizations.startswith("amp")
    amp_dtype = torch.float16 if (fp_optimizations == "amp-fp16") else torch.bfloat16
    if dist.rank == 0:
        logger.info(f"Saving the outputs in {os.getcwd()}")
    checkpoint_dir = get_checkpoint_dir(
        str(cfg.training.io.get("checkpoint_dir", "./outputs/LLC_diffusion_checkpoints/")), cfg.job.name
    )
    if cfg.training.hp.batch_size_per_gpu == "auto":
        cfg.training.hp.batch_size_per_gpu = (
            cfg.training.hp.total_batch_size // dist.world_size
        )

    # Set seeds and configure CUDA and cuDNN settings to ensure consistent precision
    set_seed(dist.rank)
    configure_cuda_for_consistent_precision()

    # Instantiate the dataset

    with open('agulhas_normalisations_updated.json', 'r') as file:
        normalisations = json.load(file)

    dataset_train = LLC_Diffusion_Conditioning('input_data/train_agulhas_updated.zarr',
                            channels = ['Eta_subinertial','Theta','Salt','U_subinertial','V_subinertial'],
                            condition_channels = ['oceTAUX', 'oceTAUY', 'oceQsw'],
                            normalisations = normalisations,
                            t_size = 5,
                            video_diffusion = True,
                            size = 256,
                          )

    dataset_val = LLC_Diffusion_Conditioning('input_data/val_agulhas_updated.zarr',
                            channels = ['Eta_subinertial','Theta','Salt','U_subinertial','V_subinertial'],
                            condition_channels = ['oceTAUX', 'oceTAUY', 'oceQsw'],
                            normalisations = normalisations,
                            t_size = 5,
                            video_diffusion = True,
                            size = 256,
                          )

    def worker_init_fn(worker_id):
        import os
        # Set all threading libraries to use 1 thread
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
        os.environ['NUMEXPR_NUM_THREADS'] = '1'
        
        # Configure Dask
        import dask
        dask.config.set(scheduler='single-threaded')
        
        # Configure xarray/zarr to minimize threading
        import xarray as xr
        xr.set_options(use_bottleneck=False)  # Disable bottleneck which uses threading

    train_sampler = InfiniteSampler(
        dataset=dataset_train, rank=dist.rank, num_replicas=dist.world_size, seed=seed, shuffle = False
    )

    train_iterator = iter(
        torch.utils.data.DataLoader(
            dataset=dataset_train,
            sampler=train_sampler,
            batch_size=cfg.training.hp.batch_size_per_gpu,
            worker_init_fn=worker_init_fn,
            prefetch_factor = prefetch,
            num_workers = workers,
            persistent_workers = True,
            pin_memory = True,
        )
    )

    val_sampler = InfiniteSampler(
        dataset=dataset_val, rank=dist.rank, num_replicas=dist.world_size, seed=seed, shuffle = False
    )

    val_iterator = iter(
        torch.utils.data.DataLoader(
            dataset=dataset_val,
            sampler=val_sampler,
            batch_size=cfg.training.hp.batch_size_per_gpu,
            worker_init_fn=worker_init_fn,
            prefetch_factor = 2,
            num_workers = 2,
            persistent_workers = True,
            pin_memory = True,
        )
    )

    # initialize iterator workers...
    _ = next(train_iterator)
    _ = next(val_iterator)
    
    


    # Instantiate the model and move to device.
    model_args = {  # default parameters for all networks
            "img_channels": len(dataset_train.channels),
            "img_resolution": dataset_train.size,
            "use_fp16": fp16,
            # "checkpoint_level": songunet_checkpoint_level,
            "num_blocks": 3,
            "model_channels": 128,
            "attn_resolutions": [32,16],
            "temporal_attn_resolutions": [64,32,16],
            "channel_mult": [1,2,2,3,4],
            "time_length": dataset_train.t_size,
            "label_dim": len(dataset_train.condition_channels),
            "add_positional_encoding": False,
            "add_calendar_embedding": True,
        }
    # if hasattr(cfg.model, "model_args"):  # override defaults from config file
    #     model_args.update(OmegaConf.to_container(cfg.model.model_args))
    
    model = EDMVideoPrecondEmbeddings(
        sigma_min = sigma_min, # following Karras et al. to prevent instability at zero noise level.
        sigma_max = sigma_max,
        **model_args,
    )

    model.train().requires_grad_(True).to(dist.device)

    # Enable distributed data parallel if applicable
    if dist.world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[dist.local_rank],
            broadcast_buffers=True,
            output_device=dist.device,
            find_unused_parameters=dist.find_unused_parameters,
        )

    # Instantiate the loss function
    loss_fn = EDMVideoLossLogUniform(sigma_min = sigma_min, sigma_max = sigma_max)
    

    # Instantiate the optimizer
    optimizer = torch.optim.Adam(
        params=model.parameters(), lr=cfg.training.hp.lr, betas=[0.9, 0.999], eps=1e-8
    )

    # Record the current time to measure the duration of subsequent operations.
    start_time = time.time()

    # Compute the number of required gradient accumulation rounds
    # It is automatically used if batch_size_per_gpu * dist.world_size < total_batch_size
    batch_gpu_total, num_accumulation_rounds = compute_num_accumulation_rounds(
        cfg.training.hp.total_batch_size,
        cfg.training.hp.batch_size_per_gpu,
        dist.world_size,
    )
    batch_size_per_gpu = cfg.training.hp.batch_size_per_gpu
    if dist.rank == 0:
        logger0.info(f"Using {num_accumulation_rounds} gradient accumulation rounds")

    if dist.rank == 0:
        ema = copy.deepcopy(model).eval().requires_grad_(False)

    ## Resume training from previous checkpoints if exists
    if dist.world_size > 1:
        torch.distributed.barrier()
    try:
        cur_nimg = load_checkpoint(
            path=checkpoint_dir,
            models=model,
            optimizer=optimizer,
            device=dist.device,
        )
        cur_nimg = load_checkpoint(
            path=checkpoint_dir + '_ema',
            models=ema,
            optimizer=optimizer,
            device=dist.device,
        )
    except:
        cur_nimg = 0

    

    ############################################################################
    #                            MAIN TRAINING LOOP                            #
    ############################################################################

    logger0.info(f"Training for {cfg.training.hp.training_duration} images...")
    done = False

    # init variables to monitor running mean of average loss since last periodic
    average_loss_running_mean = 0
    n_average_loss_running_mean = 1

    while not done:
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        # Compute & accumulate gradients
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0
        for _ in range(num_accumulation_rounds):
            img_clean, labels, doy, sod, lon = next(train_iterator)
            img_clean, labels, doy, sod, lon = img_clean.to(dist.device).to(torch.float32).contiguous(), labels.to(dist.device).to(torch.float32).contiguous(), doy.to(dist.device).to(torch.float32).contiguous(), sod.to(dist.device).to(torch.float32).contiguous(), lon.to(dist.device).to(torch.float32).contiguous(),

            loss_fn_kwargs = {
                "net": model,
                "images": img_clean,
                "labels": labels,
                "day_of_year": doy,
                "second_of_day": sod,
                "lon": lon,
            }

            with torch.autocast("cuda", dtype=amp_dtype, enabled=enable_amp):
                loss = loss_fn(**loss_fn_kwargs)
            loss = loss.mean() #/ (batch_size_per_gpu * dataset_train.t_size * len(dataset_train.channels) * dataset_train.size ** 2)
            loss_accum += loss / num_accumulation_rounds
            loss.backward()

        loss_sum = torch.tensor([loss_accum], device=dist.device)
        if dist.world_size > 1:
            torch.distributed.barrier()
            torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM)
        average_loss = (loss_sum / dist.world_size).cpu().item()

        # update running mean of average loss since last periodic task
        average_loss_running_mean += (
            average_loss - average_loss_running_mean
        ) / n_average_loss_running_mean
        n_average_loss_running_mean += 1

        if dist.rank == 0:
            writer.add_scalar("training_loss", average_loss, cur_nimg)
            writer.add_scalar(
                "training_loss_running_mean", average_loss_running_mean, cur_nimg
            )


        ptt = is_time_for_periodic_task(
            cur_nimg,
            cfg.training.io.print_progress_freq,
            done,
            cfg.training.hp.total_batch_size,
            dist.rank,
            rank_0_only=True,
        )
        if ptt:
            # reset running mean of average loss
            average_loss_running_mean = 0
            n_average_loss_running_mean = 1

        # Update weights.
        lr_rampup = cfg.training.hp.lr_rampup  # ramp up the learning rate
        # for g in optimizer.param_groups:
        #     if lr_rampup > 0:
        #         g["lr"] = cfg.training.hp.lr * min(cur_nimg / lr_rampup, 1)
        #     if cur_nimg >= lr_rampup:
        #         g["lr"] *= cfg.training.hp.lr_decay ** ((cur_nimg - lr_rampup) // 1e6)
        #     current_lr = g["lr"]
        #     if dist.rank == 0:
        #         writer.add_scalar("learning_rate", current_lr, cur_nimg)
        total_nimg = cfg.training.hp.training_duration
        ramp = cfg.training.hp.lr_rampup
        base_lr = cfg.training.hp.lr
        for g in optimizer.param_groups:
        
            # --- 1. Warmup (linear ramp) ---
            if ramp > 0 and cur_nimg < ramp:
                warmup_lr = base_lr * (cur_nimg / ramp)
                g["lr"] = warmup_lr
            else:
                # --- 2. Cosine decay after warmup ---
                progress = (cur_nimg - ramp) / max(1, total_nimg - ramp)
                progress = min(max(progress, 0.0), 1.0)  # clamp 0→1
        
                # Cosine schedule from 1.0 → 0.0 multiplier
                cosine_mult = 0.5 * (1 + math.cos(math.pi * progress))
        
                g["lr"] = base_lr * cosine_mult
        
            # log
            current_lr = g["lr"]
            if dist.rank == 0:
                writer.add_scalar("learning_rate", current_lr, cur_nimg)
                
        handle_and_clip_gradients(
            model, grad_clip_threshold=cfg.training.hp.grad_clip_threshold
        )
        optimizer.step()

        if dist.rank == 0:

            # Update EMA.
            ema_halflife_nimg = ema_halflife_kimg * 1000
            if ema_rampup_ratio is not None:
                ema_halflife_nimg = min(ema_halflife_nimg, cur_nimg * ema_rampup_ratio)
            ema_beta = 0.5 ** (cfg.training.hp.total_batch_size / max(ema_halflife_nimg, 1e-8))
            for p_ema, p_net in zip(ema.parameters(), model.parameters()):
                p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))

            

        cur_nimg += cfg.training.hp.total_batch_size
        done = cur_nimg >= cfg.training.hp.training_duration

        # Decide whether to run validation on THIS iteration (same on all ranks)
        do_validation_this_step = is_time_for_periodic_task(
            cur_nimg,
            cfg.training.io.validation_freq,
            done,
            cfg.training.hp.total_batch_size,
            dist.rank,
            rank_0_only=False
        )

        do_val_tensor = torch.tensor(float(do_validation_this_step), device='cuda')
        torch.distributed.all_reduce(do_val_tensor, op=torch.distributed.ReduceOp.SUM)
        do_validation = do_val_tensor.item() > 0

        # ---- validation + collective in one guarded block ----
        if val_iterator is not None and do_validation:
            logger0.info("starting validation")
            valid_loss_accum = 0.0
            with torch.no_grad():
                for _ in range(cfg.training.io.validation_steps):
                    img, label, doy, sod, lon = next(val_iterator)
                    img, label, doy, sod, lon = img.to(dist.device).to(torch.float32).contiguous(), label.to(dist.device).to(torch.float32).contiguous(), doy.to(dist.device).to(torch.float32).contiguous(), sod.to(dist.device).to(torch.float32).contiguous(), lon.to(dist.device).to(torch.float32).contiguous()
                    loss_valid = loss_fn(net=model, images=img, day_of_year=doy, second_of_day=sod, lon=lon, labels=label)


                    loss_valid = (
                        loss_valid.mean()
                       # / (batch_size_per_gpu * dataset_train.t_size * len(dataset_train.channels) * dataset_train.size ** 2)
                    ).cpu().item()
                    valid_loss_accum += loss_valid / cfg.training.io.validation_steps

            # gather validation losses across all ranks
            device = next(model.parameters()).device
            valid_loss_sum = torch.tensor([valid_loss_accum], device=device)
            if dist.world_size > 1:
                torch.distributed.all_reduce(valid_loss_sum, op=torch.distributed.ReduceOp.SUM)
            average_valid_loss = valid_loss_sum.item() / dist.world_size

            if dist.rank == 0:
                writer.add_scalar("validation_loss", average_valid_loss, cur_nimg)
            logger0.info(f"validation_loss {average_valid_loss:.4f}")


        # # Validation
        # if val_iterator is not None:
        #     valid_loss_accum = 0
        #     if is_time_for_periodic_task(
        #         cur_nimg,
        #         cfg.training.io.validation_freq,
        #         done,
        #         cfg.training.hp.total_batch_size,
        #         dist.rank,
        #     ):
        #         logger0.info("starting validation")
        #         with torch.no_grad():
        #             for _ in range(cfg.training.io.validation_steps):
        #                 img_clean_valid = next(
        #                     val_iterator
        #                 )

        #                 img_clean_valid = (
        #                     img_clean_valid.to(dist.device)
        #                     .to(torch.float32)
        #                     .contiguous()
        #                 )
                        
        #                 loss_valid_kwargs = {
        #                     "net": model,
        #                     "images": img_clean_valid,
        #                 }
                        
        #                 loss_valid = loss_fn(**loss_valid_kwargs)
        #                 loss_valid = (
        #                     (loss_valid.sum() / (batch_size_per_gpu * len(dataset_train.channels) * dataset_train.size ** 2)).cpu().item()
        #                 )
        #                 valid_loss_accum += (
        #                     loss_valid / cfg.training.io.validation_steps
        #                 )
        #             valid_loss_sum = torch.tensor(
        #                 [valid_loss_accum], device=dist.device
        #             )
        #             logger0.info("about to do validation all reduce")
        #             if dist.world_size > 1:
        #                 torch.distributed.barrier()
        #                 torch.distributed.all_reduce(
        #                     valid_loss_sum, op=torch.distributed.ReduceOp.SUM
        #                 )
        #             logger0.info("finished validation all reduce")
        #             average_valid_loss = valid_loss_sum / dist.world_size
        #             if dist.rank == 0:
        #                 writer.add_scalar(
        #                     "validation_loss", average_valid_loss, cur_nimg
        #                 )

        # if dist.world_size > 1:
        #     torch.distributed.barrier()

        if is_time_for_periodic_task(
            cur_nimg,
            cfg.training.io.print_progress_freq,
            done,
            cfg.training.hp.total_batch_size,
            dist.rank,
            rank_0_only=True,
        ):
            # Print stats if we crossed the printing threshold with this batch
            tick_end_time = time.time()
            fields = []
            fields += [f"samples {cur_nimg:<9.1f}"]
            fields += [f"training_loss {average_loss:<7.2f}"]
            fields += [f"training_loss_running_mean {average_loss_running_mean:<7.2f}"]
            fields += [f"learning_rate {current_lr:<7.8f}"]
            fields += [f"total_sec {(tick_end_time - start_time):<7.1f}"]
            fields += [f"sec_per_tick {(tick_end_time - tick_start_time):<7.1f}"]
            fields += [
                f"sec_per_sample {((tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg)):<7.2f}"
            ]
            fields += [
                f"cpu_mem_gb {(psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"
            ]
            fields += [
                f"peak_gpu_mem_gb {(torch.cuda.max_memory_allocated(dist.device) / 2**30):<6.2f}"
            ]
            fields += [
                f"peak_gpu_mem_reserved_gb {(torch.cuda.max_memory_reserved(dist.device) / 2**30):<6.2f}"
            ]
            logger0.info(" ".join(fields))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        # logger0.info("doing torch dist barrier...")
        # Save checkpoints
        # if dist.world_size > 1:
        #     torch.distributed.barrier()

        # logger0.info("finished torch dist barrier...")
        if is_time_for_periodic_task(
            cur_nimg,
            cfg.training.io.save_checkpoint_freq,
            done,
            cfg.training.hp.total_batch_size,
            dist.rank,
            rank_0_only=True,
        ):
 #           logger0.info(f"saving checkpoint on rank {dist.rank}")
            save_checkpoint(
                path=checkpoint_dir,
                models=model,
                optimizer=optimizer,
                epoch=cur_nimg,
            )
 #           logger0.info("saving EMA checkpoint on rank {dist.rank}")

            save_checkpoint(
                path=checkpoint_dir + '_ema',
                models=ema,
                optimizer=optimizer,
                epoch=cur_nimg,
            )

            # # Retain only the recent n checkpoints, if desired
            # if cfg.training.io.save_n_recent_checkpoints > 0:
            #     for suffix in [".mdlus", ".pt"]:
            #         ckpts = checkpoint_list(checkpoint_dir, suffix=suffix)
            #         while len(ckpts) > cfg.training.io.save_n_recent_checkpoints:
            #             os.remove(os.path.join(checkpoint_dir, ckpts[0]))
            #             ckpts = ckpts[1:]
#        logger0.info("doing another torch dist barrier")
        if dist.world_size > 1:
            torch.distributed.barrier()
#        logger0.info("continuing to next step")
#        check_deadlock(dist.rank, timeout=60)

    # Done.
    logger0.info("Training Completed.")


if __name__ == "__main__":
    main()
