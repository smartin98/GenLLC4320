# GenLLC4320
Generative data assimilation for surface ocean state estimation applied to submesoscale-permitting global ocean model (NASA LLC4320).

## Installation
Install the following:
* [NVIDIA PhysicsNemo](https://github.com/nvidia/physicsnemo)
* [SwotDB](https://github.com/smartin98/SwotDB)

## Data Prep
* Extract surface subset of petascale LLC4320 simulation output to zarr format following approach in `llc_surface_to_zarr.py`, though you will have to modify this script if you are accessing the simulation outside of NASA secure enclave (e.g. follow these [access instructions](https://www.poseidon-ocean.net/products/datasets/llc4320-dataset))
* Run `preprocess_patches_zarr.py` to generate large library of training examples with all the preprocessing steps used in the paper.
* Calculate normalization statistics using `calculate_norms.py` (or just use the existing json file containing the ones we used...)
* Download local copies of all the satellite observation datasets from the references in the paper text, depositing in `input_data/`
* Create a lookup index pkl file for the SWOT data to enable fast access following the instructions [here](github.com/smartin98/SwotDB).
* Selecting the observing windows with good coverage both from SWOT SSH and SEVIRI SST used in the paper is done using `find_obs_cooverage.py` followed by `subset_dates_by_coverage_single_patch.py`.

## Training the diffusion prior
```
torchrun \
    --nnodes=$NUM_NODES \
    --nproc_per_node=$NUM_GPUS_PER_NODE \
    --node_rank=$C \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train_diff_video.py \
    --config-name=config_training_LLC4320_video_diffusion_conditioned_fluxes.yaml
```

## OSSE inference
```
torchrun \
    --nnodes=$NUM_NODES \
    --nproc_per_node=$NUM_GPUS_PER_NODE \
    --node_rank=$C \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    inference_osse_by_date_single_patch.py
```
Adjust script to change study region and selected inference dates.

## Real world inference
```
torchrun \
    --nnodes=$NUM_NODES \
    --nproc_per_node=$NUM_GPUS_PER_NODE \
    --node_rank=$C \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    inference_real_by_date_single_patch.py
```
Adjust script to change study region and selected inference dates.

