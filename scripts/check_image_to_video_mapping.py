"""Small utility to dry-run loading an image checkpoint into the video model
and report coverage metrics without starting full training.

Usage:
    python scripts/check_image_to_video_mapping.py /path/to/image_ckpt \
        --img_resolution 128 --time_length 5

It will construct an `EDMVideoPrecond` with conservative defaults and call
`load_image_weights_into_video(...)` from `src.models` and print a JSON
summary.
"""
import argparse
import json
import os
import sys

import torch

from src.models import load_image_weights_into_video
from src.preconditioning import EDMVideoPrecond


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("image_ckpt", help="Path to image checkpoint (.pt/.pth/.mdlus/.tar)")
    p.add_argument("--img_resolution", type=int, default=128)
    p.add_argument("--time_length", type=int, default=5)
    p.add_argument("--dump", default="stage2_image_mapping.json")
    p.add_argument("--coverage_threshold", type=float, default=0.9)
    return p.parse_args()


def main():
    args = parse_args()
    model_args = dict(
        img_channels=1,
        img_resolution=args.img_resolution,
        use_fp16=False,
        num_blocks=4,
        model_channels=128,
        attn_resolutions=[32, 16],
        temporal_attn_resolutions=[64, 32, 16],
        channel_mult=[1, 2, 3, 4],
        time_length=args.time_length,
        label_dim=3,
        add_positional_encoding=False,
        add_calendar_embedding=True,
    )

    print("Constructing video model (EDMVideoPrecond)...")
    model = EDMVideoPrecond(sigma_min=1e-3, sigma_max=300, **model_args)
    model.eval()

    print(f"Loading checkpoint and attempting copy from {args.image_ckpt} ...")
    res = load_image_weights_into_video(args.image_ckpt, model, coverage_threshold=args.coverage_threshold, dump_mapping_path=args.dump)
    print(json.dumps({k: (v if not isinstance(v, (set, dict)) else str(v)) for k, v in res.items()}, indent=2))

    cov = res.get("coverage", 0.0)
    if cov < args.coverage_threshold:
        print(f"WARNING: coverage {cov:.4f} < threshold {args.coverage_threshold}; do not proceed with stage2 training until mapping is fixed.")
    else:
        print("OK: coverage above threshold. You can proceed to stage2 training with blacklist freeze.")


if __name__ == "__main__":
    main()
