"""SeeMo inference on one 97-frame clip or one motion plus an initial image."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .checkpoints import load_model
from .geometry import decode_uniego
from .io import MEAN, STD, array, centered, read_clip, write_clip
from .sampling import sample
from .vae import encode_window, load_vae, make_pipeline


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance", type=float)
    p.add_argument("--check-input", action="store_true", help="Validate inputs on CPU and exit")
    commands = p.add_subparsers(dest="mode", required=True)
    v = commands.add_parser("video2motion")
    v.add_argument("--video", type=Path, required=True)
    v.add_argument("--start", type=int, default=0)
    v.add_argument(
        "--shape", type=Path, required=True, help="SOMA-30 neutral joints in meters (.npy)"
    )
    v.add_argument("--caption", default="")
    m = commands.add_parser("motimg2video")
    m.add_argument("--image", type=Path, required=True)
    m.add_argument(
        "--motion", type=Path, required=True, help="Motion NPZ with features and neutral_joints"
    )
    a = p.parse_args()
    if a.guidance is not None and not math.isfinite(a.guidance):
        p.error("Guidance must be finite")
    suffix = ".npz" if a.mode == "video2motion" else ".mp4"
    if a.output.suffix.lower() != suffix:
        p.error(f"Expected {suffix} output")
    if a.output.exists() and not a.check_input:
        p.error(f"Output exists: {a.output}")
    return a


def inputs(args):
    if args.mode == "video2motion":
        neutral = centered(np.load(args.shape, allow_pickle=False))
        return read_clip(args.video, args.start), neutral, None
    with np.load(args.motion, allow_pickle=False) as f:
        neutral = centered(f["neutral_joints"])
        motion = (array(f["features"], (97, 283), "features") - MEAN) / STD
    with Image.open(args.image) as image:
        if image.width != image.height:
            raise ValueError("Expected a square RGB image")
        rgb = np.asarray(image.convert("RGB"))
    # The causal VAE sees only the supplied image. Only latent zero is retained.
    return np.repeat(rgb[None], 97, axis=0), neutral, motion


def main():
    args = parse_args()
    frames, neutral, motion = inputs(args)
    if args.check_input:
        print(f"Valid {args.mode} inputs. RGB {frames.shape}, neutral {neutral.shape}")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with BF16 support is required")
    from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
        FlowUniPCMultistepScheduler,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.weights)
    vae = load_vae(args.weights / "Wan2.2_VAE.pth", "256", 97, "cuda")
    latent, _ = encode_window(vae, make_pipeline(), "256", frames, "cuda")
    video = array(latent, (48, 25, 16, 16), "video latents")
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False
    )

    def batch(x):
        return torch.from_numpy(x).unsqueeze(0).cuda().float()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = sample(
            model,
            scheduler,
            mode=args.mode,
            video=batch(video),
            neutral=batch(neutral),
            motion=None if motion is None else batch(motion),
            caption=getattr(args, "caption", ""),
            seed=args.seed,
            guidance=args.guidance,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "video2motion":
        features = result[0].cpu().numpy() * STD + MEAN
        poses = decode_uniego(features)
        np.savez(
            args.output,
            features=features,
            neutral_joints=neutral,
            positions=poses.world_positions.astype(np.float32),
            rotations=poses.world_rotations.astype(np.float32),
            fps=20,
        )
    else:
        with torch.inference_mode():
            pixels = vae.decode(result.float())
        if pixels.shape != (1, 3, 97, 256, 256) or not torch.isfinite(pixels).all():
            raise ValueError("Invalid VAE output")
        rgb = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        write_clip(args.output, rgb.permute(1, 2, 3, 0).cpu().numpy())
    print(args.output)


if __name__ == "__main__":
    main()
