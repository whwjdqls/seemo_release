"""Run the NymeriaPlus pipeline one stage at a time."""

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image

from seemo.io import MEAN, STD, read_clip, window, write_clip

from .dataset import load_motion, recordings, windows


def encode(folder, rows, vae, pipe):
    from seemo.vae import encode_window

    features, _ = load_motion(folder)
    for start, floor in rows:
        window(features, start, floor)
    out = folder / "latents"
    out.mkdir(exist_ok=True)
    # Decode each recording once. Reuse overlapping frames and repeated starts.
    with av.open(str(folder / "video.mp4")) as src:
        stream = src.streams.video[0]
        if stream.average_rate != 20:
            raise ValueError("Expected 20 fps")
        decoder = enumerate(src.decode(stream))
        first = 0
        buf = []
        for start in sorted({s for s, _ in rows}):
            target = out / f"{start}.npz"
            if target.is_file():
                continue
            buf = buf[start - first :]
            first = start
            for i, frame in decoder:
                if i < start:
                    continue
                buf.append(frame.to_ndarray(format="rgb24"))
                if i == start + 96:
                    break
            if len(buf) != 97:
                raise ValueError(f"Short RGB window at {start}")
            z, _ = encode_window(vae, pipe, "256", np.stack(buf), "cuda")
            if z.shape != (48, 25, 16, 16) or not np.isfinite(z).all():
                raise ValueError(f"Invalid latent at {start}")
            tmp = out / f"{start}.partial.npz"
            np.savez(tmp, latents=z)
            tmp.replace(target)


def export_clip(folder, start, floor, output):
    features, neutral = load_motion(folder)
    motion = window(features, start, floor)
    rgb = read_clip(folder / "video.mp4", start)
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "shape.npy", neutral)
    np.savez(output / "motion.npz", features=motion * STD + MEAN, neutral_joints=neutral, fps=20)
    Image.fromarray(rgb[0]).save(output / "first.png")
    # Lossless RGB for an already decoded clip, avoiding a second YUV conversion.
    write_clip(output / "clip.mp4", rgb, crf=0, rgb_lossless=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--split", choices=("train", "val", "test", "bridge"))
    select.add_argument("--recording", help="One Sxx/recording_name from the split lists")
    sub = p.add_subparsers(dest="stage", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--raw", type=Path, required=True)
    fit.add_argument("--soma-assets", type=Path, required=True)
    fit.add_argument("--smpl-model-path", type=Path, required=True)
    fit.add_argument("--batch-size", type=int, default=512)
    fit.add_argument("--device", default="cuda")
    extract = sub.add_parser("extract")
    extract.add_argument("--raw", type=Path, required=True)
    sub.add_parser("encode").add_argument("--vae", type=Path, required=True)
    demo = sub.add_parser("clip")
    demo.add_argument("--start", type=int, required=True)
    demo.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = windows()
    if args.recording and args.recording not in manifest:
        p.error("Recording is outside the published split")
    if args.stage == "clip" and not args.recording:
        p.error("Use --recording to export one clip")
    if args.stage == "encode":
        from seemo.vae import load_vae, make_pipeline

        vae = load_vae(args.vae, "256", 97, "cuda")
        pipe = make_pipeline()
    for uid in [args.recording] if args.recording else recordings(args.split):
        folder = args.work / uid
        rows = manifest[uid]
        print(args.stage, uid, flush=True)
        if args.stage == "fit":
            from .fit import Converter, convert_sequence

            folder.mkdir(exist_ok=True, parents=True)
            if (folder / "body.npz").exists():
                continue
            if not (folder / "soma.npz").exists():
                convert_sequence(args.raw / uid, folder / "soma.partial.npz", args)
                (folder / "soma.partial.npz").replace(folder / "soma.npz")
            Converter(args.soma_assets).convert_one(
                folder / "soma.npz", folder / "body.partial.npz", 20
            )
            (folder / "body.partial.npz").replace(folder / "body.npz")
        elif args.stage == "extract":
            from .recording import extract

            if not all((folder / name).is_file() for name in ("video.mp4", "motion.npz")):
                extract(args.raw / uid, folder)
        elif args.stage == "encode":
            encode(folder, rows, vae, pipe)
        else:
            if args.start not in dict(rows):
                p.error("Start is not in the published windows for this recording")
            export_clip(folder, args.start, dict(rows)[args.start], args.output)


if __name__ == "__main__":
    main()
