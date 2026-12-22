"""Portable data format for the two inference directions."""

from fractions import Fraction

import av
import numpy as np

from .config import ASSETS
from .layout import canonicalize_frame0, ground_features

MEAN = np.load(ASSETS / "mean.npy")
STD = np.load(ASSETS / "std.npy")


def array(data, shape, name):
    x = np.asarray(data, dtype=np.float32)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {x.shape}")
    return x


def centered(joints):
    joints = array(joints, (30, 3), "neutral_joints")
    return joints - joints.mean(0, keepdims=True)


def window(features, start, floor):
    clip = array(features[start : start + 97], (97, 283), "motion window")
    raw = canonicalize_frame0(ground_features(clip, floor))
    normalized = (raw - MEAN) / STD
    if not np.isfinite(normalized).all() or np.abs(normalized).max() > 20:
        raise ValueError(f"Invalid normalized motion at frame {start}. Check floor and body fit.")
    return normalized


def read_clip(path, start=0):
    if start < 0:
        raise ValueError("Start frame must be nonnegative")
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        if stream.average_rate != 20 or stream.codec_context.width != stream.codec_context.height:
            raise ValueError("Supply square constant 20 FPS video")
        frames = []
        for i, frame in enumerate(src.decode(stream)):
            if i >= start:
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == 97:
                    return np.stack(frames)
    raise ValueError(f"Need 97 frames from {start}, got {len(frames)}")


def write_clip(path, frames, crf=18, preset="medium", rgb_lossless=False):
    with av.open(str(path), "w", format="mp4") as dst:
        video = dst.add_stream("libx264rgb" if rgb_lossless else "libx264", rate=Fraction(20, 1))
        video.codec_context.pix_fmt = "rgb24" if rgb_lossless else "yuv420p"
        video.codec_context.options = {"crf": str(crf), "preset": preset}
        for i, image in enumerate(frames):
            if i == 0:
                video.codec_context.height, video.codec_context.width = image.shape[:2]
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
            for packet in video.encode(frame):
                dst.mux(packet)
        for packet in video.encode():
            dst.mux(packet)
