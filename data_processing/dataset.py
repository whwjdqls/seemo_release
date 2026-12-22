"""Recording-level splits and lazy access to SeeMo training examples."""

import gzip
import json
from pathlib import Path

import numpy as np

from seemo.io import centered, window

SPLITS = Path(__file__).with_name("splits")


def recordings(split):
    if split == "bridge":
        return sorted(recordings("train") + recordings("val"))
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    return json.loads((SPLITS / f"{split}.json").read_text())


def windows():
    with gzip.open(SPLITS / "windows.json.gz", "rt") as f:
        return json.load(f)


def load_motion(folder):
    with np.load(folder / "motion.npz", allow_pickle=False) as data:
        return data["features"], centered(data["neutral_joints"])


class SeeMoDataset:
    """Index repeated annotation windows separately while sharing video latents."""

    def __init__(self, root, split="bridge", unique=False):
        self.root = Path(root)
        manifest = windows()
        self.rows = []
        for uid in recordings(split):
            seen = set()
            for start, floor in manifest[uid]:
                if unique and start in seen:
                    continue
                seen.add(start)
                self.rows.append((uid, start, floor))
        self._last = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        uid, start, floor = self.rows[index]
        folder = self.root / uid
        if uid != self._last:
            self._features, self._neutral = load_motion(folder)
            self._last = uid
        with np.load(folder / "latents" / f"{start}.npz", allow_pickle=False) as data:
            video = data["latents"]
        if (
            video.dtype != np.float16
            or video.shape != (48, 25, 16, 16)
            or not np.isfinite(video).all()
        ):
            raise ValueError(f"Invalid video latent at {uid} frame {start}")
        return {
            "uuid": uid,
            "start": start,
            "motion": window(self._features, start, floor),
            "neutral": self._neutral.copy(),
            "video": video,
            "caption": "",
        }
