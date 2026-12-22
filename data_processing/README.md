# Preparing NymeriaPlus for SeeMo

The [recording lists](#recording-splits) and window index can be used independently of the model. To prepare training pairs, start from licensed NymeriaPlus recordings and run `fit`, `extract`, and `encode`. To prepare inputs for [inference](../README.md#inference), use `clip` after `extract`.

## Recording splits

The split is by recording. Each JSON file is an array of recording IDs of the form `Sxx/recording_name`. Use the full ID as the relative path under the dataset root.

| Split | Recordings | Window rows | Recording IDs |
| --- | ---: | ---: | --- |
| Train | 578 | 101,576 | [train.json](splits/train.json) |
| Validation | 64 | 10,927 | [val.json](splits/val.json) |
| Test | 71 | 11,911 | [test.json](splits/test.json) |

The baseline protocol for EgoEgo, EgoAllo, and UniEgoMotion reserves 64 of the 642 non-test recordings for validation. **SeeMo bridge training** uses the union of train and validation (`--split bridge`, 112,503 window rows). The 71 test recordings are held out in both cases. Do not use the 64 recordings for an independent evaluation of the released bridge.

[windows.json.gz](splits/windows.json.gz) maps each recording ID to a list of `[start_frame, floor_y_meters]` pairs. Starts are zero-based indices on the resampled 20 Hz timeline. A window starting at frame `s` includes frames `s` through `s + 96`. The time of its first sample relative to the start of this timeline is `s / 20` seconds. For the original capture clock, look up `timestamps_us[s]` in the extracted recording's `motion.npz`.

Different annotations can select the same window. The index preserves those rows. There are **11,677 distinct test windows** keyed by recording and start frame. To list them with just the Python standard library, run this from the repository root.

```python
import gzip
import json
from pathlib import Path

splits = Path("data_processing/splits")
with gzip.open(splits / "windows.json.gz", "rt") as f:
    index = json.load(f)
test = json.loads((splits / "test.json").read_text())
clips = sorted({(uid, start) for uid in test for start, floor in index[uid]})
assert len(test) == 71 and len(clips) == 11677
```

## Prerequisites

Obtain [NymeriaPlus and its Python loader](https://github.com/facebookresearch/nymeria_dataset), the neutral [SMPL](https://smpl.is.tue.mpg.de/) model, and the [SOMA](https://github.com/NVlabs/SOMA-X) assets for the SMPL identity model under their respective terms. This repository contains no recording media or licensed body model files.

Use Python 3.12 for the preprocessing tools. Install the extras from the SeeMo repository root. You can run the fit and Aria stages in separate environments with the same work directory. Set `PYTHONPATH` to the directory containing the `nymeriaplus` package in the dataset loader checkout.

```bash
python -m pip install -e '.[fit,aria]'
export PYTHONPATH="/path/to/nymeria_dataset:${PYTHONPATH:-}"
export RAW=/path/to/NymeriaPlus
export WORK=/path/to/local/processed
export SOMA=/path/to/SOMA
export SMPL=/path/to/body_models
export ID=S08/20230728_s0_lauren_mayer_act0_wv6a30
```

The SMPL directory should contain `smpl/SMPL_NEUTRAL.pkl`. Keep the original recording structure under `$RAW/$ID`.

```text
body/xdata_smpl_neutral.npz
recording_head/data/data.vrs
recording_head/mps/slam/...
```

The head recording must provide RGB, calibration, and the MPS trajectory. The extractor also checks for `motion.vrs` when locating the calibration. Use a separate, writable local directory for `WORK`. The raw directory is read-only throughout.

## Fit and synchronize one recording

```bash
python -m data_processing.prepare --work "$WORK" --recording "$ID" fit \
  --raw "$RAW" --soma-assets "$SOMA/assets" --smpl-model-path "$SMPL"

python -m data_processing.prepare --work "$WORK" --recording "$ID" extract \
  --raw "$RAW"
```

1. **Fit** converts neutral SMPL body poses to SOMA, computes the 77-joint skeleton and samples it at 20 Hz. It writes `soma.npz` and `body.npz` under `$WORK/$ID`. The default fit device is CUDA. Reduce `--batch-size` if needed.
2. **Extract** samples head RGB and camera poses at body timecodes. It rotates the images upright and writes a 640 × 640 video. It uses the [training calibration](../seemo/assets/head_camera.json) to correct the head orientation and re-expresses the other joints in the new head frame. The resulting `motion.npz` contains ungrounded 283-D features, neutral joints, timestamps in microseconds, and FPS.

## Export a sample

The example below starts 92 seconds into a held-out recording. Choose a new output directory.

```bash
export DEMO="$WORK/demo-1840"
python -m data_processing.prepare --work "$WORK" --recording "$ID" clip \
  --start 1840 --output "$DEMO"
```

This writes `clip.mp4` and `shape.npy` for [video to motion](../README.md#video-to-motion), plus `first.png` and `motion.npz` for [video generation](../README.md#motion-and-first-image-to-video). The exported motion is grounded and aligned to the first frame. Use this clip-level NPZ for inference. The recording-level file still contains the entire ungrounded sequence.

## Cache training pairs

Run this stage in the [Cosmos environment](../README.md#installation) with the Wan VAE. It requires CUDA and uses no SeeMo weights.

```bash
python -m data_processing.prepare --work "$WORK" --recording "$ID" encode \
  --vae "$WEIGHTS/Wan2.2_VAE.pth"
```

To process all training pairs, replace `--recording "$ID"` with `--split bridge` in **all three** commands for fit, extract, and encode. For a smaller run, select `train`, `val`, or `test`. Each stage skips completed files. Use a new work directory if changing the inputs or conversion settings.

The encoder writes one `latents/<start_frame>.npz` per unique start. The dataset applies the window's floor offset, resets the first canonical transform, and normalizes using the packaged motion statistics.

```python
import os
from data_processing.dataset import SeeMoDataset

train = SeeMoDataset(os.environ["WORK"], "bridge")
test = SeeMoDataset(os.environ["WORK"], "test", unique=True)
sample = train[0]  # requires the corresponding processed recording and latent
print(sample["uuid"], sample["start"])
print(sample["video"].shape)  # (48, 25, 16, 16), float16
print(sample["motion"].shape)  # (97, 283), normalized float32
print(sample["neutral"].shape)  # (30, 3), centered, meters
```

The bridge recipe uses an empty caption. The dataset returns one row per annotation by default. Use `unique=True` to iterate over each distinct clip once.
