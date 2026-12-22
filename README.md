# SeeMo · See as I Move, Move as I See: World Modeling with Human Motion

[Project page and interactive demos](https://lgai-research.github.io/SeeMo/) · [Paper](https://arxiv.org/abs/2612.28024) · [NymeriaPlus splits](data_processing/README.md#recording-splits) · [Citation](#citation)

Jungbin Cho, Minsu Kim, Yiming Huang, Jiho Park, Sihaeng Lee, Seung Hwan Kim, Jinhyung Kim, Lingjie Liu

[![First-person frames aligned with the corresponding 3D body poses](https://lgai-research.github.io/SeeMo/assets/teaser.jpg)](https://lgai-research.github.io/SeeMo/)

**SeeMo** reconstructs full-body 3D motion from first-person video and generates first-person video from body motion and a starting image. The same seven **Visuomotor Bridges** connect a frozen video generator and a frozen motion generator in both directions. Each bridge lets a video token attend to motion from the time interval it represents. The first video latent covers frame 0 and each subsequent latent covers four frames.

**Release status** — This repository contains single-clip inference for the 200k EMA model, checkpoint export tools, [data preparation](data_processing/README.md), and the recording and window splits. The trained SeeMo weights are required separately. There is currently no public download link here. You can inspect the splits, validate inputs, and run the CPU tests without weights. Full inference requires all the files listed [below](#model-files).

## Inference

Both directions use **97 frames at 20 FPS**. Inference takes a neutral skeleton for the subject's body proportions. It does not require a camera trajectory. See [export a sample](data_processing/README.md#export-a-sample) to create the four example input files from a held-out recording.

### Installation

Use Linux and a BF16-capable NVIDIA GPU for inference. The following uses the [Cosmos Framework](https://github.com/NVIDIA/cosmos-framework) revision used by SeeMo and its CUDA 12.8 environment. Run these commands from the root of this repository with [uv](https://docs.astral.sh/uv/) installed.

```bash
export SEEMO="$PWD"
git clone https://github.com/NVIDIA/cosmos-framework.git ../cosmos-framework
cd ../cosmos-framework
git checkout d4599e2e43fbd06168e9884205b9b66c3902d8f6
uv sync --all-extras --group=cu128-train
source .venv/bin/activate
uv pip install -e "$SEEMO"
cd "$SEEMO"
python -m seemo.infer --help
```

### Model files

Set `WEIGHTS` to an absolute directory containing these files. The bridge checkpoint stores the connection between the two generators. Both specialists and the base model are needed even if you only run one direction.

```text
weights/
├── bridge.pt           # SeeMo bidirectional EMA, step 200000
├── motion.pt           # SeeMo motion specialist
├── video.pt            # SeeMo video EMA adapters and projections
├── Cosmos3-Edge/       # original model, processor, tokenizer and index
├── edge_dcp/model/     # converted base, including .metadata
└── Wan2.2_VAE.pth      # causal video VAE
```

Obtain [Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) and the [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) under their respective terms. To build the base distributed checkpoint (DCP) once, run the following from the activated Cosmos Framework environment.

```bash
export WEIGHTS=/absolute/path/to/weights
export EDGE_MODEL_ROOT="$WEIGHTS/Cosmos3-Edge"
export WAN_VAE_PATH="$WEIGHTS/Wan2.2_VAE.pth"
python -m seemo.convert_edge --checkpoint-path "$EDGE_MODEL_ROOT" -o "$WEIGHTS/edge_dcp"
```

### Video to motion

Supply a square 20 FPS video and a NumPy array of 30 neutral joint positions in meters, shape `[30, 3]`, in [SOMA-30 order](data_processing/skeleton.py). The loader centers the skeleton. Use `--start` to select the zero-based first frame in a longer video.

```bash
export DEMO=/absolute/path/to/demo
python -m seemo.infer --weights "$WEIGHTS" --output outputs/body.npz --seed 0 \
  video2motion --video "$DEMO/clip.mp4" --shape "$DEMO/shape.npy"
```

You can append a caption such as `--caption "I stand up and reach for a book."` to disambiguate actions outside the field of view. The default uses no caption.

| Output array | Shape | Meaning |
| --- | --- | --- |
| `positions` | 97 × 30 × 3 | Joint positions in meters, Y up, in the clip's coordinate frame |
| `rotations` | 97 × 30 × 3 × 3 | Joint rotation matrices in the same frame |
| `features` | 97 × 283 | Unnormalized [motion features](seemo/layout.py), including foot contacts |
| `neutral_joints` | 30 × 3 | Centered skeleton in meters |
| `fps` | scalar | 20 |

### Motion and first image to video

Supply a square initial image and an NPZ with `features` and `neutral_joints` as above. The first latent stays fixed during sampling.

```bash
python -m seemo.infer --weights "$WEIGHTS" --output outputs/view.mp4 --seed 0 \
  motimg2video --image "$DEMO/first.png" --motion "$DEMO/motion.npz"
```

The result is a 256 × 256 MP4 at 20 FPS. To animate the reconstruction from the previous example, use `--motion outputs/body.npz`.

Both commands use 35 UniPC steps. The default guidance scales are 1.5 for reconstruction and 1.1 for generation. Pass `--guidance` before the task name to override the scale. The guidance reference runs with the bridges disabled. Add `--check-input` before the task name to validate files on CPU without loading model weights or writing outputs.

## NymeriaPlus

The [data guide](data_processing/README.md) covers fitting the body, synchronizing RGB and motion, exporting clips, and caching training pairs. The lists contain [578 train](data_processing/splits/train.json), [64 validation](data_processing/splits/val.json), and [71 held-out test](data_processing/splits/test.json) recordings. SeeMo bridge training uses the 642 non-test recordings. Use the individual splits for the baseline protocol.

## Export from original training checkpoints

This step is only for holders of the original SeeMo training artifacts. Use trusted inputs only. The motion training checkpoint requires Python pickle deserialization. Keep the video run's `config.yaml` and `native_phase1_contract.json` alongside its `checkpoints/` directory.

```bash
python -m seemo.checkpoints \
  --video /path/to/video_run/checkpoints/iter_000200000 \
  --trusted-motion /path/to/motion_run/step_000200000.pt \
  --bridge /path/to/bridge_run/step_000200000.pt \
  --output "$WEIGHTS"
```

The exporter writes `video.pt`, `motion.pt`, and `bridge.pt` without optimizer state. It checks the final bridge identity and selects the EMA weights. The inference loader also accepts the original, checksum-matched bridge file as `bridge.pt`.

## CPU checks

Run in a separate Python 3.11+ environment if you only need the data index and tests.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

These tests cover split integrity, motion geometry, clip I/O, bridge attention, and sampling with a synthetic model. They do not evaluate prediction quality.

## Citation

```bibtex
@misc{cho2026seemo,
  title = {See as I Move, Move as I See: World Modeling with Human Motion},
  author = {Cho, Jungbin and Kim, Minsu and Huang, Yiming and Park, Jiho and
    Lee, Sihaeng and Kim, Seung Hwan and Kim, Jinhyung and Liu, Lingjie},
  year = {2026},
  eprint = {2612.28024},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.28024}
}
```
