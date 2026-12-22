import numpy as np
import torch

from data_processing.dataset import SeeMoDataset, recordings, windows
from data_processing.prepare import export_clip
from data_processing.recording import extract_body
from seemo.bridge import BridgeMeta, LocalModalityBridge
from seemo.geometry import decode_uniego, encode_world_uniego
from seemo.io import MEAN, STD, read_clip, write_clip
from seemo.sampling import sample


def test_splits():
    groups = [set(recordings(name)) for name in ("train", "val", "test")]
    assert [len(g) for g in groups] == [578, 64, 71]
    assert len(set.union(*groups)) == 713
    assert set(recordings("bridge")) == groups[0] | groups[1]
    assert set(windows()) == set.union(*groups)
    assert [len(SeeMoDataset(".", s)) for s in ("train", "val", "test", "bridge")] == [
        101576,
        10927,
        11911,
        112503,
    ]
    assert len(SeeMoDataset(".", "test", unique=True)) == 11677


def test_retarget_and_camera_correction():
    eye = np.eye(3, dtype=np.float32)
    body = {
        "local_rot_mats": np.tile(eye, (97, 77, 1, 1)),
        "root_positions": np.zeros((97, 3)),
        "neutral_joints": np.random.default_rng(3).normal(size=(77, 3)),
    }
    features, neutral = extract_body(body, np.tile(eye, (97, 1, 1)))
    out = decode_uniego(features)
    np.testing.assert_allclose(out.world_positions[0], neutral - neutral[0], atol=1e-5)
    assert not np.allclose(out.world_rotations[0, 6], eye)
    np.testing.assert_allclose(out.world_rotations[0, 0], eye, atol=1e-5)


def test_moving_body_roundtrip():
    rotations = np.broadcast_to(np.eye(3), (97, 30, 3, 3))
    pos = np.zeros((97, 30, 3))
    pos[:, :, 1] = 1.0
    pos[:, :, 0] = np.arange(97)[:, None] * 0.01
    x = encode_world_uniego(rotations, pos, np.zeros((97, 4)))
    decoded = decode_uniego(x)
    np.testing.assert_allclose(decoded.world_positions, pos, atol=1e-5)
    np.testing.assert_allclose(decoded.world_rotations, rotations, atol=1e-5)


def test_clip_roundtrip(tmp_path):
    # Use a plausible standardized window for the production outlier guard.
    x = np.broadcast_to(MEAN, (97, 283)).copy()
    x[:, 7:270:9] += 1
    assert np.all(STD > 0)
    np.savez(tmp_path / "motion.npz", features=x, neutral_joints=np.zeros((30, 3)))
    video = np.random.default_rng(42).integers(0, 256, (97, 32, 32, 3), dtype=np.uint8)
    write_clip(tmp_path / "video.mp4", video)
    output = tmp_path / "demo"
    export_clip(tmp_path, 0, 1, output)
    np.testing.assert_array_equal(read_clip(output / "clip.mp4"), read_clip(tmp_path / "video.mp4"))
    np.testing.assert_allclose(
        np.load(output / "motion.npz")["features"][:, :270],
        np.broadcast_to(MEAN[:270], (97, 270)),
        atol=1e-6,
    )


def test_locality_and_shape_bypass():
    torch.manual_seed(42)
    b = LocalModalityBridge(8, 2, 4, "bidirectional", "mmdit")
    b.gate_g.data.fill_(1)
    b.gate_m.data.fill_(1)
    meta = BridgeMeta(
        "video2motion",
        torch.arange(3),
        torch.ones(3, dtype=torch.bool),
        torch.arange(-1, 9),
        torch.zeros(10, dtype=torch.bool),
        torch.tensor([0, 1, 5]),
        torch.tensor([0, 4, 8]),
    )
    g, m = torch.randn(3, 8), torch.randn(10, 8)
    video, motion = b(g, m, meta)
    changed = m.clone()
    changed[5, 0] += 8  # motion frame 4 belongs to latent 1
    other, _ = b(g, changed, meta)
    assert torch.equal(motion[0], m[0])
    assert torch.equal(video[[0, 2]], other[[0, 2]])
    assert not torch.equal(video[1], other[1])


class Scheduler:
    def set_timesteps(self, n, device, shift):
        self.timesteps = torch.tensor([1000.0, 500.0])
        self.sigmas = self.timesteps / 1000
        self.shift = shift

    def step(self, pred, t, x, return_dict):
        return (x - pred * t / 1000,)


def test_guidance_and_clean_image():
    seen = []

    def model(bridges_enabled=True, **kw):
        seen.append(kw)
        return {k: torch.full_like(kw[k], float(bridges_enabled)) for k in ("video", "motion")}

    s = Scheduler()
    video = torch.ones(1, 48, 25, 16, 16)
    neutral = torch.zeros(1, 30, 3)
    motion = sample(model, s, mode="video2motion", video=video, neutral=neutral, caption="walk")
    torch.testing.assert_close(motion, torch.full_like(motion, 1.5))
    assert s.shift == 3 and all(x["captions"] == ["walk"] for x in seen)
    seen.clear()
    result = sample(model, s, mode="motimg2video", video=video, neutral=neutral, motion=motion)
    assert s.shift == 10 and len(seen) == 4
    for x in [result] + [r["video"] for r in seen]:
        assert torch.equal(x[:, :, 0], video[:, :, 0])


def test_exported_bridge(tmp_path):
    import pytest

    from seemo.checkpoints import BRIDGE_FORMAT, BRIDGE_SHA, load_bridge

    path = tmp_path / "bridge.pt"
    data = {
        "format": BRIDGE_FORMAT,
        "source_sha256": BRIDGE_SHA,
        "bridges": {"weight": torch.ones(2)},
    }
    torch.save(data, path)
    torch.testing.assert_close(load_bridge(path)["weight"], torch.ones(2))
    data["source_sha256"] = "wrong"
    torch.save(data, path)
    with pytest.raises(ValueError, match="Unrecognized"):
        load_bridge(path)


def test_overlapping_latents(tmp_path, monkeypatch):
    from data_processing.prepare import encode
    from seemo import vae

    x = np.broadcast_to(MEAN, (200, 283)).copy()
    np.savez(tmp_path / "motion.npz", features=x, neutral_joints=np.zeros((30, 3)))
    rgb = np.broadcast_to(np.arange(200, dtype=np.uint8)[:, None, None, None], (200, 16, 16, 3))
    write_clip(tmp_path / "video.mp4", rgb, crf=0, rgb_lossless=True)
    seen = []

    def fake_encode(model, pipeline, resolution, frames, device):
        seen.append(frames[:, 0, 0, 0].tolist())
        return np.zeros((48, 25, 16, 16), dtype=np.float16), None

    monkeypatch.setattr(vae, "encode_window", fake_encode)
    rows = [(103, 0), (0, 0), (2, 0), (0, 0)]
    encode(tmp_path, rows, None, None)
    encode(tmp_path, rows, None, None)
    assert seen == [list(range(i, i + 97)) for i in (0, 2, 103)]
