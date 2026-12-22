"""Register head-camera and body timecodes and export upright video."""

import numpy as np
import torch
from PIL import Image

from seemo.config import ASSETS
from seemo.geometry import load_rotation_head_to_camera, recanonicalize_camera_aligned_head
from seemo.io import write_clip

from .skeleton import INDEX, contacts, forward_kinematics, kimodo_to_uniego


def extract_body(body, upright):
    local, roots, neutral = [
        torch.from_numpy(body[k].astype(np.float32))
        for k in ("local_rot_mats", "root_positions", "neutral_joints")
    ]
    rotations, positions = forward_kinematics(local, roots, neutral)
    x = kimodo_to_uniego(
        {
            "global_rot_mats": rotations,
            "posed_joints": positions,
            "foot_contacts": contacts(positions),
        }
    )["features"].numpy()
    rotation, _ = load_rotation_head_to_camera(ASSETS / "head_camera.json")
    corrected = recanonicalize_camera_aligned_head(x, upright, rotation)
    return corrected.features, neutral[INDEX].numpy()


def frames(rec, times):
    from projectaria_tools.core.sensor_data import TimeDomain

    lo, hi = rec.get_global_timespan_ns()
    last = None
    for t in times:
        image = None
        if lo <= t <= hi:
            try:
                raw, _, _ = rec.get_rgb_image(int(t), TimeDomain.TIME_CODE)
                image = raw.to_numpy_array()
            except (RuntimeError, ValueError):
                pass
        if image is not None:
            upright = Image.fromarray(image).rotate(-90, expand=True)
            last = np.asarray(upright.resize((640, 640), Image.Resampling.LANCZOS))
        yield last if last is not None else np.zeros((640, 640, 3), np.uint8)
    if last is None:
        raise ValueError("No usable images in recording")


def extract(raw, folder):
    from nymeriaplus.loaders.recording import RecordingLoader
    from projectaria_tools.core import data_provider

    head = raw / "recording_head"
    rec = RecordingLoader(head)
    if not rec.has_rgb or not rec.has_pose:
        raise ValueError(f"Missing head RGB or poses at {head}")
    vrs = next(
        (head / "data" / f for f in ("data.vrs", "motion.vrs") if (head / "data" / f).is_file()),
        None,
    )
    if vrs is None:
        raise FileNotFoundError(head / "data")
    provider = data_provider.create_vrs_data_provider(str(vrs))
    calib = provider.get_device_calibration()
    extrinsic = calib.get_transform_device_sensor("camera-rgb").to_matrix()
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    with np.load(folder / "body.npz", allow_pickle=False) as body:
        ts = body["timestamps_us"].astype(np.int64)
        if body["grounded"] or body["fps"] != 20 or len(ts) < 97 or np.any(np.diff(ts) <= 0):
            raise ValueError("Expected ungrounded 20 Hz body with increasing timestamps")
        times = ts * 1000
        poses, _ = rec.sample_trajectory_at_timecodes(times)
        upright = poses[:, :3, :3].astype(np.float32).astype(np.float64) @ extrinsic[:3, :3] @ rot
        features, neutral = extract_body(body, upright.astype(np.float32))
    write_clip(folder / "video.partial.mp4", frames(rec, times))
    np.savez(
        folder / "motion.partial.npz",
        features=features,
        neutral_joints=neutral,
        timestamps_us=ts,
        fps=20,
    )
    (folder / "video.partial.mp4").replace(folder / "video.mp4")
    (folder / "motion.partial.npz").replace(folder / "motion.npz")
