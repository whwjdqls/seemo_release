"""SOMA joint order used by Kimodo and the SeeMo checkpoints."""

import numpy as np
import torch

JOINTS77 = [
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandThumb2",
    "LeftHandThumb3",
    "LeftHandThumbEnd",
    "LeftHandIndex1",
    "LeftHandIndex2",
    "LeftHandIndex3",
    "LeftHandIndex4",
    "LeftHandIndexEnd",
    "LeftHandMiddle1",
    "LeftHandMiddle2",
    "LeftHandMiddle3",
    "LeftHandMiddle4",
    "LeftHandMiddleEnd",
    "LeftHandRing1",
    "LeftHandRing2",
    "LeftHandRing3",
    "LeftHandRing4",
    "LeftHandRingEnd",
    "LeftHandPinky1",
    "LeftHandPinky2",
    "LeftHandPinky3",
    "LeftHandPinky4",
    "LeftHandPinkyEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandThumb2",
    "RightHandThumb3",
    "RightHandThumbEnd",
    "RightHandIndex1",
    "RightHandIndex2",
    "RightHandIndex3",
    "RightHandIndex4",
    "RightHandIndexEnd",
    "RightHandMiddle1",
    "RightHandMiddle2",
    "RightHandMiddle3",
    "RightHandMiddle4",
    "RightHandMiddleEnd",
    "RightHandRing1",
    "RightHandRing2",
    "RightHandRing3",
    "RightHandRing4",
    "RightHandRingEnd",
    "RightHandPinky1",
    "RightHandPinky2",
    "RightHandPinky3",
    "RightHandPinky4",
    "RightHandPinkyEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
]
PARENTS = [
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    6,
    6,
    6,
    3,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    14,
    19,
    20,
    21,
    22,
    14,
    24,
    25,
    26,
    27,
    14,
    29,
    30,
    31,
    32,
    14,
    34,
    35,
    36,
    37,
    3,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    42,
    47,
    48,
    49,
    50,
    42,
    52,
    53,
    54,
    55,
    42,
    57,
    58,
    59,
    60,
    42,
    62,
    63,
    64,
    65,
    0,
    67,
    68,
    69,
    70,
    0,
    72,
    73,
    74,
    75,
]
JOINTS30 = [
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumbEnd",
    "LeftHandMiddleEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumbEnd",
    "RightHandMiddleEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
]
INDEX = [JOINTS77.index(joint) for joint in JOINTS30]


def forward_kinematics(local, roots, neutral):
    rotations = [local[:, 0]]
    positions = [roots]
    for j, p in enumerate(PARENTS[1:], 1):
        rotations.append(rotations[p] @ local[:, j])
        positions.append(positions[p] + rotations[p] @ (neutral[j] - neutral[p]))
    return torch.stack([rotations[j] for j in INDEX], 1), torch.stack(
        [positions[j] for j in INDEX], 1
    )


def contacts(posed30, fps=20, win=20, pct=10.0, vel_thres=0.15, height_thresh=0.10):
    fid = [24, 25, 28, 29]
    h = posed30[:, fid, 1]  # (T,4) foot heights
    minh = h.min(dim=1).values.detach().cpu().numpy()  # (T,)
    minh.shape[0]
    padded = np.pad(minh, win, mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(padded, 2 * win + 1)  # (T, 2win+1)
    local_floor = torch.from_numpy(np.percentile(sw, pct, axis=1)).to(posed30)  # (T,)
    vel = torch.diff(posed30, dim=0) * fps
    vel = torch.cat((vel, vel[-1:]))  # (T,30,3)
    fvel = torch.linalg.norm(vel[:, fid], dim=-1)  # (T,4)
    above = h - local_floor[:, None]  # (T,4) height over local floor
    contact = ((above < height_thresh) & (fvel < vel_thres)).float()
    return contact


def matrix_to_cont6d(rot):
    return torch.cat([rot[..., 0], rot[..., 1]], dim=-1)


ROOT_IDX = 0
HEAD_IDX = 6


def _to_tensor(x, device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


def build_se3(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """(...,3,3) rotation + (...,3) translation -> (...,4,4) homogeneous."""
    out = torch.zeros(R.shape[:-2] + (4, 4), device=R.device, dtype=R.dtype)
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """Analytic inverse of a batch of SE(3) matrices (...,4,4).

    For T = [[R, t], [0, 1]],  T^{-1} = [[R^T, -R^T t], [0, 1]].
    More stable / faster than a general 4x4 inverse for rigid transforms.
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    inv_t = -torch.matmul(Rt, t.unsqueeze(-1)).squeeze(-1)
    return build_se3(Rt, inv_t)


def _yaw_rotation_y(yaw: torch.Tensor) -> torch.Tensor:
    """(...,) yaw angle about +Y -> (...,3,3) rotation matrix.

    Built so that R_y(yaw) @ (0,0,1)^T = (sin yaw, 0, cos yaw), i.e. it maps the
    canonical +Z onto the head's floor-projected forward direction.
    """
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(yaw)
    o = torch.ones_like(yaw)
    R = torch.stack(
        [
            torch.stack([c, z, s], dim=-1),
            torch.stack([z, o, z], dim=-1),
            torch.stack([-s, z, c], dim=-1),
        ],
        dim=-2,
    )
    return R


# ----------------------------------------------------------------------------
# Forward: Kimodo dict -> UniEgo-style dict
# ----------------------------------------------------------------------------


def kimodo_to_uniego(
    kimodo_dict: dict,
    head_idx: int = HEAD_IDX,
    device: str | torch.device = "cpu",
    forward_eps: float = 1e-2,
    n_foot: int = 4,
) -> dict:
    """Convert a Kimodo dict (one motion) into the head-centric UniEgo-style rep.

    Skeleton-agnostic: ``J`` is inferred from the input shapes and the head joint
    is ``head_idx`` (15 for HumanML3D SMPL-22; 6 for SOMA-30 "Head"). The feature
    width is ``J*9 + 9 + n_foot`` (211 for HML3D, 283 for SOMA-30).

    Requires keys: ``global_rot_mats`` (T,J,3,3), ``posed_joints`` (T,J,3).
    Optionally carries through ``velocities`` (T,J,3), ``foot_contacts`` (T,4)
    and ``r_rot_quat`` (T,4) for a lossless 263-D round-trip.

    Returns a dict with ``features`` (T, 211), the intermediates ``cM``/``local_T``
    (for debugging), and the carried-through aux arrays.
    """
    R = _to_tensor(kimodo_dict["global_rot_mats"], device)  # (T, J, 3, 3)
    p = _to_tensor(kimodo_dict["posed_joints"], device)  # (T, J, 3)
    T, J = R.shape[0], R.shape[1]

    # 1) Per-joint global SE(3) ------------------------------------------------
    M = build_se3(R, p)  # (T, J, 4, 4)

    # 2) Head-centric canonical frame -----------------------------------------
    fwd = R[:, head_idx, :, 2]  # (T, 3) head z-column
    fwd_xz_norm = torch.sqrt(fwd[:, 0] ** 2 + fwd[:, 2] ** 2)
    # Degeneracy fallback: head looking near-vertical -> use root z-column.
    root_fwd = R[:, ROOT_IDX, :, 2]  # (T, 3)
    degenerate = fwd_xz_norm < forward_eps
    fwd = torch.where(degenerate[:, None], root_fwd, fwd)

    yaw = torch.atan2(fwd[:, 0], fwd[:, 2])  # (T,)
    R_yaw = _yaw_rotation_y(yaw)  # (T, 3, 3)
    p_head = p[:, head_idx]  # (T, 3)
    cM_trans = torch.stack(
        [p_head[:, 0], torch.zeros_like(p_head[:, 1]), p_head[:, 2]], dim=-1
    )  # (T, 3) height zeroed
    cM = build_se3(R_yaw, cM_trans)  # (T, 4, 4) = invtsfm_T
    tsfm = se3_inverse(cM)  # (T, 4, 4)

    # 3) Local per-joint transforms -------------------------------------------
    local_T = torch.matmul(tsfm[:, None], M)  # (T, J, 4, 4)
    R_local = local_T[:, :, :3, :3]  # (T, J, 3, 3)
    trans_local = local_T[:, :, :3, 3]  # (T, J, 3)
    feat_joints = torch.cat([matrix_to_cont6d(R_local), trans_local], dim=-1).reshape(
        T, J * 9
    )  # (T, 198)

    # 4) Residual canonical-frame trajectory ----------------------------------
    delta = torch.empty_like(cM)  # (T, 4, 4)
    delta[0] = cM[0]
    if T > 1:
        delta[1:] = torch.matmul(tsfm[:-1], cM[1:])
    feat_delta = torch.cat([matrix_to_cont6d(delta[:, :3, :3]), delta[:, :3, 3]], dim=-1)  # (T, 9)

    # 5) Foot contacts (passthrough) ------------------------------------------
    if "foot_contacts" in kimodo_dict and kimodo_dict["foot_contacts"] is not None:
        foot = _to_tensor(kimodo_dict["foot_contacts"], device)
    else:
        foot = torch.zeros(T, n_foot, device=device, dtype=torch.float32)
    n_foot = int(foot.shape[-1])

    features = torch.cat([feat_joints, feat_delta, foot], dim=-1)  # (T, J*9+9+n_foot)
    expected_dim = J * 9 + 9 + n_foot
    assert features.shape[-1] == expected_dim, (features.shape, expected_dim)

    out = {
        "features": features,
        "cM": cM,
        "local_T": local_T,
        "foot_contacts": foot,
    }
    # Aux carried through for a lossless 263-D round-trip.
    if "velocities" in kimodo_dict and kimodo_dict["velocities"] is not None:
        out["velocities"] = _to_tensor(kimodo_dict["velocities"], device)
    if "r_rot_quat" in kimodo_dict and kimodo_dict["r_rot_quat"] is not None:
        out["r_rot_quat"] = _to_tensor(kimodo_dict["r_rot_quat"], device)
    return out
