"""Fit SOMA-X to a neutral SMPL sequence. All outputs go to the work directory."""

from pathlib import Path

import numpy as np
import smplx
import torch
from soma.geometry.rig_utils import remove_joint_orient_local
from soma.geometry.transforms import matrix_to_rotvec
from soma.io import save_soma_npz
from soma.pose_inversion import PoseInversion
from soma.soma import SOMALayer

from .skeleton import JOINTS77, PARENTS

SMPL_REL = Path("body/xdata_smpl_neutral.npz")
TRANSL_RECENTER_THRESHOLD_M = 50.0


def convert_sequence(seq: Path, destination: Path, args):
    """Convert one sequence's SMPL -> SOMA.

    A fresh SOMALayer + PoseInversion is built per sequence: reusing one
    instance across different identities leaks state (inflated error / NaNs)."""
    device = args.device
    smpl_model = smplx.create(
        model_type="smpl",
        model_path=str(args.smpl_model_path),
        use_pca=False,
        flat_hand_mean=True,
        batch_size=1,
    ).to(device)
    soma = SOMALayer(args.soma_assets, identity_model_type="smpl", device=device, mode="warp")
    inv = PoseInversion(soma, low_lod=True)

    npz = np.load(seq / SMPL_REL)
    betas_all = npz["betas"].astype(np.float32)
    body_pose = npz["body_pose"].astype(np.float32)
    global_orient = npz["global_orient"].astype(np.float32)
    transl = npz["transl"].astype(np.float32)
    ts_us = npz["timestamps"].astype(np.int64)  # native rate, 1:1 with output
    N = body_pose.shape[0]

    # Recenter large-magnitude transl. SOMA pose inversion's residual is
    # sub-cm, but fp32 vertex coordinates lose ~1cm of precision when world
    # positions reach ~300m (S17 outdoor capture). Subtracting a constant
    # offset preserves the per-frame relative motion the optimizer fits, then
    # the offset is added back to root_transl before saving so the output
    # trajectory stays in the original world frame.
    if np.abs(transl).max() > TRANSL_RECENTER_THRESHOLD_M:
        transl_origin = transl.mean(0).astype(np.float32)
        transl = transl - transl_origin
        print(
            f"    recenter: |transl|max={np.abs(transl + transl_origin).max():.1f}m "
            f"> {TRANSL_RECENTER_THRESHOLD_M:.0f}m; subtracting origin {transl_origin}"
        )
    else:
        transl_origin = None

    # Shape is physically constant; npz stores 5 piecewise-constant windows.
    betas_med = np.median(betas_all, axis=0).astype(np.float32)[None]  # (1,10)
    betas_id = torch.from_numpy(betas_med).to(device)
    inv.prepare_identity(betas_id)

    rot, root_t = [], []
    bs = args.batch_size

    for s in range(0, N, bs):
        e = min(s + bs, N)
        with torch.no_grad():
            out = smpl_model(
                betas=betas_id.expand(e - s, -1),
                body_pose=torch.from_numpy(body_pose[s:e]).to(device),
                global_orient=torch.from_numpy(global_orient[s:e]).to(device),
                transl=torch.from_numpy(transl[s:e]).to(device),
            )
        r = inv.fit(
            out.vertices,
            body_iters=2,
            finger_iters=0,
            full_iters=1,
            autograd_iters=0,
            autograd_lr=5e-3,
        )
        rot.append(r["rotations"].cpu())
        root_t.append(r["root_translation"].cpu())

    if device == "cuda":
        torch.cuda.synchronize()

    rotations = torch.cat(rot, 0)
    root_transl = torch.cat(root_t, 0)
    if transl_origin is not None:
        root_transl = root_transl + torch.from_numpy(transl_origin)

    # absolute -> T-pose-relative rotvec
    odev = soma._t_pose_orient.device
    rel = remove_joint_orient_local(
        rotations.to(odev), soma._t_pose_orient, soma._t_pose_orient_parent_T
    )
    poses_rotvec = (
        matrix_to_rotvec(rel.reshape(-1, 3, 3))
        .reshape(rotations.shape[0], rotations.shape[1], 3)
        .cpu()
    )

    save_soma_npz(
        destination,
        poses_rotvec,
        root_transl.clone(),
        joint_names=list(soma.rig_data["joint_names"]),
        identity_model_type=soma.identity_model_type,
        identity_coeffs=betas_id.cpu(),
        joint_orient=soma._t_pose_orient,
        unit="meters",
        keep_root=False,
        extra_arrays={"timestamps_us": ts_us},
    )


R_Z2Y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)  # Z-up -> Y-up
HEADFOOT_MIN_M = 0.8  # per-seq assert: posed head must sit >= this above feet in +Y (mean)


def pick_indices_at_fps(timestamps_us: np.ndarray, target_fps: float) -> np.ndarray:
    t0, t1 = int(timestamps_us[0]), int(timestamps_us[-1])
    n_out = max(1, int((t1 - t0) / 1e6 * target_fps))
    query = np.linspace(t0, t1, n_out).astype(np.int64)
    idx = np.searchsorted(timestamps_us, query)
    idx = np.clip(idx, 0, len(timestamps_us) - 1)
    return np.unique(idx)


def global_to_local(G, parents, root_idx):
    """Inline kimodo global_rots_to_local_rots: local[j] = G[parent]^T @ G[j]."""
    _B, _J = G.shape[0], G.shape[1]
    par_G = G[:, parents].copy()  # (B,J,3,3)
    par_G[:, root_idx] = np.eye(3)
    return np.einsum("bjnm,bjno->bjmo", par_G, G)  # par_G^T @ G


def fk_positions(local, root_pos, neutral, parents, root_idx):
    """Minimal kimodo FK (root_positions_is_global=True) for the assert."""
    B, J = local.shape[0], local.shape[1]
    neutral = neutral - neutral[root_idx]
    gr = np.zeros((B, J, 3, 3))
    pos = np.zeros((B, J, 3))
    for j in range(J):
        p = parents[j]
        if p < 0 or j == root_idx:
            gr[:, j] = local[:, j]
        else:
            gr[:, j] = gr[:, p] @ local[:, j]
            pos[:, j] = pos[:, p] + np.einsum("bij,j->bi", gr[:, p], neutral[j] - neutral[p])
    return pos + root_pos[:, None]


class Converter:
    def __init__(self, assets):
        self.ground = False  # subtract per-seq min-foot from stored Y (feet-at-0)
        self.layer = SOMALayer(assets, identity_model_type="smpl", device="cpu", mode="warp")
        # capture T_world from the skinning pose
        self._cap = {}
        _orig = self.layer.batched_skinning.pose

        def _patched(*a, **k):
            k["return_transforms"] = True
            out = _orig(*a, **k)
            self._cap["T"] = out[1].detach()
            return out

        self.layer.batched_skinning.pose = _patched
        # kimodo joint hierarchy (order matches SOMA joint_names[1:])
        self.parents = np.asarray(PARENTS)
        self.root_idx = 0
        self.names = JOINTS77
        if list(self.layer.rig_data["joint_names"])[1:] != self.names:
            raise ValueError("Unexpected SOMA skeleton order")
        self.head = self.names.index("Head")
        self.lf = self.names.index("LeftFoot")
        self.rf = self.names.index("RightFoot")
        # lowest joints for floor estimation (toes if present, else feet)
        floor_names = [
            n for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot") if n in self.names
        ]
        self.floor_j = [self.names.index(n) for n in floor_names]

    def convert_one(self, soma_npz: Path, out_path: Path, target_fps: float) -> dict:
        z = np.load(soma_npz, allow_pickle=False)
        poses = z["poses"].astype(np.float32)
        transl = z["transl"].astype(np.float32)
        timestamps_us = z["timestamps_us"].astype(np.int64)
        identity_coeffs = z["identity_coeffs"].astype(np.float32)

        self.layer.prepare_identity(torch.from_numpy(identity_coeffs).float())
        idx = pick_indices_at_fps(timestamps_us, target_fps)
        with torch.no_grad():
            self.layer.pose(
                torch.from_numpy(poses[idx]), transl=torch.from_numpy(transl[idx]), pose2rot=True
            )
            Tw_posed = self._cap["T"].cpu().numpy()  # (B,78,4,4)
            self.layer.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), pose2rot=True)
            Tw_rest = self._cap["T"].cpu().numpy()  # (1,78,4,4)

        R_posed = Tw_posed[:, 1:, :3, :3].astype(np.float64)  # drop Root -> 77
        R_rest = Tw_rest[0, 1:, :3, :3].astype(np.float64)
        N = Tw_rest[0, 1:, :3, 3].astype(np.float64)  # rest positions (Y-up template)
        hips_world = Tw_posed[:, 1, :3, 3].astype(np.float64)  # joint idx1 = Hips

        G_rel = np.einsum("bjmn,jno->bjmo", R_posed, np.transpose(R_rest, (0, 2, 1)))
        G_rel_y = np.einsum("mn,bjno->bjmo", R_Z2Y, G_rel)
        local = global_to_local(G_rel_y, self.parents, self.root_idx)  # (B,77,3,3)
        root_y = hips_world @ R_Z2Y.T  # (B,3)
        neutral = (N - N[self.root_idx]).astype(np.float32)  # (77,3) Y-up, centered

        # floor_offset = whole-sequence min foot/toe height (Y-up). Recorded in the
        # NPZ so grounding is reversible/toggleable downstream. Only SUBTRACTED from
        # the stored Y when self.ground is True (BONES-SEED feet-at-0 convention);
        # with --no-ground the stored height is the raw rotated SLAM-world height.
        foot_world = Tw_posed[:, [j + 1 for j in self.floor_j], :3, 3].astype(
            np.float64
        )  # (B,k,3) Z-up
        foot_y = (foot_world @ R_Z2Y.T)[..., 1]  # (B,k) Y-up height
        floor_offset = float(foot_y.min())
        ground_shift = floor_offset if self.ground else 0.0
        root_y[:, 1] -= ground_shift

        # --- per-seq assert (activity-independent): kimodo FK must reproduce the
        # SOMA true joint positions (rotated Z->Y, same ground shift). Robust to
        # whether the actor stands, sits, leans or lies down.
        P_soma = Tw_posed[:, 1:, :3, 3].astype(np.float64)  # (B,77,3) Z-up true joints
        expected = P_soma @ R_Z2Y.T  # -> Y-up
        expected[:, :, 1] -= ground_shift
        sel = np.linspace(0, local.shape[0] - 1, min(60, local.shape[0])).astype(int)
        posed = fk_positions(
            local[sel], root_y[sel], neutral.astype(np.float64), self.parents, self.root_idx
        )
        geo_err = float(np.abs(posed - expected[sel]).max())
        if not (np.isfinite(local).all() and geo_err < 0.05):
            raise ValueError(
                f"FK geo-check failed for {soma_npz.parent.parent.name}/{soma_npz.parent.name}: "
                f"max |FK - rotated SOMA joints| = {geo_err:.3e} m (>0.05); finite={np.isfinite(local).all()}"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            local_rot_mats=local.astype(np.float32),
            root_positions=root_y.astype(np.float32),
            timestamps_us=timestamps_us[idx].astype(np.int64),
            fps=np.int64(target_fps),
            neutral_joints=neutral,
            identity_coeffs=identity_coeffs,
            floor_offset=np.float32(floor_offset),  # per-seq min foot Y (Y-up); see `grounded`
            grounded=np.bool_(self.ground),  # whether floor_offset was subtracted from Y
        )
        return {
            "out_frames": int(local.shape[0]),
            "geo_err_m": geo_err,
            "height": float(np.ptp(neutral[:, 1])),
            "floor_offset": floor_offset,
        }
