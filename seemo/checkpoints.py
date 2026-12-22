"""Load the EMA bridge or convert the original research checkpoint."""

import argparse
from pathlib import Path

import torch

from .config import ASSETS, RECIPE, sha256

BRIDGE_SHA = "fd8c32f23a01da18784ecb1d9ed71d8359fba65179a3f9feb576becfe3563994"
FINGERPRINT = "f4d74ff68b1b9411722099fa97f193455ed894497328b4b34f969929ea14da88"
BRIDGE_FORMAT = "seemo-bidir-ema-200k-v1"
MOTION_FORMAT = "seemo-motion-200k-v1"


def bridge_state(payload):
    if payload.get("fingerprint") != FINGERPRINT or payload.get("step") != 200000:
        raise ValueError("Expected the final bidirectional 200k checkpoint")
    recipe = payload["scheduler"]["recipe"]
    for k, v in RECIPE.items():
        if recipe.get(k) != v:
            raise ValueError(f"Unexpected recipe field {k}")
    ema = payload["ema"]
    if ema["num_updates"] != 200000 or ema["decay"] != 0.999 or set(ema["state"]) != {"bridges"}:
        raise ValueError("Invalid EMA state")
    return ema["state"]["bridges"]


def load_bridge(path):
    # Only the original verified training pickle needs unrestricted deserialization.
    if path.stat().st_size == 3759188063:
        if sha256(path) != BRIDGE_SHA:
            raise ValueError("Original bridge checkpoint checksum mismatch")
        return bridge_state(torch.load(path, map_location="cpu", mmap=True, weights_only=False))
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if data["format"] != BRIDGE_FORMAT or data["source_sha256"] != BRIDGE_SHA:
        raise ValueError("Unrecognized SeeMo weights")
    return data["bridges"]


def load_model(root):
    from .model import SeeMo

    video = torch.load(root / "video.pt", map_location="cpu", mmap=True, weights_only=True)
    if video["source_metadata"] != RECIPE["required_phase1_metadata_sha256"]:
        raise ValueError("Wrong video specialist. Use video I/O EMA 200k.")
    motion = root / "motion.pt"
    payload = torch.load(motion, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("format") != MOTION_FORMAT:
        raise ValueError("Use the exported motion.pt (see python -m seemo.checkpoints)")
    state = load_bridge(root / "bridge.pt")
    model = SeeMo(video, motion, root / "Cosmos3-Edge", root / "edge_dcp", payload)
    model.bridges.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval()


def export_video(source):
    """Read only the EMA adapters and projections from the original video DCP."""
    import json

    import yaml
    from torch.distributed.checkpoint import FileSystemReader, load_state_dict

    from .native import dcp_directory, phase1_delta_prefixes

    path = dcp_directory(source)
    digest = sha256(path / ".metadata")
    if digest != RECIPE["required_phase1_metadata_sha256"]:
        raise ValueError("Wrong video specialist")
    run = source.parent.parent
    mode = json.loads((run / "native_phase1_contract.json").read_text())["adaptation_mode"]
    if mode != "global_lora_video_io":
        raise ValueError("Expected video I/O and LoRA adaptation")
    cfg = yaml.safe_load((run / "config.yaml").read_text())["model"]["config"]
    saved = {
        k: cfg[k]
        for k in (
            "lora_rank",
            "lora_alpha",
            "lora_target_modules",
            "state_t",
            "action_io_projector_type",
            "enable_input_bias",
        )
    }
    saved["diffusion_expert_config"] = {
        k: cfg["diffusion_expert_config"][k]
        for k in (
            "enable_vision_modality_embeddings",
            "enable_media_modality_embedding",
            "enable_action_modality_embedding",
        )
    }
    saved["rectified_flow_training_config"] = {
        k: cfg["rectified_flow_training_config"][k]
        for k in (
            "loss_scale",
            "normalize_loss_by_active",
            "train_time_weight",
            "sample_level_loss_averaging",
        )
        if k in cfg["rectified_flow_training_config"]
    }
    prefixes = phase1_delta_prefixes({"adaptation_mode": mode})
    reader = FileSystemReader(str(path))
    state = {}
    for key, meta in reader.read_metadata().state_dict_metadata.items():
        if key.startswith("net_ema.") and (
            "lora_" in key or key.removeprefix("net_ema.").startswith(prefixes)
        ):
            state[key] = torch.empty(meta.size, dtype=meta.properties.dtype)
    if sum("lora_" in k for k in state) != 224:
        raise ValueError("Unexpected number of video LoRA tensors")
    load_state_dict(state, storage_reader=reader, no_dist=True)
    return {"source_metadata": digest, "config": saved, "adaptation_mode": mode, "state": state}


def export_motion(source):
    # Operator-only conversion. The optimizer/RNG pickle must be trusted.
    data = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    contract = data["contract"]
    for key in ("mean", "std"):
        if contract["motion_" + key] != sha256(ASSETS / (key + ".npy")):
            raise ValueError("Wrong motion normalization")
    if data["step"] != 200000:
        raise ValueError("Expected step 200000")
    keys = [
        "model_family",
        "hidden_size",
        "num_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "motion_dim",
        "motion_intermediate_size",
        "motion_layer_indices",
        "motion_attention_mode",
        "cross_attention_key_normalization",
        "cross_attention_value_normalization",
        "cross_attention_reasoner_rope",
        "text_packing",
        "motion_io_dtype",
        "motion_norm_dtype",
        "motion_self_attention_per_gap",
        "motion_self_attention_before_joint",
        "motion_representation",
        "motion_mean",
        "motion_std",
        "edge_dcp_metadata",
        "edge_model_index",
        "reasoner_k_norm_bypass",
        "reasoner_k_norm_trainable",
        "reasoner_v_norm_trainable",
        "reasoner_kv_projection",
    ]
    args = {name: data["args"][name] for name in RECIPE["motion_weights"]}
    args["joint_loss_mode"] = data["args"].get("joint_loss_mode", "centered")
    return {
        "format": MOTION_FORMAT,
        "step": data["step"],
        "args": args,
        "contract": {k: contract[k] for k in keys if k in contract},
        "motion_state": data["motion_state"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", type=Path, required=True, help="Video specialist checkpoints/iter_000200000"
    )
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument(
        "--trusted-motion",
        type=Path,
        required=True,
        help="Original trusted Phase 2 training pickle",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bridge = load_bridge(args.bridge)
    video = export_video(args.video)
    motion = export_motion(args.trusted_motion)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f).exists() for f in ("bridge.pt", "motion.pt", "video.pt")):
        parser.error("Choose a destination without existing exports")
    torch.save(
        {"format": BRIDGE_FORMAT, "source_sha256": BRIDGE_SHA, "bridges": bridge},
        args.output / "bridge.pt",
    )
    torch.save(video, args.output / "video.pt")
    torch.save(motion, args.output / "motion.pt")


if __name__ == "__main__":
    main()
