"""Architecture of the bidirectional 200k release."""

import hashlib
from pathlib import Path

ASSETS = Path(__file__).with_name("assets")
HIDDEN_SIZE = 2048
NUM_JOINTS = 30
MOTION_DIM = 283
MOTION_INTERMEDIATE_SIZE = 3072
MOTION_LAYER_INDICES = (3, 7, 11, 15, 19, 23, 27)
MOTION_SELF_ATTENTION_PER_GAP = 0
MOTION_SELF_ATTENTION_AFTER_JOINT_LAYERS = ()
MOTION_SELF_ATTENTION_BEFORE_JOINT = False
MOTION_NORM_DTYPE = "bfloat16"
MOTION_IO_DTYPE = "float32"
MOTION_ATTENTION_MODE = "self_cross_final_hidden"
CROSS_ATTENTION_K_NORM = "rmsnorm"
CROSS_ATTENTION_V_NORM = "none"
CROSS_ATTENTION_REASONER_ROPE = True
REASONER_K_NORM_TRAINABLE = False
REASONER_V_NORM_TRAINABLE = False
REASONER_K_NORM_BYPASS = True
REASONER_KV_PROJECTION = "none"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


RECIPE = {
    "bridge_layers": [3, 7, 11, 15, 19, 23, 27],
    "bridge_parameterization": "mmdit",
    "conditioning_attention": "bidirectional",
    "clean_motion_timestep": "zero",
    "motion_weights": {
        "w_contact": 0.05,
        "w_feat": 1.0,
        "w_foot_height": 10.0,
        "w_foot_vel": 1.0,
        "w_joint": 1.0,
        "w_smooth": 5.0,
    },
    "tasks": {"motimg2video": 0.5, "video2motion": 0.5},
    "experiment": "mmdit_bidirectional_two_task5050_temporal_local_bf16_no_text_wv1_v1",
    "required_phase1_metadata_sha256": "b2b3374b8aa1f688dc73fabb78832889c9d3e4264299f20aa8aefbdcde4ecca8",
    "bridge_execution": {"backend": "grouped", "precision": "bf16_bridge"},
    "caption_policy": {"motimg2video": "empty", "video2motion": "empty"},
}
