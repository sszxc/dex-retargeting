"""
LeRobotDataset feature schema shared by my_retargeting_mujoco.py (live teleop
recording) and migrate_hdf5_to_lerobot.py (one-time conversion of the old
per-episode HDF5 files), so both produce schema-identical datasets.

observation.state = [qpos[joint_indices], qvel[joint_indices]] (same content the
old HDF5 `observations/qpos`+`qvel` held), action = [mocap_pos, mocap_quat, ctrl]
(or just ctrl without wrist mocap), one video stream per recording camera. The
former per-episode object attrs (pick task) are repeated on every frame as
`object_*` features; tasks without a randomized object store NaN there.
"""

from __future__ import annotations

import numpy as np
from lerobot.configs.video import RGBEncoderConfig

from runtime_config import SHAPE_SIZE_LEN

IMG_WIDTH, IMG_HEIGHT = 640, 480
# libsvtav1 crf=30 g=2: LeRobot's own defaults, spelled out so a lerobot upgrade can't change them.
VIDEO_CRF = 30

OBJECT_SHAPE_NAMES = list(SHAPE_SIZE_LEN)  # object_shape_id == index into this list
OBJECT_FEATURES = {"object_shape_id": 1, "object_size": 3, "object_position": 3, "object_yaw": 1}


def build_video_encoder() -> RGBEncoderConfig:
    return RGBEncoderConfig(vcodec="libsvtav1", pix_fmt="yuv420p", g=2, crf=VIDEO_CRF)


def build_features(state_dim: int, action_dim: int, camera_names: list[str]) -> dict:
    n_q = state_dim // 2
    features = {
        "observation.state": {
            "dtype": "float32", "shape": (state_dim,),
            "names": [f"qpos_{i}" for i in range(n_q)] + [f"qvel_{i}" for i in range(state_dim - n_q)],
        },
        "action": {
            "dtype": "float32", "shape": (action_dim,),
            "names": [f"action_{i}" for i in range(action_dim)],
        },
    }
    for cam in camera_names:
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": (IMG_HEIGHT, IMG_WIDTH, 3),
            "names": ["height", "width", "channels"],
        }
    for name, dim in OBJECT_FEATURES.items():
        features[name] = {"dtype": "float32", "shape": (dim,), "names": None}
    return features


def object_frame_fields(object_info: dict | None) -> dict[str, np.ndarray]:
    """Per-frame values for OBJECT_FEATURES from `_apply_random_object_shape`'s info
    dict (keys shape/size/position/yaw); all NaN when the task has no such object."""
    if object_info is None:
        return {name: np.full(dim, np.nan, dtype=np.float32) for name, dim in OBJECT_FEATURES.items()}
    size = np.zeros(3, dtype=np.float32)
    raw_size = np.asarray(object_info["size"], dtype=np.float32)
    size[: raw_size.shape[0]] = raw_size  # shapes have 1-3 size components, zero-pad to 3
    return {
        "object_shape_id": np.array([float(OBJECT_SHAPE_NAMES.index(object_info["shape"]))], dtype=np.float32),
        "object_size": size,
        "object_position": np.asarray(object_info["position"], dtype=np.float32),
        "object_yaw": np.array([object_info["yaw"]], dtype=np.float32),
    }
