"""
One-time migration: convert one directory of old per-episode HDF5 files
(written by the pre-LeRobot my_retargeting_mujoco.py) into a LeRobotDataset
with the same feature schema the current recorder uses (lerobot_schema.py).

Old layout per file: observations/qpos, observations/qvel, action,
observations/images/<cam>, plus root attrs (scene, task_name, object_* for
the pick task). fps isn't stored in the files; pass the control_rate_hz the
data was recorded at (60 for everything collected so far).

Run (needs h5py + lerobot, e.g. the `lerobot` conda env):
  python example/vector_retargeting/migrate_hdf5_to_lerobot.py \
      data/sim_hmf_proto5_teleop/pick/good_58 data/lerobot/pick/good_58 --fps 60
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from lerobot_schema import build_features, build_video_encoder, object_frame_fields


def _attr_str(attrs, key: str) -> str | None:
    if key not in attrs:
        return None
    v = attrs[key]
    return v.decode() if isinstance(v, bytes) else str(v)


def object_info_from_attrs(attrs) -> dict | None:
    if "object_shape" not in attrs:
        return None
    return {
        "shape": _attr_str(attrs, "object_shape"),
        "size": np.asarray(attrs["object_size"], dtype=np.float32).tolist(),
        "position": np.asarray(attrs["object_position"], dtype=np.float32).tolist(),
        "yaw": float(attrs["object_yaw"]),
    }


def migrate_episode(path: Path, dataset: LeRobotDataset, task: str, camera_names: list[str]) -> int:
    with h5py.File(str(path), "r") as f:
        qpos = f["observations/qpos"][()]
        qvel = f["observations/qvel"][()]
        action = f["action"][()].astype(np.float32)
        images = {cam: f[f"observations/images/{cam}"] for cam in camera_names}  # read per frame below
        object_fields = object_frame_fields(object_info_from_attrs(f.attrs))

        n_steps = action.shape[0]
        for t in range(n_steps):
            frame = {
                "observation.state": np.concatenate([qpos[t], qvel[t]]).astype(np.float32),
                "action": action[t],
                "task": task,
                **object_fields,
            }
            for cam in camera_names:
                frame[f"observation.images.{cam}"] = images[cam][t]
            dataset.add_frame(frame)

    dataset.save_episode()
    return n_steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_dir", type=Path, help="directory of episode_*.hdf5 files")
    p.add_argument("output_root", type=Path, help="new LeRobotDataset root to create (must not exist)")
    p.add_argument("--fps", type=int, default=60, help="control_rate_hz the episodes were recorded at")
    p.add_argument("--task", default=None,
                   help="task string stored per frame (default: HDF5 attr task_name, else input_dir's parent name)")
    p.add_argument("--limit", type=int, default=None, help="only migrate the first N episodes (for a test run)")
    args = p.parse_args()

    episode_paths = sorted(args.input_dir.glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    if not episode_paths:
        raise SystemExit(f"no episode_*.hdf5 files found in {args.input_dir}")
    if args.limit is not None:
        episode_paths = episode_paths[: args.limit]

    with h5py.File(str(episode_paths[0]), "r") as f:
        camera_names = sorted(f["observations/images"].keys())
        state_dim = f["observations/qpos"].shape[1] + f["observations/qvel"].shape[1]
        action_dim = f["action"].shape[1]
        scene = _attr_str(f.attrs, "scene")
        task = args.task or _attr_str(f.attrs, "task_name") or args.input_dir.resolve().parent.name
    print(f"cameras={camera_names} state_dim={state_dim} action_dim={action_dim} scene={scene} task={task!r} fps={args.fps}")

    dataset = LeRobotDataset.create(
        repo_id=f"local/{args.output_root.name}",
        fps=args.fps,
        root=args.output_root,
        robot_type=scene,
        features=build_features(state_dim, action_dim, camera_names),
        rgb_encoder=build_video_encoder(),
    )
    if (args.input_dir / "command.txt").is_file():
        shutil.copy(args.input_dir / "command.txt", args.output_root / "command.txt")

    for i, path in enumerate(episode_paths):
        n_steps = migrate_episode(path, dataset, task, camera_names)
        print(f"[{i + 1}/{len(episode_paths)}] migrated {path.name} ({n_steps} steps)")

    dataset.finalize()
    print(f"done: {len(episode_paths)} episodes saved to {args.output_root}")


if __name__ == "__main__":
    main()
