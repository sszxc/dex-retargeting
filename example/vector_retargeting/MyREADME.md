## `my_retargeting_mujoco.py` User Guide

```mermaid
flowchart TD
    subgraph W[Worker Process]
        A[Hand Sensor Input<br/>webcam / leap_motion / test_sine]
        B[Retargeting Optimizer<br/>vector / position / dexpilot / joint]
        C[Queue Message<br/>]
        Q[(multiprocessing.Queue maxsize=4<br/>newest-state semantics)]
        A --human hand pose--> B --robot hand pose--> C --hand_qpos / wrist / keypoint --> Q
    end

    subgraph M[Main Process]
        I[Load Runtime Config and Init MuJoCo]
        L[Main Loop<br/>consume latest queue message<br/>at control_rate_hz]
        P[Apply Control to MuJoCo]
        V[MuJoCo Simulation + Primary Viewer]
        S[Secondary Viewer Processes]
        R[Optional Rerun Debug Stream]
        I --> L --> P --> V
        V --> S
        L -.optional.-> R
    end

    Q -- newest message --> L

    subgraph K[Keyboard Events]
        K1[s: start recording]
        K2[e: stop and save episode]
        K3[r: randomize scene + discard unsaved buffer]
        K4[space: assist_near_object<br/>nudge root_position_offset]
        K5[q: quit]
    end
    K --> L

    subgraph D[LeRobotDataset Recording]
        D1["observation.state = qpos + qvel"]
        D2["action = mocap pose + ctrl"]
        D3["observation.images.<camera> (mp4)"]
        D4["object_* per-frame metadata"]
    end
    V -.optional.-> D
```

This demo runs a full loop:
**real-time sensing -> retargeting -> MuJoCo control/viewing -> optional LeRobotDataset recording**.

TL;DR: `python example/vector_retargeting/my_retargeting_mujoco.py --runtime-config-path src/dex_retargeting/configs/my/teleop_hmf_hand_proto5_release_right_ur7e_joint.yml --dataset-dir path/to/dateset/output`

---

### 1. What this script does

- **Input sources (`sensor.input_source`)**
  - `webcam`: MediaPipe hand tracking
  - `leap_motion`: Leap SDK hand tracking
  - `test_sine`: no camera, generates sine-sweep test qpos
- **Retargeting**
  - Modes: `single_left | single_right | bimanual`
  - Optimizers: `vector | position | dexpilot | joint` (`dex` is accepted and mapped to `dexpilot`)
- **Control output**
  - Finger controls always written into `data.ctrl[finger_ctrl_indices]`
  - Wrist/root can be controlled by mocap (`mocap.wrist_mocap=true`) or by root ctrl indices
- **Recording**
  - Save episodes into one LeRobotDataset (v3.0: parquet + AV1 mp4 per camera), see section 5
- **Visualization**
  - MuJoCo passive viewer (by default, launches two viewers for stereoscopic vision; number controlled via `--viewer-count`)
  - Optional Rerun debug stream (`sensor.rerun_enabled=true`)

---

### 2. Runtime architecture

1. Main process:
   - loads runtime YAML
   - starts MuJoCo model + viewer(s)
   - applies control at `simulation.control_rate_hz`
   - handles keyboard events + recording
2. Worker process (`retarget_worker.py`):
   - polls sensor
   - retargets active hands
   - writes a latest-state dict into `multiprocessing.Queue`
3. Main loop consumes the newest queue message and applies control through `MujocoHandController.apply`.

---

### 3. Queue message contract from worker

The worker always emits a dict with fixed keys; missing hand observations are `None`.

- Left side:
  - `hand_left_qpos`
  - `wrist_left_pos`
  - `wrist_left_quat` (`wxyz`)
  - `wrist_left_rot` (`3x3` rotation matrix)
  - `keypoint_left_3d` (`21x3` if available)
- Right side:
  - `hand_right_qpos`
  - `wrist_right_pos`
  - `wrist_right_quat`
  - `wrist_right_rot`
  - `keypoint_right_3d`

`simulation.control_hand` (`left` or `right`) decides which side is applied to MuJoCo control.

---

### 4. How to run

#### 4.1 Basic launch

```bash
python example/vector_retargeting/my_retargeting_mujoco.py --runtime-config-path example/vector_retargeting/runtime_config_example.yml
```

For honda hand project:
```bash
python example/vector_retargeting/my_retargeting_mujoco.py --runtime-config-path src/dex_retargeting/configs/my/teleop_hmf_hand_proto5_release_right_ur7e_joint.yml --dataset-dir data/sim_hmf_proto5_teleop/basketball
```

#### 4.2 Useful CLI flags (from `tyro.cli(main)`)

- `--runtime-config-path`: runtime YAML path
- `--dataset-dir`: dataset output root (default `data/lerobot`)
- `--viewer-count`: number of passive viewer processes (default `2`)

#### 4.3 Keyboard controls

- `s` (or `--start-key`): start recording current episode
- `e` (or `--stop-key`): stop and save episode
- `r`: randomize object/goal (and discard unsaved current episode buffer)
- `space`: apply assist move (nudges `root_position_offset` toward object when control hand is detected)
- `q`: quit

---

### 5. Recording output format

Each run creates one `LeRobotDataset` (HuggingFace `lerobot` v3.0 layout: `meta/`,
`data/*.parquet`, `videos/<camera>/*.mp4`) in a timestamp folder under `--dataset-dir`,
plus `command.txt` (launch command snapshot). Every `e` press appends one episode; the
dataset is finalized on quit (`q` / Ctrl-C) -- an unsaved in-progress episode is discarded.
Feature schema (shared with `migrate_hdf5_to_lerobot.py`, defined in `lerobot_schema.py`):

- `observation.state`: `[qpos[joint_indices], qvel[joint_indices]]`, float32
- `action`: `[mocap_pos(3), mocap_quat(4), ctrl]` with `mocap.wrist_mocap`, else just `ctrl`
- `observation.images.<camera_name>`: 640x480 RGB video (libsvtav1, crf 30)
- `object_shape_id` / `object_size` / `object_position` / `object_yaw`: the pick task's
  randomized object, repeated on every frame (NaN for tasks without it)
- `task`: `simulation.task_name` (falls back to the scene XML stem); `robot_type` in
  `meta/info.json` is the scene XML stem; `fps` = `control_rate_hz`

Old per-episode HDF5 runs were converted with
`python example/vector_retargeting/migrate_hdf5_to_lerobot.py <hdf5_dir> data/lerobot/<task>/<name> --fps 60`.

Notes:

- If XML defines cameras, they are used (or filtered by `simulation.camera_names`).
- If XML has no camera, script records one fallback camera named `default`.
- In `wrist_mocap=true` mode, `/action` is `[mocap_pos(3), mocap_quat(4), ctrl(...)]`; otherwise `/action` is `ctrl`.
- If `simulation.joint_indices` is set, recorded qpos/qvel are sliced by those indices.

---

### 6. Runtime config reference (actual current schema)

Top-level blocks:

```yaml
sensor:
retargeting:
simulation:
```

#### 6.1 `sensor`

- `input_source`: `webcam | leap_motion | test_sine`
- `webcam.index`: camera index (used when `webcam`)
- `camera2table`: required `3x3` transform matrix
- `rerun_enabled`: enable Rerun debug logging

#### 6.2 `retargeting`

- `mode`: `single_left | single_right | bimanual`
- Active hand config must include:
  - `urdf_path`
  - `optimizer`
- `optimizer` can be:
  - string form: `optimizer: vector`
  - dict form:

```yaml
optimizer:
  type: vector
  params:
    ...
```

Minimal structure:

```yaml
retargeting:
  mode: single_left
  left:
    urdf_path: "..."
    add_dummy_free_joint: true
    optimizer:
      type: vector
      params: {}
  right: {}
```

#### 6.3 `simulation`

Core:

- `mj_xml_path`: XML file path or directory (if directory, first `*.xml` is used)
- `startup_keyframe`: optional MJCF keyframe name loaded at startup
- `control_hand`: `left | right`
- `root_ctrl_indices`: length must be `6`
- `finger_ctrl_indices`: non-empty list
- `root_position_offset`: length `3`
- `wrist_rotation_offset_rpy`: optional `[roll, pitch, yaw]` in radians
  - parsed as fixed-axis `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`
- `control_rate_hz`: must be `> 0`
- `joint_indices`: optional qpos/qvel indices for recording
- `camera_names`: optional camera whitelist for recording

Mocap:

- `mocap.wrist_mocap`: bool
- `mocap.mocap_body_name` or `mocap.mocap_id`

Reset/randomization/assist:

- `random_obj_goal`: list of targets
  - each target: `{name, type: body|site, position_ranges: [[xmin,xmax],[ymin,ymax],[zmin,zmax]]}`
- `task_reset_joint`: `{enabled, name, value}`
- `assist_near_object`:
  - `gain`
  - `max_step_m`
  - `palm_body_name`
  - `obj_body_name`
  - `preset_offset_xyz`

Viewer:

- `viewer_camera` (optional): `lookat`, `azimuth`, `elevation`, `distance`

Socket publish (see section 8):

- `socket_publish.enabled`: bool, default `false`
- `socket_publish.host` / `socket_publish.port`: UDP destination, default `127.0.0.1:6001`

Important compatibility note:

- `simulation.wrist_rotation_calib_matrix` and `simulation.root_rotation_offset_euler_zyx` are **rejected** by current parser.
- Use `simulation.wrist_rotation_offset_rpy` instead.

---

### 7. Optimizer snippets

Only optimizer blocks are shown below.

#### 7.1 Vector

```yaml
optimizer:
  type: vector
  params:
    target_origin_link_names: ["wrist", "wrist", "wrist", "wrist"]
    target_task_link_names: ["link_15.0_tip", "link_11.0_tip", "link_7.0_tip", "link_3.0_tip"]
    target_link_human_indices: [[0, 0, 0, 0], [4, 8, 12, 16]]
    scaling_factor: 1.6
    low_pass_alpha: 0.2
```

#### 7.2 Position

```yaml
optimizer:
  type: position
  params:
    target_joint_names: null
    target_link_names: ["link_15.0_tip", "link_11.0_tip", "link_7.0_tip", "link_3.0_tip"]
    target_link_human_indices: [4, 8, 12, 16]
    scaling_factor: 1.6
    low_pass_alpha: 0.5
```

#### 7.3 DexPilot

```yaml
optimizer:
  type: dexpilot
  params:
    wrist_link_name: "wrist"
    finger_tip_link_names: ["link_15.0_tip", "link_11.0_tip", "link_7.0_tip", "link_3.0_tip"]
    scaling_factor: 1.6
    low_pass_alpha: 0.2
```

#### 7.4 Joint

```yaml
optimizer:
  type: joint
  params:
    low_pass_alpha: 1
```

---

### 8. Live UDP state publishing (wrist pose + finger joint angles)

When `simulation.socket_publish.enabled: true`, the main loop broadcasts one UDP/JSON
datagram per control tick (`control_rate_hz`, e.g. 60 Hz) with the `control_hand`'s
**actual simulated** state -- same values used for dataset recording, not the raw
pre-physics retargeting command:

- wrist pose: `data.mocap_pos` / `data.mocap_quat` (post `root_position_offset` /
  `wrist_rotation_offset_rpy` calibration)
- finger joint angles: `data.qpos` (post-physics), read via `finger_ctrl_indices`

Payload schema (one JSON object per datagram):

```json
{
  "t": 1735000000.123,
  "sim_time": 12.345,
  "hand": "right",
  "wrist_pos": [x, y, z],
  "wrist_quat_wxyz": [w, x, y, z],
  "joint_names": ["RHand_I1Z_joint", "...", "RHand_T3Y_joint"],
  "joint_angles": [/* radians, same order as joint_names */]
}
```

Config:

```yaml
simulation:
  socket_publish:
    enabled: true
    host: 127.0.0.1
    port: 6001
```

Subscribing (any environment, stdlib only -- no dex_retargeting/mujoco/numpy needed):

```bash
python example/vector_retargeting/state_subscriber_example.py --port 6001
```

#### 8.1 Reading from another machine on the LAN

UDP `sendto` targets whatever address is in `socket_publish.host` -- `127.0.0.1` never
leaves the publishing machine, so cross-machine needs two changes:

1. **Point the publisher at the receiving machine.** On the publishing machine, find
   the receiving machine's LAN IP (e.g. `hostname -I` / `ip addr` on Linux,
   `ipconfig` on Windows), then set it in the yml:

   ```yaml
   simulation:
     socket_publish:
       enabled: true
       host: 192.168.1.50   # the *receiving* machine's LAN IP, not the publisher's
       port: 6001
   ```

   To reach *every* machine on the subnet without hardcoding one IP, set `host` to
   the subnet's broadcast address instead (e.g. `192.168.1.255`, or `255.255.255.255`
   for the limited broadcast) -- the publisher socket already has `SO_BROADCAST`
   enabled, so this works out of the box.

2. **Open the port on the receiving machine.** `state_subscriber_example.py` binds to
   `0.0.0.0:<port>` by default (all interfaces, so it works whether the sender is
   local or remote) -- but the OS firewall on the receiving machine must still allow
   inbound UDP on that port, e.g. on Ubuntu: `sudo ufw allow 6001/udp`.

Then run the subscriber as usual on the receiving machine:

```bash
python state_subscriber_example.py --port 6001
```

---

### 9. Troubleshooting

- Active hand missing `urdf_path` or `optimizer` -> config validation fails.
- `wrist_mocap=true` but wrist not moving -> check mocap body exists and is a mocap body, or set valid `mocap_id`.
- `space` assist appears ineffective -> ensure `assist_near_object` body names match MuJoCo body names and control hand is currently detected.
