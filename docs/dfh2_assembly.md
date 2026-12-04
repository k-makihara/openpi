# DFH2 Assembly server on this workstation

The host Conda environment `openpi-dfh2` loads `/home/umi-dev/openpi` and serves on
`127.0.0.1:8013`. Stop any other GPU policy server before starting it.

```bash
cd ~/openpi
bash scripts/run_dfh2_assembly.sh
```

Warm up and check synthetic requests in another terminal:

```bash
cd ~/openpi
~/miniconda3/envs/openpi-dfh2/bin/python scripts/check_dfh2_server.py
```

Start a fresh DFH2 GUI so its inference subprocess includes the measured-history update:

```bash
cd ~/deploy_for_hsr2
docker compose exec runner /entrypoint.sh ros2 run embodiment_eval_kit robot-deploy-gui \
  --config /workspace/ros2_ws/src/embodiment_eval_kit/config/ur_yubi_integ_openpi_assembly.yaml \
  --source real --server-port 8013
```

Select Playback rate **from config** to use 30 Hz. The default prompt is:

```text
In the deploy room, stabilize the Box-in-Box and pick the ECU, and assemble the ECU to the Box-in-Box
```

## Checkpoint and configuration

- Checkpoint: `/media/umi-dev/Extreme Pro/openpi/pi05_umi_original_dual_arm_relative_state_assemblyecu_room2207_20261201_hz30_h32_bs256_30k_29999/`.
- Existing config: `pi05_assemblyecu_room2207_20261124_hz30_h32_bs256_30k_224_gop12_29999`.
- Uses pi05, action horizon 32, padded action dimension 32, original UMI dual-arm relative state, history 4, downsample step 2, and relative targets.
- This is the repository's matching 30 Hz/32-step configuration, selected after the user rejected the initially supplied 60 Hz/64-step configuration. The checkpoint does not record its training config; the differing date/name cannot be independently verified from its metadata.
- Normalization is loaded explicitly from this checkpoint's `assets/dataset/norm_stats.json`, not the config's training dataset. State dimension is 98; unpadded action dimension is 20. No training dataset is needed to serve.

## Wire conversion

- DFH2 supplies measured left and right TCP histories in the common left-base frame, with capture-time poses and gripper history. The right TCP uses the configured inter-base transform.
- The server samples four history poses at 30 Hz using position interpolation and quaternion SLERP. It rejects missing, stale, mixed-episode, nonfinite, or non-normalized histories. It never replaces each arm's motion history with the inter-hand pose alone.
- UMI input state is left history 4×10, right history 4×10, and two inter-hand pose9 vectors: 98 values. Future sequence placeholders do not represent measured or predicted motion.
- UMI output order is left pose9/gripper, right pose9/gripper. Convert rotation6D (first two matrix columns, row-major) to XYZW; reorder to left pose7, right pose7, left/right grippers.
- Drop the t=0 row, yielding 31×16 anchor-relative targets for capture+1/30 s onward. DFH2 anchors each arm's result at its own measured TCP.
- RTC is disabled. Gripper mapping remains the user-approved provisional affine mapping: motor 0..0.8 rad ↔ source 5.52..6.28; output commands are clipped to motor limits.
- The left/right-base calibration, Home Pose, camera topics, and control mode settings inherit from the AIRoA Assembly config. This setup does not resolve the existing RTDE lead-limit stops or validate real motion.

## Validation (2026-12-03)

- Real checkpoint restore on RTX 5080, synthetic inference: 10.572 s first request, then 0.094/0.093 s; finite 31×16 output, normalized quaternions, bounded grippers, reset.
- DFH2 runner's installed WebsocketClientPolicy, config parser, action adapter, and anchored-pose conversion passed without ROS publishers.
- Adapter tests: 7 passed. DFH2 measured-history tests: 9 passed.
- `pip check`: no broken requirements. Installed versions are in `requirements.dfh2-tested.txt`.
- No robot motion commands were sent. The temporary verification server was stopped; launch manually with the commands above.

The environment was cloned from the working `airoa0` environment, then this checkout and
its `packages/openpi-client` were installed editable. Missing OpenPI dependencies were
installed separately; the AIRoA environment was not modified.
