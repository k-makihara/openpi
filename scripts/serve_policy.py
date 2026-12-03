import dataclasses
import enum
import json
import logging
import pathlib
import re
import socket

import numpy as np
import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.policies import umi_original_policy as _umi_original_policy
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str
    # Training config name. If omitted, resolve it from a local checkpoint hierarchy.
    config: str | None = None


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


class UmiActionMode(enum.Enum):
    AUTO = "auto"
    DELTA = "delta"
    RELATIVE = "relative"


class UmiImageLayout(enum.Enum):
    AUTO = "auto"
    DOUBLE_CURRENT = "double_current"
    THIRD_SLOT_ONLY = "third_slot_only"
    PREV_CURRENT_THIRD_SLOT = "prev_current_third_slot"


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    # Scheduled-prefix RTC for dual-arm relative-state UMI checkpoints (JAX only).
    use_rtc: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)

    # If true, use right-arm UMI original absolute-state input and post-process outputs into absolute poses.
    umi_original_right_io: bool = False
    # If true, use dual-arm UMI original absolute-state input and post-process outputs into absolute poses.
    umi_original_dual_arm_io: bool = False
    # How to interpret predicted pose actions when converting back to absolute poses.
    umi_action_mode: UmiActionMode = UmiActionMode.AUTO
    # How input images should be prepared for UMI original right-arm models.
    umi_image_layout: UmiImageLayout = UmiImageLayout.AUTO


@dataclasses.dataclass(frozen=True)
class UmiServeSpec:
    action_mode: UmiActionMode
    image_layout: UmiImageLayout
    history_steps: int
    action_horizon_steps: int
    downsample_step: int


def _rot6d_to_rotmat(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float32).reshape(6)
    a1 = np.asarray([rot6d[0], rot6d[2], rot6d[4]], dtype=np.float32)
    a2 = np.asarray([rot6d[1], rot6d[3], rot6d[5]], dtype=np.float32)
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    a2_orth = a2 - np.dot(b1, a2) * b1
    b2 = a2_orth / (np.linalg.norm(a2_orth) + 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def _rotmat_to_quat_xyzw(rotmat: np.ndarray) -> np.ndarray:
    m = np.asarray(rotmat, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float32)
    return q / (np.linalg.norm(q) + 1e-8)


def _pose7_to_transform(pose7: np.ndarray) -> np.ndarray:
    pose7 = np.asarray(pose7, dtype=np.float32)
    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = _umi_original_policy._quat_to_rotmat(pose7[3:7])
    tf[:3, 3] = pose7[:3]
    return tf


def _transform_to_pose7(tf: np.ndarray) -> np.ndarray:
    pos = tf[:3, 3].astype(np.float32)
    quat = _rotmat_to_quat_xyzw(tf[:3, :3])
    return np.concatenate([pos, quat], axis=0).astype(np.float32)


def _pose9_to_transform(pose9: np.ndarray) -> np.ndarray:
    pose9 = np.asarray(pose9, dtype=np.float32)
    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = _rot6d_to_rotmat(pose9[3:9])
    tf[:3, 3] = pose9[:3]
    return tf


class UmiOriginalRightIOPolicy(_policy.BasePolicy):
    """Wrapper for right-arm UMI original models.

    Inputs are absolute pose7/gripper histories.
    Outputs include raw relative actions and integrated absolute targets.
    """

    def __init__(self, policy: _policy.BasePolicy, *, serve_spec: UmiServeSpec):
        self._policy = policy
        self._metadata = {
            **getattr(policy, "metadata", {}),
            "umi_action_mode": serve_spec.action_mode.value,
            "umi_image_layout": serve_spec.image_layout.value,
            "umi_history_steps": serve_spec.history_steps,
            "umi_action_horizon_steps": serve_spec.action_horizon_steps,
            "downsample_step": serve_spec.downsample_step,
        }
        self._serve_spec = serve_spec
        self._prev_right_image: np.ndarray | None = None

    def _fit_sequence_length(self, seq: np.ndarray, expected: int, *, name: str) -> np.ndarray:
        seq = np.asarray(seq)
        if seq.shape[0] == expected:
            return seq
        if seq.shape[0] > expected:
            return seq[:expected]
        if seq.shape[0] == 0:
            raise ValueError(f"{name} must contain at least 1 step.")
        pad = np.repeat(seq[-1:], expected - seq.shape[0], axis=0)
        return np.concatenate([seq, pad], axis=0)

    def _prepare_right_image(self, obs: dict) -> np.ndarray:
        layout = self._serve_spec.image_layout
        if "right_image_seq" in obs:
            return np.asarray(obs["right_image_seq"], dtype=np.uint8)
        if "right_image_history" in obs:
            return np.asarray(obs["right_image_history"], dtype=np.uint8)

        right_image = np.asarray(obs["right_image"], dtype=np.uint8)
        if layout != UmiImageLayout.PREV_CURRENT_THIRD_SLOT:
            return right_image

        if "right_image_prev" in obs:
            prev_image = np.asarray(obs["right_image_prev"], dtype=np.uint8)
        elif self._prev_right_image is not None:
            prev_image = self._prev_right_image
        else:
            prev_image = right_image

        self._prev_right_image = right_image.copy()
        return np.stack([prev_image, right_image], axis=0)

    def infer(self, obs: dict) -> dict:
        right_image = self._prepare_right_image(obs)
        input_seq_len = self._serve_spec.history_steps + self._serve_spec.action_horizon_steps
        # Online inference only has history. The old training transform also expects
        # future slots, but those are only used to build supervision targets, not the
        # model observation. Repeat the latest observation to satisfy the transform.
        right_pose_seq = self._fit_sequence_length(
            np.asarray(obs.get("right_pose_seq", obs.get("pose_seq")), dtype=np.float32),
            input_seq_len,
            name="right_pose_seq",
        )
        right_gripper_seq = self._fit_sequence_length(
            np.asarray(obs.get("right_gripper_seq", obs.get("gripper_seq")), dtype=np.float32).reshape(-1, 1),
            input_seq_len,
            name="right_gripper_seq",
        ).reshape(-1)

        raw_obs = {
            "left_image": np.asarray(obs.get("left_image", obs["right_image"]), dtype=np.uint8),
            "right_image": right_image,
            "pose_seq": right_pose_seq,
            "gripper_seq": right_gripper_seq,
        }
        if "prompt" in obs:
            raw_obs["prompt"] = obs["prompt"]

        raw = self._policy.infer(raw_obs)
        actions = np.asarray(raw["actions"], dtype=np.float32)

        current_pose = right_pose_seq[-1]
        current_gripper = _umi_original_policy._forward_fill_zeros(right_gripper_seq)[-1]

        current_tf = _pose7_to_transform(current_pose)
        anchor_tf = current_tf.copy()
        abs_pose_seq = []
        abs_gripper_seq = []
        for action in actions:
            target_tf = _pose9_to_transform(action[:9])
            if self._serve_spec.action_mode == UmiActionMode.DELTA:
                current_tf = current_tf @ target_tf
                abs_tf = current_tf
            else:
                abs_tf = anchor_tf @ target_tf
            abs_pose_seq.append(_transform_to_pose7(abs_tf))
            current_gripper = float(action[9])
            abs_gripper_seq.append(current_gripper)

        return {
            "right_arm": {
                "pose": np.asarray(abs_pose_seq, dtype=np.float32),
                "gripper": np.asarray(abs_gripper_seq, dtype=np.float32),
            },
            "actions": actions,
            "umi_action_mode": self._serve_spec.action_mode.value,
            "umi_image_layout": self._serve_spec.image_layout.value,
            "policy_timing": raw.get("policy_timing", {}),
        }

    def reset(self) -> None:
        self._prev_right_image = None
        self._policy.reset()

    @property
    def metadata(self) -> dict:
        return self._metadata


class UmiOriginalDualArmIOPolicy(_policy.BasePolicy):
    """Wrapper for dual-arm UMI original models.

    Inputs are absolute pose7/gripper histories for both arms.
    Outputs include raw relative actions and integrated absolute targets for both arms.
    """

    def __init__(self, policy: _policy.BasePolicy, *, serve_spec: UmiServeSpec, rtc_enabled: bool = False):
        self._rtc_enabled = rtc_enabled
        self._policy = policy
        self._metadata = {
            **getattr(policy, "metadata", {}),
            "umi_action_mode": serve_spec.action_mode.value,
            "umi_history_steps": serve_spec.history_steps,
            "umi_action_horizon_steps": serve_spec.action_horizon_steps,
            "downsample_step": serve_spec.downsample_step,
            "umi_input_mode": "dual_arm",
        }
        if rtc_enabled:
            self._metadata["umi_rtc_protocol"] = "scheduled_prefix_v1"
        self._serve_spec = serve_spec

    def _fit_sequence_length(self, seq: np.ndarray, expected: int, *, name: str) -> np.ndarray:
        seq = np.asarray(seq)
        if seq.shape[0] == expected:
            return seq
        if seq.shape[0] > expected:
            return seq[-expected:]
        if seq.shape[0] == 0:
            raise ValueError(f"{name} must contain at least 1 step.")
        pad = np.repeat(seq[-1:], expected - seq.shape[0], axis=0)
        return np.concatenate([seq, pad], axis=0)

    def infer(self, obs: dict) -> dict:
        left_image = np.asarray(obs["left_image"], dtype=np.uint8)
        right_image = np.asarray(obs["right_image"], dtype=np.uint8)
        input_seq_len = self._serve_spec.history_steps + self._serve_spec.action_horizon_steps
        left_pose_seq = self._fit_sequence_length(
            np.asarray(obs["left_pose_seq"], dtype=np.float32),
            input_seq_len,
            name="left_pose_seq",
        )
        right_pose_seq = self._fit_sequence_length(
            np.asarray(obs["right_pose_seq"], dtype=np.float32),
            input_seq_len,
            name="right_pose_seq",
        )
        left_gripper_seq = self._fit_sequence_length(
            np.asarray(obs["left_gripper_seq"], dtype=np.float32).reshape(-1, 1),
            input_seq_len,
            name="left_gripper_seq",
        ).reshape(-1)
        right_gripper_seq = self._fit_sequence_length(
            np.asarray(obs["right_gripper_seq"], dtype=np.float32).reshape(-1, 1),
            input_seq_len,
            name="right_gripper_seq",
        ).reshape(-1)

        raw_obs = {
            "left_image": left_image,
            "right_image": right_image,
            "left_pose_seq": left_pose_seq,
            "right_pose_seq": right_pose_seq,
            "left_gripper_seq": left_gripper_seq,
            "right_gripper_seq": right_gripper_seq,
        }
        if "prompt" in obs:
            raw_obs["prompt"] = obs["prompt"]

        if self._rtc_enabled:
            from openpi.policies.umi_rtc import scheduled_prefix_actions
            # Explicit request-local state prevents warmup/episode/client leakage.
            self._policy.reset()
            if "umi_rtc" not in obs:
                raise ValueError("RTC requires the scheduled-prefix UMI client (policy.rtc_enabled: true)")
            request = obs["umi_rtc"]
            prefix_actions = scheduled_prefix_actions(
                request, obs, history_steps=self._serve_spec.history_steps,
                action_horizon=self._serve_spec.action_horizon_steps,
            )
            if prefix_actions is not None:
                raw_obs["rtc/previous_actions"] = prefix_actions
                raw_obs["rtc/inference_delay"] = int(request["delay_steps"])
                raw_obs["rtc/prefix_attention_horizon"] = int(request["prefix_steps"])
        elif "umi_rtc" in obs:
            raise ValueError("Client requested RTC, but server --use-rtc is disabled")

        raw = self._policy.infer(raw_obs)
        actions = np.asarray(raw["actions"], dtype=np.float32)

        left_actions = actions[:, :10]
        right_actions = actions[:, 10:20]

        left_current_tf = _pose7_to_transform(left_pose_seq[-1])
        right_current_tf = _pose7_to_transform(right_pose_seq[-1])
        left_anchor_tf = left_current_tf.copy()
        right_anchor_tf = right_current_tf.copy()
        left_current_gripper = _umi_original_policy._forward_fill_zeros(left_gripper_seq)[-1]
        right_current_gripper = _umi_original_policy._forward_fill_zeros(right_gripper_seq)[-1]

        left_abs_pose_seq = []
        right_abs_pose_seq = []
        left_abs_gripper_seq = []
        right_abs_gripper_seq = []
        for left_action, right_action in zip(left_actions, right_actions, strict=True):
            left_target_tf = _pose9_to_transform(left_action[:9])
            right_target_tf = _pose9_to_transform(right_action[:9])

            if self._serve_spec.action_mode == UmiActionMode.DELTA:
                left_current_tf = left_current_tf @ left_target_tf
                right_current_tf = right_current_tf @ right_target_tf
                left_abs_tf = left_current_tf
                right_abs_tf = right_current_tf
            else:
                left_abs_tf = left_anchor_tf @ left_target_tf
                right_abs_tf = right_anchor_tf @ right_target_tf

            left_abs_pose_seq.append(_transform_to_pose7(left_abs_tf))
            right_abs_pose_seq.append(_transform_to_pose7(right_abs_tf))
            left_current_gripper = float(left_action[9])
            right_current_gripper = float(right_action[9])
            left_abs_gripper_seq.append(left_current_gripper)
            right_abs_gripper_seq.append(right_current_gripper)

        return {
            "left_arm": {
                "pose": np.asarray(left_abs_pose_seq, dtype=np.float32),
                "gripper": np.asarray(left_abs_gripper_seq, dtype=np.float32),
            },
            "right_arm": {
                "pose": np.asarray(right_abs_pose_seq, dtype=np.float32),
                "gripper": np.asarray(right_abs_gripper_seq, dtype=np.float32),
            },
            "actions": actions,
            "umi_action_mode": self._serve_spec.action_mode.value,
            "policy_timing": raw.get("policy_timing", {}),
        }

    def reset(self) -> None:
        self._policy.reset()

    @property
    def metadata(self) -> dict:
        return self._metadata


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def _resolve_checkpoint_config(checkpoint: Checkpoint) -> _config.TrainConfig:
    if checkpoint.config is not None:
        return _config.get_config(checkpoint.config)

    checkpoint_path = pathlib.Path(checkpoint.dir).expanduser()
    candidates: list[str] = []
    if checkpoint_path.name.isdigit():
        candidates.append(checkpoint_path.parent.parent.name)
        candidates.append(re.sub(r"_20\d{6}_\d{6}$", "", checkpoint_path.parent.name))
    candidates.extend([checkpoint_path.name, checkpoint_path.parent.name])

    for candidate in dict.fromkeys(candidates):
        try:
            train_config = _config.get_config(candidate)
        except ValueError:
            continue
        checkpoint.config = candidate
        logging.info("Resolved training config '%s' from checkpoint path", candidate)
        return train_config

    raise ValueError(
        "Could not resolve a registered training config from checkpoint path "
        f"'{checkpoint.dir}'. Register it with "
        f"'python scripts/register_umi_checkpoint_config.py --checkpoint-dir {checkpoint.dir}', "
        "or pass --policy.config explicitly."
    )


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _resolve_checkpoint_config(args.policy), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def _resolve_umi_serve_spec(args: Args) -> UmiServeSpec:
    action_mode = args.umi_action_mode
    image_layout = args.umi_image_layout
    history_steps = 4
    action_horizon_steps = 16
    downsample_step = 1

    if isinstance(args.policy, Checkpoint):
        train_config = _resolve_checkpoint_config(args.policy)
        data_config = train_config.data

        if action_mode == UmiActionMode.AUTO:
            action_pose_target = getattr(data_config, "action_pose_target", "delta")
            action_mode = UmiActionMode.RELATIVE if action_pose_target == "relative" else UmiActionMode.DELTA

        if image_layout == UmiImageLayout.AUTO:
            if isinstance(data_config, _config.LeRobotUmiOriginalRightPrevCurrentThirdSlotDataConfig):
                image_layout = UmiImageLayout.PREV_CURRENT_THIRD_SLOT
            elif isinstance(data_config, _config.LeRobotUmiOriginalRightThirdSlotDataConfig):
                image_layout = UmiImageLayout.THIRD_SLOT_ONLY
            else:
                image_layout = UmiImageLayout.DOUBLE_CURRENT

        history_steps = int(getattr(data_config, "history_steps", history_steps))
        action_horizon_steps = int(getattr(data_config, "action_horizon_steps", action_horizon_steps))
        downsample_step = int(getattr(data_config, "downsample_step", downsample_step))

        if args.umi_original_dual_arm_io:
            checkpoint_state_dim = _read_local_checkpoint_norm_dim(args.policy.dir, "state")
            expected_state_dim = 20 * history_steps + 18
            if checkpoint_state_dim is not None and checkpoint_state_dim != expected_state_dim:
                raise ValueError(
                    "Dual-arm UMI TrainConfig/checkpoint mismatch: "
                    f"config history_steps={history_steps} produces state_dim={expected_state_dim}, "
                    f"but checkpoint normalization stats use state_dim={checkpoint_state_dim}. "
                    "Use the TrainConfig that was used to train this checkpoint."
                )

    if action_mode == UmiActionMode.AUTO:
        action_mode = UmiActionMode.DELTA
    if image_layout == UmiImageLayout.AUTO:
        image_layout = UmiImageLayout.DOUBLE_CURRENT

    logging.info(
        "Resolved UMI serve spec: action_mode=%s image_layout=%s history_steps=%s action_horizon_steps=%s downsample_step=%s%s",
        action_mode.value,
        image_layout.value,
        history_steps,
        action_horizon_steps,
        downsample_step,
        f" from config={args.policy.config}" if isinstance(args.policy, Checkpoint) else "",
    )
    return UmiServeSpec(
        action_mode=action_mode,
        image_layout=image_layout,
        history_steps=history_steps,
        action_horizon_steps=action_horizon_steps,
        downsample_step=downsample_step,
    )


def _read_local_checkpoint_norm_dim(checkpoint_dir: str, key: str) -> int | None:
    if "://" in checkpoint_dir:
        return None
    stats_paths = sorted(pathlib.Path(checkpoint_dir).expanduser().glob("assets/*/norm_stats.json"))
    if len(stats_paths) != 1:
        return None
    payload = json.loads(stats_paths[0].read_text(encoding="utf-8"))
    norm_stats = payload.get("norm_stats", payload)
    stats = norm_stats.get(key)
    if not isinstance(stats, dict):
        return None
    values = stats.get("q01", stats.get("mean"))
    if values is None:
        return None
    return int(np.asarray(values).shape[-1])


def main(args: Args) -> None:
    if args.umi_original_right_io and args.umi_original_dual_arm_io:
        raise ValueError("Only one of umi_original_right_io and umi_original_dual_arm_io can be enabled.")

    serve_spec = None
    if args.umi_original_right_io or args.umi_original_dual_arm_io:
        serve_spec = _resolve_umi_serve_spec(args)

    if args.use_rtc:
        if not args.umi_original_dual_arm_io or serve_spec.action_mode != UmiActionMode.RELATIVE:
            raise ValueError("--use-rtc requires --umi-original-dual-arm-io with relative actions")
        train_config = _resolve_checkpoint_config(args.policy) if isinstance(args.policy, Checkpoint) else None
        if train_config is None or not isinstance(train_config.data, _config.LeRobotUmiOriginalDualArmRelativeStateDataConfig):
            raise ValueError("--use-rtc requires a dual-arm relative-state UMI checkpoint")

    policy = create_policy(args)
    if args.use_rtc:
        from rtc.policy import RtcPolicy, RtcConfig
        policy = RtcPolicy(policy, RtcConfig(execute_horizon=0, inference_delay=0))
        logging.info("Enabled UMI scheduled-prefix RTC")
    if args.umi_original_right_io:
        assert serve_spec is not None
        policy = UmiOriginalRightIOPolicy(policy, serve_spec=serve_spec)
    if args.umi_original_dual_arm_io:
        assert serve_spec is not None
        policy = UmiOriginalDualArmIOPolicy(policy, serve_spec=serve_spec, rtc_enabled=args.use_rtc)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
