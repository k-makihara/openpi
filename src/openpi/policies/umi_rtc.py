"""Convert scheduled absolute UMI targets into the current observation's action frame."""
import numpy as np
from openpi.policies.umi_original_policy import _relative_pose9d


def scheduled_prefix_actions(request, obs, *, history_steps, action_horizon):
    anchors = {}
    for arm in ('left', 'right'):
        history = np.asarray(obs[f'{arm}_pose_seq'], dtype=np.float32)
        if history.shape != (history_steps, 7) or not np.isfinite(history).all():
            raise ValueError('RTC requires finite pose history with exactly history_steps poses')
        if np.any(np.linalg.norm(history[:, 3:], axis=1) < 1e-8):
            raise ValueError('RTC history contains a zero quaternion')
        anchors[arm] = history[-1]
    prefix = request.get('prefix')
    if prefix is None:
        return None
    delay, matched = int(request['delay_steps']), int(request['prefix_steps'])
    if not 0 <= delay <= matched <= action_horizon:
        raise ValueError('RTC requires 0 <= delay_steps <= prefix_steps <= action_horizon')
    actions = []
    for arm in ('left', 'right'):
        poses = np.asarray(prefix[arm]['pose'], dtype=np.float32)
        gripper = np.asarray(prefix[arm]['gripper'], dtype=np.float32)
        if poses.shape != (action_horizon, 7) or gripper.shape != (action_horizon,):
            raise ValueError('RTC scheduled prefix has incorrect shape')
        if not np.isfinite(poses).all() or not np.isfinite(gripper).all():
            raise ValueError('RTC scheduled prefix must be finite')
        if np.any(np.linalg.norm(poses[:, 3:], axis=1) < 1e-8):
            raise ValueError('RTC prefix contains a zero quaternion')
        relative = np.asarray([_relative_pose9d(anchors[arm], pose) for pose in poses])
        actions.append(np.concatenate([relative, gripper[:, None]], axis=1))
    return np.concatenate(actions, axis=1).astype(np.float32)
