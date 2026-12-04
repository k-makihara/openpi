"""DFH2 measured TCP history to original UMI relative-state inference."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def resample_pose(times, poses, query):
    poses = np.asarray(poses, dtype=float)
    if poses.shape != (len(times), 7) or not np.isfinite(poses).all():
        raise ValueError('Expected finite pose history [N,7]')
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-4):
        raise ValueError('Pose quaternions must be normalized XYZW')
    xyz = np.stack([np.interp(query, times, poses[:, i]) for i in range(3)], axis=1)
    return np.c_[xyz, Slerp(times, Rotation.from_quat(poses[:, 3:]))(query).as_quat()].astype(np.float32)


class Dfh2UmiPolicy:
    def __init__(self, policy, *, hz=30, horizon=32, history=4, prompt='', identity=None):
        self.policy, self.hz, self.horizon, self.history, self.prompt = policy, hz, horizon, history, prompt
        self.metadata = dict(model='OpenPI pi05 original UMI', protocol='dfh2', mock=False,
                             action_dim=16, rotation_format='xyzw', action_mode='anchored_delta',
                             umi_input_mode='dual_arm', umi_action_mode='relative',
                             umi_action_horizon_steps=horizon-1, action_hz=hz,
                             umi_history_steps=history, supports_reset=True,
                             gripper_mapping='provisional endpoint affine mapping', **(identity or {}))

    def reset(self):
        self.policy.reset()

    def infer(self, obs):
        if 'rtc_prior' in obs or 'umi_rtc' in obs:
            raise ValueError('This adapter requires RTC disabled')
        if not np.isclose(obs['controller_frequency_hz'], self.hz):
            raise ValueError('controller_frequency_hz must match model rate')
        h = obs['proprio_observations']
        if h['episode_id'] != obs['episode_id']:
            raise ValueError('History belongs to a different episode')
        stamp = float(obs['observation_timestamp'])
        past = np.asarray(h['timestamps'], dtype=float)
        if (past.ndim != 1 or not len(past) or not np.isfinite(past).all()
                or not np.isfinite(stamp) or np.any(np.diff(past) <= 0) or np.any(past >= stamp)):
            raise ValueError('Expected increasing, strictly past timestamps')
        times = np.r_[past, stamp]
        if np.any(np.diff(times) > 3 / self.hz + 1e-6):
            raise ValueError("Measured history contains a gap longer than three model periods")
        query = stamp - np.arange(self.history-1, -1, -1) / self.hz
        if times[0] > query[0]:
            raise ValueError('Insufficient measured history; wait for fresh TCP observations')
        current = h.get('current_root_poses')
        if current is None:
            raise ValueError('Current measured TCP poses are missing')
        grips = np.asarray(h['gripper'], dtype=float)
        now_grips = np.asarray(obs['observation/joint_states'], dtype=float)
        if grips.shape != (len(past), 2) or now_grips.shape != (2,):
            raise ValueError('Expected left/right grippers')
        grips = np.vstack([grips, now_grips])
        if not np.isfinite(grips).all():
            raise ValueError('Nonfinite grippers')
        wire = {'prompt': obs.get('prompt') or self.prompt}
        for i, side in enumerate(('left', 'right')):
            poses = np.vstack([np.asarray(h[f'{side}_root_pose']), current[side]])
            hist = resample_pose(times, poses, query)
            # Training sequences contain history followed by t=0..H-1; future rows are input placeholders.
            wire[f'{side}_pose_seq'] = np.vstack([hist, np.tile(hist[-1], (self.horizon, 1))])
            g = 5.52 + np.interp(query, times, grips[:, i]) * (6.28-5.52)/0.8
            wire[f'{side}_gripper_seq'] = np.r_[g, np.repeat(g[-1], self.horizon)].astype(np.float32)
            wire[f'{side}_image'] = np.asarray(obs[f'observation/image/hand_{side}'], dtype=np.uint8)
        raw = np.asarray(self.policy.infer(wire)['actions'], dtype=float)
        if raw.shape != (self.horizon, 20) or not np.isfinite(raw).all():
            raise ValueError(f'Invalid policy output: {raw.shape}')
        parts = []
        for start in (0, 10):
            a = raw[:, start:start+9]
            u, v = a[:, [3, 5, 7]], a[:, [4, 6, 8]]
            un = np.linalg.norm(u, axis=1, keepdims=True)
            if np.any(un < 1e-6):raise ValueError('Degenerate rotation6D')
            u = u/un; v = v - (u*v).sum(axis=1, keepdims=True)*u
            vn = np.linalg.norm(v, axis=1, keepdims=True)
            if np.any(vn < 1e-6):raise ValueError('Degenerate rotation6D')
            v = v/vn
            q = Rotation.from_matrix(np.stack([u, v, np.cross(u,v)], axis=2)).as_quat()
            parts.append(np.c_[a[:, :3], q])
        gripper = np.clip((raw[:, [9,19]]-5.52)*.8/(6.28-5.52), 0, .8)
        return {'actions': np.c_[parts[0], parts[1], gripper][1:].astype(np.float32)}
