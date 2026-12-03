"""Robot-free tests for the ordinary UMI server's scheduled-prefix RTC protocol."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scripts import serve_policy as server
from openpi.policies import umi_original_policy as umi
from openpi.policies.umi_rtc import scheduled_prefix_actions


class CapturingPolicy:
    metadata = {'rtc': {}}
    def __init__(self):
        self.reset_count = 0
        self.inputs = None
        self.transform = umi.UmiOriginalDualArmRelativeStateInputs(
            history_steps=4, action_horizon_steps=32, action_pose_target='relative')
    def reset(self):
        self.reset_count += 1
    def infer(self, obs):
        self.inputs = obs
        inputs = dict(obs)
        if 'rtc/previous_actions' in obs:
            inputs['actions'] = obs['rtc/previous_actions']
        transformed = self.transform(inputs)
        return {'actions': transformed['actions']}


def observation():
    anchor = np.r_[[1., 2., 3.], Rotation.from_euler('z', .7).as_quat()]
    obs = {f'{arm}_pose_seq': np.tile(anchor, (4, 1)) for arm in ('left', 'right')}
    for arm in ('left', 'right'):
        obs[f'{arm}_gripper_seq'] = np.full(4, 5.9)
        obs[f'{arm}_image'] = np.zeros((16, 16, 3), dtype=np.uint8)
    obs['prompt'] = 'assemble'
    return obs


def wrapped(rtc_enabled=True):
    base = CapturingPolicy()
    spec = server.UmiServeSpec(server.UmiActionMode.RELATIVE, server.UmiImageLayout.DOUBLE_CURRENT, 4, 32, 2)
    return base, server.UmiOriginalDualArmIOPolicy(base, serve_spec=spec, rtc_enabled=rtc_enabled)


def test_prefix_reanchors_and_survives_padded_future_transform():
    base, policy = wrapped()
    obs = observation()
    prefix = {}
    for arm in ('left', 'right'):
        poses = np.tile(obs[f'{arm}_pose_seq'][-1], (32, 1))
        poses[:, 0] += np.arange(32) * .001
        prefix[arm] = {'pose': poses, 'gripper': np.linspace(5.7, 6., 32)}
    request = {'prefix': prefix, 'delay_steps': 14, 'prefix_steps': 28}
    result = policy.infer({**obs, 'umi_rtc': request})
    for arm in ('left', 'right'):
        np.testing.assert_allclose(result[f'{arm}_arm']['pose'][:, :3], prefix[arm]['pose'][:, :3], atol=1e-6)
        np.testing.assert_allclose(result[f'{arm}_arm']['gripper'], prefix[arm]['gripper'], atol=1e-6)
    assert base.inputs['rtc/inference_delay'] == 14
    assert policy.metadata['umi_rtc_protocol'] == 'scheduled_prefix_v1'
    policy.infer({**obs, 'umi_rtc': {}})
    assert 'rtc/previous_actions' not in base.inputs
    assert base.reset_count == 2


def test_both_sides_must_enable_rtc_and_normal_mode_still_works():
    _, policy = wrapped()
    with pytest.raises(ValueError, match='scheduled-prefix'):
        policy.infer(observation())
    _, ordinary = wrapped(False)
    with pytest.raises(ValueError, match='disabled'):
        ordinary.infer({**observation(), 'umi_rtc': {}})
    assert ordinary.infer(observation())['actions'].shape == (32, 20)


def test_invalid_prefix_rejected():
    obs = observation()
    prefix = {arm: {'pose': np.zeros((32, 7)), 'gripper': np.ones(32)} for arm in ('left', 'right')}
    with pytest.raises(ValueError, match='quaternion'):
        scheduled_prefix_actions({'prefix': prefix, 'delay_steps': 14, 'prefix_steps': 28}, obs,
                                 history_steps=4, action_horizon=32)


def test_user_config_and_rtc_cli_resolve_without_loading_weights():
    args = server.tyro.cli(server.Args, args=[
        '--umi-original-dual-arm-io', '--port', '8001', '--use-rtc', 'policy:checkpoint',
        '--policy.config', 'pi05_umi_original_dual_arm_relative_state_hz30_h32_bs512_100k_assemblyecu_all_tasked_20260917_20260918_20261002_merged',
        '--policy.dir', '/home/makihara/openpi/ckpt_tmc/pi05_umi_original_dual_arm_relative_state_hz30_h32_bs512_100k_room2204_6days_plus_5sources_91000'])
    assert args.use_rtc and args.port == 8001
    spec = server._resolve_umi_serve_spec(args)
    assert spec.action_mode == server.UmiActionMode.RELATIVE
    assert spec.history_steps == 4 and spec.action_horizon_steps == 32
