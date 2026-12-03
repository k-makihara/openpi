import jax
import numpy as np

from openpi import transforms as _transforms
import openpi.models.pi0_config as pi0_config
from openpi.policies import policy as _policy
from rtc import policy as _rtc_policy


def test_shift_chunk():
    chunk = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.testing.assert_array_equal(_rtc_policy.shift_chunk(chunk, 0), chunk)
    shifted = _rtc_policy.shift_chunk(chunk, 1)
    np.testing.assert_array_equal(shifted[:3], chunk[1:])
    np.testing.assert_array_equal(shifted[3], 0)
    np.testing.assert_array_equal(_rtc_policy.shift_chunk(chunk, 10), np.zeros_like(chunk))


class _ToModelInputs(_transforms.DataTransformFn):
    """Minimal stand-in for a robot input transform (keeps 'actions' when present, as LeRobotInputs does)."""

    def __call__(self, data: dict) -> dict:
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        out = {
            "image": dict.fromkeys(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), image),
            "image_mask": dict.fromkeys(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"), np.True_),
            "state": np.asarray(data["state"], dtype=np.float32),
            "tokenized_prompt": np.zeros((config_max_token_len(),), dtype=np.int32),
            "tokenized_prompt_mask": np.ones((config_max_token_len(),), dtype=bool),
        }
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], dtype=np.float32)
        return out


class _CopyActions(_transforms.DataTransformFn):
    """Real configs have Unnormalize here; AbsoluteActions needs a writable array."""

    def __call__(self, data: dict) -> dict:
        return {**data, "actions": np.array(data["actions"])}


def config_max_token_len() -> int:
    return 16


def _make_policy():
    config = pi0_config.Pi0Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        pi05=True,
        action_horizon=8,
        action_dim=4,
        max_token_len=config_max_token_len(),
    )
    model = config.create(jax.random.key(0))
    delta_mask = np.array([True, True, True, False])
    policy = _policy.Policy(
        model,
        transforms=[_ToModelInputs(), _transforms.DeltaActions(delta_mask)],
        output_transforms=[_CopyActions(), _transforms.AbsoluteActions(delta_mask)],
        sample_kwargs={"num_steps": 3},
    )
    return config, policy


def test_rtc_policy_keeps_and_shifts_previous_chunk():
    config, policy = _make_policy()
    rtc = _rtc_policy.RtcPolicy(
        policy, _rtc_policy.RtcConfig(execute_horizon=3, inference_delay=1, num_steps=3, max_guidance_weight=5.0)
    )
    obs = {"state": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)}

    first = rtc.infer(obs)
    assert first["actions"].shape == (config.action_horizon, config.action_dim)
    prev = first["actions"].copy()

    # Second call: previous chunk shifted by execute_horizon, actions aligned in absolute space.
    second = rtc.infer({**obs, _rtc_policy.EXECUTED_STEPS_KEY: 3, _rtc_policy.INFERENCE_DELAY_KEY: 1})
    assert second["actions"].shape == (config.action_horizon, config.action_dim)
    assert np.all(np.isfinite(second["actions"]))
    assert "infer_ms" in second["policy_timing"]
    assert rtc.metadata["rtc"]["execute_horizon"] == 3
    assert not np.allclose(second["actions"], prev)

    rtc.reset()
    third = rtc.infer(obs)
    assert third["actions"].shape == (config.action_horizon, config.action_dim)


def test_external_prefix_is_not_shifted_and_is_transformed_for_current_state():
    _, policy = _make_policy()
    rtc = _rtc_policy.RtcPolicy(policy, _rtc_policy.RtcConfig(execute_horizon=3, inference_delay=1))
    captured = {}
    def sample(rng, observation, previous, delay, horizon):
        captured.update(previous=np.asarray(previous), delay=int(delay), horizon=int(horizon))
        return previous
    rtc._sample = sample
    state = np.array([.1, .2, .3, .4], dtype=np.float32)
    previous = np.arange(32, dtype=np.float32).reshape(8, 4)
    result = rtc.infer({'state': state, 'rtc/previous_actions': previous,
                        'rtc/inference_delay': 2, 'rtc/prefix_attention_horizon': 6})
    expected = previous.copy()
    expected[:, :3] -= state[:3]
    np.testing.assert_allclose(captured['previous'][0], expected)
    np.testing.assert_allclose(result['actions'], previous, atol=1e-6)
    assert captured['delay'] == 2 and captured['horizon'] == 6
    rtc.reset()
    assert rtc._prev_actions is None
