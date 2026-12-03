import jax
import jax.numpy as jnp
import numpy as np
import pytest

import openpi.models.pi0_config as pi0_config
from rtc import sampling


def test_prefix_weights_linear_matches_reference_docstring():
    w = sampling.get_prefix_weights(2, 6, 10, "linear")
    np.testing.assert_allclose(w, [1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0, 0, 0], atol=1e-6)


def test_prefix_weights_schedules():
    exp = np.asarray(sampling.get_prefix_weights(2, 6, 10, "exp"))
    np.testing.assert_allclose(exp[:2], 1.0, atol=1e-6)
    np.testing.assert_array_equal(exp[6:], 0.0)
    assert np.all(np.diff(exp[1:7]) <= 0)
    np.testing.assert_array_equal(sampling.get_prefix_weights(3, 10, 10, "zeros"), [1, 1, 1] + [0] * 7)
    np.testing.assert_array_equal(sampling.get_prefix_weights(3, 10, 10, "ones"), [1] * 10)
    # end < start: start is pushed down to end.
    np.testing.assert_array_equal(sampling.get_prefix_weights(5, 2, 10, "zeros"), [1, 1] + [0] * 8)
    # Traced start/end (as used by the policy) work too.
    w = jax.jit(lambda s, e: sampling.get_prefix_weights(s, e, 10, "linear"))(jnp.int32(2), jnp.int32(6))
    np.testing.assert_allclose(w, [1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0, 0, 0], atol=1e-6)


@pytest.fixture(scope="module")
def dummy_model():
    config = pi0_config.Pi0Config(
        paligemma_variant="dummy", action_expert_variant="dummy", pi05=True, action_horizon=8, action_dim=4
    )
    return config, config.create(jax.random.key(0))


def test_rtc_without_guidance_matches_plain_sampling(dummy_model):
    config, model = dummy_model
    obs = config.fake_obs(batch_size=2)
    noise = jax.random.normal(jax.random.key(1), (2, config.action_horizon, config.action_dim))
    plain = model.sample_actions(jax.random.key(2), obs, num_steps=4, noise=noise)
    rtc = sampling.sample_actions_rtc(
        model,
        jax.random.key(2),
        obs,
        prev_actions=jnp.zeros_like(noise),
        inference_delay=2,
        prefix_attention_horizon=6,
        max_guidance_weight=0.0,
        num_steps=4,
        noise=noise,
    )
    np.testing.assert_allclose(np.asarray(rtc), np.asarray(plain), atol=1e-4)


def test_rtc_guidance_pulls_prefix_towards_previous_chunk(dummy_model):
    config, model = dummy_model
    obs = config.fake_obs(batch_size=1)
    noise = jax.random.normal(jax.random.key(1), (1, config.action_horizon, config.action_dim))
    plain = np.asarray(model.sample_actions(jax.random.key(2), obs, num_steps=4, noise=noise))
    prev = plain + 0.5  # a chunk the new one should agree with on the prefix
    delay, horizon = 2, 8
    rtc = np.asarray(
        sampling.sample_actions_rtc(
            model,
            jax.random.key(2),
            obs,
            prev_actions=jnp.asarray(prev),
            inference_delay=delay,
            prefix_attention_horizon=horizon,
            prefix_attention_schedule="ones",
            max_guidance_weight=5.0,
            num_steps=4,
            noise=noise,
        )
    )
    assert rtc.shape == plain.shape
    assert np.all(np.isfinite(rtc))
    err_rtc = np.abs(rtc[:, :delay] - prev[:, :delay]).mean()
    err_plain = np.abs(plain[:, :delay] - prev[:, :delay]).mean()
    assert err_rtc < err_plain
