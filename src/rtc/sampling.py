"""
Guided flow sampling for real-time chunking (RTC), 
based on https://www.pi.website/research/real_time_chunking
Flow matchingサンプリングの各ステップで速度場を補正
"""

from typing import Literal

import einops
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.shared import array_typing as at

PrefixAttentionSchedule = Literal["linear", "exp", "ones", "zeros"]


def get_prefix_weights(
    start: int | at.Int[at.Array, ""],
    end: int | at.Int[at.Array, ""],
    total: int,
    schedule: PrefixAttentionSchedule,
) -> at.Float[at.Array, " total"]:
    """Per-action weights of the previous chunk (same as the kinetix reference).

    With start=2, end=6, total=10 and the linear schedule the output is
    ``1 1 4/5 3/5 2/5 1/5 0 0 0 0``: actions before ``start`` are frozen to the previous chunk,
    actions in ``[start, end)`` are matched with decreasing weight, actions from ``end`` are free.
    If ``end < start``, ``start`` is pushed down to ``end``.
    """
    start = jnp.minimum(start, end)
    idx = jnp.arange(total)
    if schedule == "ones":
        w = jnp.ones(total)
    elif schedule == "zeros":
        w = (idx < start).astype(jnp.float32)
    elif schedule in ("linear", "exp"):
        w = jnp.clip((start - 1 - idx) / (end - start + 1) + 1, 0, 1)
        if schedule == "exp":
            w = w * jnp.expm1(w) / (jnp.e - 1)
    else:
        raise ValueError(f"Invalid schedule: {schedule}")
    return jnp.where(idx >= end, 0.0, w)


def sample_actions_rtc(
    model: _pi0.Pi0,
    rng: at.KeyArrayLike,
    observation: _model.Observation,
    *,
    prev_actions: at.Float[at.Array, "b ah ad"],
    inference_delay: int | at.Int[at.Array, ""],
    prefix_attention_horizon: int | at.Int[at.Array, ""],
    prefix_attention_schedule: PrefixAttentionSchedule = "exp",
    max_guidance_weight: float = 5.0,
    num_steps: int = 10,
    noise: at.Float[at.Array, "b ah ad"] | None = None,
) -> _model.Actions:
    """``Pi0.sample_actions`` with RTC guidance towards ``prev_actions`` (model/normalized space).

    ``prev_actions`` must already be aligned with the current time step (shift it by the number of
    actions executed since it was generated and pad with zeros). ``inference_delay`` and
    ``prefix_attention_horizon`` may be traced integers so that they can change without recompiling.
    """
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, model.action_horizon, model.action_dim))

    # Prefix (images + language) is processed once and cached, exactly as in Pi0.sample_actions.
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    weights = get_prefix_weights(
        inference_delay, prefix_attention_horizon, model.action_horizon, prefix_attention_schedule
    )
    weights = weights[None, :, None]

    def velocity(x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        return model.action_out_proj(suffix_out[:, -model.action_horizon :])

    def step(_, carry):
        x_t, time = carry

        def denoiser(x):
            v = velocity(x, time)
            # Clean-action estimate: x_t = (1 - tau) * actions + tau * noise and v = noise - actions.
            return x - time * v, v

        x_0_hat, vjp_fun, v_t = jax.vjp(denoiser, x_t, has_aux=True)
        error = (prev_actions - x_0_hat) * weights
        correction = vjp_fun(error)[0]
        # Guidance weight from the paper, with tau = 1 - t. At tau = 1 (pure noise) the weight is the maximum.
        inv_r2 = ((1 - time) ** 2 + time**2) / time**2
        c = jnp.nan_to_num(time / (1 - time), posinf=max_guidance_weight)
        guidance_weight = jnp.minimum(c * inv_r2, max_guidance_weight)
        # v points from actions towards noise, so the correction (which moves x_0_hat towards prev_actions) is subtracted.
        v_guided = v_t - guidance_weight * correction
        return x_t + dt * v_guided, time + dt

    x_0, _ = jax.lax.fori_loop(0, num_steps, step, (noise, 1.0))
    return x_0
