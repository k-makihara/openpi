"""Policy wrapper that applies real-time chunking to an openpi ``Policy`` (JAX models only)."""

import dataclasses
import time
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi.models import model as _model
from openpi.policies import policy as _policy
from rtc import sampling

# Optional per-request overrides (popped from the observation dict before the input transforms).
EXECUTED_STEPS_KEY = "rtc/executed_steps"
INFERENCE_DELAY_KEY = "rtc/inference_delay"


@dataclasses.dataclass(frozen=True)
class RtcConfig:
    """Real-time chunking parameters, in units of control steps (actions)."""

    # Actions executed from each chunk before the next inference is requested. Used as the default
    # shift of the previous chunk; the client can override it per request with "rtc/executed_steps".
    execute_horizon: int = 25
    # Control steps that elapse between sending the observation and receiving the new chunk. The first
    # `inference_delay` actions of the new chunk are frozen to the previous chunk (the robot executes
    # them while waiting). Override per request with "rtc/inference_delay".
    inference_delay: int = 2
    # Actions (from the chunk start) that are softly matched to the previous chunk. None ->
    # action_horizon - execute_horizon (the part of the previous chunk that is still valid).
    prefix_attention_horizon: int | None = None
    prefix_attention_schedule: sampling.PrefixAttentionSchedule = "exp"
    max_guidance_weight: float = 5.0
    num_steps: int = 10


class RtcPolicy(_base_policy.BasePolicy):
    """Runs ``policy`` with RTC: keeps the last chunk and guides the next one to agree with it.

    The previous chunk is kept in the client action space (after the output transforms) and pushed
    through the policy's input transforms again as ``"actions"``, so delta/normalized action spaces
    are handled by the same transforms as during training. The first call (and the call after
    ``reset()``) uses plain sampling.
    """

    def __init__(self, policy: _policy.Policy, config: RtcConfig | None = None):
        if policy._is_pytorch_model:  # noqa: SLF001
            raise NotImplementedError("RtcPolicy supports JAX models only.")
        self._policy = policy
        self._config = config or RtcConfig()
        model = policy._model  # noqa: SLF001
        if not isinstance(model, _model.BaseModel) or not hasattr(model, "embed_suffix"):
            raise TypeError("RtcPolicy requires a flow-matching Pi0 / Pi05 model.")
        self._action_horizon = model.action_horizon
        self._prefix_attention_horizon = (
            self._config.prefix_attention_horizon
            if self._config.prefix_attention_horizon is not None
            else self._action_horizon - self._config.execute_horizon
        )
        if not 0 <= self._prefix_attention_horizon <= self._action_horizon:
            raise ValueError(f"prefix_attention_horizon must be in [0, {self._action_horizon}]")
        self._prev_actions: np.ndarray | None = None

        graphdef, state = nnx.split(model)
        cfg = self._config

        def sample(state, rng, observation, prev_actions, inference_delay, prefix_attention_horizon):
            return sampling.sample_actions_rtc(
                nnx.merge(graphdef, state),
                rng,
                observation,
                prev_actions=prev_actions,
                inference_delay=inference_delay,
                prefix_attention_horizon=prefix_attention_horizon,
                prefix_attention_schedule=cfg.prefix_attention_schedule,
                max_guidance_weight=cfg.max_guidance_weight,
                num_steps=cfg.num_steps,
            )

        jitted = jax.jit(sample)
        self._sample = lambda *args: jitted(state, *args)

    @property
    def config(self) -> RtcConfig:
        return self._config

    @property
    def metadata(self) -> dict[str, Any]:
        return {**self._policy.metadata, "rtc": dataclasses.asdict(self._config)}

    @override
    def reset(self) -> None:
        self._prev_actions = None
        self._policy.reset()

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        obs = dict(obs)
        executed_steps = int(obs.pop(EXECUTED_STEPS_KEY, self._config.execute_horizon))
        inference_delay = int(obs.pop(INFERENCE_DELAY_KEY, self._config.inference_delay))

        supplied_previous = obs.pop("rtc/previous_actions", None)
        prefix_horizon = int(obs.pop("rtc/prefix_attention_horizon", self._prefix_attention_horizon))
        if supplied_previous is not None:
            previous = np.asarray(supplied_previous, dtype=np.float32)
            if previous.shape != (self._action_horizon, self._policy._model.action_dim) and previous.shape != (self._action_horizon, 20):
                raise ValueError("Invalid RTC previous action shape")
            if not np.isfinite(previous).all():
                raise ValueError("RTC previous actions must be finite")
            self._prev_actions = previous
            executed_steps = 0
        if not 0 <= inference_delay <= prefix_horizon <= self._action_horizon:
            raise ValueError("RTC requires 0 <= delay <= prefix horizon <= action horizon")

        # 初回だけ通常推論
        if self._prev_actions is None:
            outputs = self._policy.infer(obs)
            self._prev_actions = np.array(outputs["actions"])
            return outputs

        prev_actions = shift_chunk(self._prev_actions, executed_steps)
        inputs = jax.tree.map(lambda x: x, obs)
        inputs["actions"] = prev_actions
        inputs = self._policy._input_transform(inputs)  # noqa: SLF001
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        prev_model_actions = inputs.pop("actions")
        observation = _model.Observation.from_dict(inputs)
        self._policy._rng, sample_rng = jax.random.split(self._policy._rng)  # noqa: SLF001

        # RTCサンプリング
        start_time = time.monotonic()
        actions = self._sample(
            sample_rng,
            observation,
            prev_model_actions,
            jnp.int32(inference_delay),
            jnp.int32(prefix_horizon),
        )
        outputs = {"state": inputs["state"], "actions": actions}
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        model_time = time.monotonic() - start_time

        outputs = self._policy._output_transform(outputs)  # noqa: SLF001
        self._prev_actions = np.array(outputs["actions"])
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs


def shift_chunk(actions: np.ndarray, executed_steps: int) -> np.ndarray:
    """Drops the first ``executed_steps`` actions and pads with zeros so the chunk starts at 'now'."""
    executed_steps = int(np.clip(executed_steps, 0, len(actions)))
    if executed_steps == 0:
        return np.array(actions)
    return np.concatenate([actions[executed_steps:], np.zeros_like(actions[:executed_steps])], axis=0)
