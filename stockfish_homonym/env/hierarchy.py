"""Hierarchical strategic selection and daily tactical allocation wrappers.

All selections are represented as stable security IDs.  The wrappers delegate
portfolio accounting to one ``DynamicSP100Env`` instance, so the two policies
never own separate account states.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import gymnasium as gym
import gin
import numpy as np
from gymnasium import spaces
from stockfish_homonym.rl.envs.exploration import ExplorationWrapper, register_exploration

from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights
from stockfish_homonym.risk_limits import (
    DEFAULT_DAILY_GROSS_ENTRY_CAP_USD,
    DEFAULT_STARTING_CAPITAL_USD,
    MAX_GROSS_LEVERAGE,
)


def selected_ids_from_mask(mask, slot_ids, eligible) -> frozenset[str]:
    """Resolve a slot mask to eligible stable IDs at the decision timestamp."""
    action = np.asarray(mask).reshape(-1)
    valid = np.asarray(eligible, dtype=bool).reshape(-1)
    if len(action) != len(slot_ids) or len(valid) != len(slot_ids):
        raise ValueError("selection mask, slot IDs, and eligibility must align")
    if not np.isfinite(action.astype(float)).all():
        raise ValueError("selection action must be finite")
    return frozenset(
        str(sid) for sid, bit, ok in zip(slot_ids, action, valid)
        if sid and ok and bit >= 0.5
    )


def equal_weight_action(selected_mask, exposure: float, capacity: int = 128) -> np.ndarray:
    """Encode a target exposure equally across selected names for the existing decoder."""
    selected = np.asarray(selected_mask, dtype=bool).reshape(-1)
    if len(selected) != capacity:
        raise ValueError(f"expected a {capacity}-slot selection")
    exposure = float(np.clip(exposure, 0.0, 1.0))
    action = np.zeros(capacity + 1, dtype=np.float32)
    if not selected.any() or exposure <= 0:
        return action
    action[1:][selected] = 1.0
    # The existing decoder computes exposure from cash preference and mean
    # eligible-stock preference.  These settings produce the requested value.
    action[0] = (1.0 - exposure) / exposure if exposure >= 0.5 else 1.0
    if exposure < 0.5:
        action[1:][selected] = exposure / (1.0 - exposure)
    return action


def mask_allocator_action(action, selected_mask, capacity: int = 128) -> np.ndarray:
    """Zero preferences outside an approved, currently eligible slot mask."""
    result = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    selected = np.asarray(selected_mask, dtype=bool).reshape(-1)
    if result.shape != (capacity + 1,) or selected.shape != (capacity,):
        raise ValueError("allocator action or manager selection has the wrong shape")
    result = np.clip(np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    result[1:] *= selected
    if not selected.any():
        result[:] = 0.0
    return result


def _cap_action_exposure(action, slot_ids, eligible_mask, max_exposure: float,
                         capacity: int) -> np.ndarray:
    """Scale a masked allocator action while preserving relative stock weights."""
    result = mask_allocator_action(action, eligible_mask, capacity)
    _, weights = hierarchical_cash_equity_weights(
        result, slot_ids, eligible_mask, capacity=capacity,
    )
    current_exposure = float(sum(weights.values()))
    maximum = float(np.clip(max_exposure, 0.0, MAX_GROSS_LEVERAGE))
    if current_exposure <= maximum + 1e-9:
        return result
    capped = np.zeros(capacity + 1, dtype=np.float32)
    if maximum <= 0.0 or current_exposure <= 0.0:
        return capped

    eligible_count = int(np.asarray(eligible_mask, dtype=bool).sum())
    if eligible_count == 0:
        return capped
    scores = np.zeros(capacity, dtype=np.float64)
    slot_by_id = {sid: index for index, sid in enumerate(slot_ids) if sid}
    for sid, weight in weights.items():
        if sid in slot_by_id:
            scores[slot_by_id[sid]] = float(weight) / current_exposure
    mean_score = float(scores.sum()) / eligible_count
    cash_score = mean_score * (1.0 - maximum) / maximum
    scale = max(1.0, float(scores.max(initial=0.0)), cash_score)
    capped[0] = cash_score / scale
    capped[1:] = (scores / scale).astype(np.float32)
    return capped


def _manager_observation(env: DynamicSP100Env, selection: frozenset[str], days_left: int, cycle: int):
    obs = env._obs()
    slots = env._ordered_slots(env._index)
    stock = np.zeros((env.capacity, 12), dtype=np.float32)
    stock[:, :11] = obs["stock_features"]
    stock[:, 11] = np.asarray([sid in selection if sid else False for sid in slots], dtype=np.float32)
    global_features = np.r_[obs["global_features"], days_left / max(cycle, 1)].astype(np.float32)
    return {
        **obs,
        "stock_features": stock,
        "global_features": global_features,
        "previous_selection": stock[:, 11].astype(np.int8),
        "manager_days_remaining": np.asarray([days_left], dtype=np.int16),
    }


class ManagerCycleEnv(gym.Env):
    """One MultiBinary manager decision followed by H daily equal-weight steps."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        market: DynamicSP100Env,
        *,
        cycle_days: int = 5,
        exposure: float = 0.75,
        daily_gamma: float = 0.99,
        target_selection_count: int | None = None,
        allocator: Callable | None = None,
        daily_entry_cap_usd: float = DEFAULT_DAILY_GROSS_ENTRY_CAP_USD,
        starting_capital_usd: float = DEFAULT_STARTING_CAPITAL_USD,
    ):
        super().__init__()
        if cycle_days < 1:
            raise ValueError("cycle_days must be positive")
        self.market = market
        self.cycle_days = int(cycle_days)
        self.exposure = float(np.clip(exposure, 0, 1))
        self.daily_gamma = float(daily_gamma)
        if (not np.isfinite(daily_entry_cap_usd) or daily_entry_cap_usd <= 0.0
                or not np.isfinite(starting_capital_usd) or starting_capital_usd <= 0.0):
            raise ValueError("daily entry cap and starting capital must be finite and positive")
        self.daily_entry_cap_usd = float(daily_entry_cap_usd)
        self.starting_capital_usd = float(starting_capital_usd)
        if target_selection_count is not None and int(target_selection_count) < 1:
            raise ValueError("target_selection_count must be positive when supplied")
        self.target_selection_count = (
            None if target_selection_count is None else int(target_selection_count)
        )
        self.allocator = allocator
        self.action_space = spaces.MultiBinary(market.capacity)
        self.observation_space = spaces.Dict({
            "stock_features": spaces.Box(-8, 8, (market.capacity, 12), np.float32),
            "security_ids": market.observation_space["security_ids"],
            "active_mask": market.observation_space["active_mask"],
            "price_valid_mask": market.observation_space["price_valid_mask"],
            "trade_eligible_mask": market.observation_space["trade_eligible_mask"],
            "global_features": spaces.Box(-8, 8, (10,), np.float32),
            "previous_selection": spaces.Box(0, 1, (market.capacity,), np.int8),
            "manager_days_remaining": spaces.Box(0, self.cycle_days, (1,), np.int16),
        })
        self.selection: frozenset[str] = frozenset()
        self.days_left = self.cycle_days

    @property
    def manager_discount(self) -> float:
        """Cycle-level discount matching a single daily gamma over H steps."""
        return self.daily_gamma ** self.cycle_days

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.market.reset(seed=seed, options=options)
        self.selection = frozenset()
        self.days_left = self.cycle_days
        if hasattr(self.allocator, "reset"):
            self.allocator.reset()
        return _manager_observation(self.market, self.selection, self.days_left, self.cycle_days), info

    def step(self, action):
        slots = self.market._ordered_slots(self.market._index)
        before = self.market._obs()
        self.selection = selected_ids_from_mask(action, slots, before["trade_eligible_mask"])
        cycle_exposure = self.exposure
        if self.target_selection_count is not None:
            participation = min(1.0, len(self.selection) / self.target_selection_count)
            cycle_exposure *= participation
        self.days_left = self.cycle_days
        reward, daily_infos = 0.0, []
        terminated = False
        for j in range(self.cycle_days):
            if self.market._index >= self.market.stop_index:
                terminated = True
                break
            slots = self.market._ordered_slots(self.market._index)
            eligible = self.market._obs()["trade_eligible_mask"].astype(bool)
            approved = np.asarray([sid in self.selection if sid else False for sid in slots]) & eligible
            equity_before = max(float(self.market._equity), 1e-12)
            equity_usd = self.starting_capital_usd * equity_before
            cap_exposure = min(
                MAX_GROSS_LEVERAGE,
                self.daily_entry_cap_usd / equity_usd,
            )
            daily_exposure = min(cycle_exposure, cap_exposure)
            daily_obs = _manager_observation(self.market, self.selection, self.days_left, self.cycle_days)
            if self.allocator is None:
                daily_action = equal_weight_action(approved, daily_exposure, self.market.capacity)
            else:
                daily_action = self.allocator(daily_obs)
                daily_action = mask_allocator_action(daily_action, approved, self.market.capacity)
                daily_action = _cap_action_exposure(
                    daily_action, slots, approved, daily_exposure, self.market.capacity,
                )
            self.market._effective_eligibility_override = approved
            try:
                _, r, terminated, truncated, info = self.market.step(daily_action)
            finally:
                self.market._effective_eligibility_override = None
            actual_entry_exposure = float(info.get("target_exposure", daily_exposure))
            entry_notional_usd = max(0.0, actual_entry_exposure) * equity_usd
            if entry_notional_usd > self.daily_entry_cap_usd + 0.01:
                raise RuntimeError("manager cycle exceeded the hard daily entry notional cap")
            if actual_entry_exposure > MAX_GROSS_LEVERAGE + 1e-6:
                raise RuntimeError("manager cycle exceeded the 1x gross leverage cap")
            info["daily_entry_cap_usd"] = self.daily_entry_cap_usd
            info["daily_entry_notional_usd"] = entry_notional_usd
            info["gross_leverage_at_entry"] = actual_entry_exposure
            reward += (self.daily_gamma ** j) * float(r)
            daily_infos.append(info)
            self.days_left = max(0, self.cycle_days - j - 1)
            if terminated or truncated:
                terminated = True
                break
        info = {
            "selected_security_ids": sorted(self.selection),
            "selected_count": len(self.selection),
            "daily_steps": len(daily_infos),
            "daily_infos": daily_infos,
            "manager_discount": self.daily_gamma ** len(daily_infos),
            "market_equity": self.market._equity,
        }
        if terminated:
            info["RL_LOG_METRIC episode_return"] = float(self.market._equity - 1.0)
            info["RL_LOG_METRIC manager_selected_count"] = float(len(self.selection))
        return _manager_observation(self.market, self.selection, self.days_left, self.cycle_days), reward, terminated, False, info

    def close(self):
        return self.market.close()


class SelectionPolicy:
    """Stable-ID selection policy protocol for allocator integration."""

    def select(self, observation: dict, slot_ids: list[str], rng: np.random.Generator) -> frozenset[str]:
        raise NotImplementedError


class RandomSubsetManager(SelectionPolicy):
    def __init__(self, k: int = 8):
        self.k = int(k)

    def select(self, observation, slot_ids, rng):
        eligible = np.flatnonzero(np.asarray(observation["trade_eligible_mask"], bool))
        chosen = rng.choice(eligible, min(self.k, len(eligible)), replace=False) if len(eligible) else []
        return frozenset(slot_ids[i] for i in chosen if slot_ids[i])


class MomentumSubsetManager(SelectionPolicy):
    def __init__(self, k: int = 8, feature_index: int = 2):
        self.k, self.feature_index = int(k), int(feature_index)

    def select(self, observation, slot_ids, rng):
        eligible = np.asarray(observation["trade_eligible_mask"], bool)
        scores = np.asarray(observation["stock_features"])[:, self.feature_index]
        order = np.argsort(np.where(eligible, scores, -np.inf))[::-1]
        chosen = [i for i in order if eligible[i]][: self.k]
        return frozenset(slot_ids[i] for i in chosen if slot_ids[i])


class MaskedAllocatorEnv(gym.Env):
    """Daily allocator environment driven by a stable-ID manager policy."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        market: DynamicSP100Env,
        manager: SelectionPolicy | Callable | None = None,
        *,
        cycle_days: int = 5,
        rng_seed: int = 0,
    ):
        super().__init__()
        if cycle_days < 1:
            raise ValueError("cycle_days must be positive")
        self.market, self.manager = market, manager or RandomSubsetManager()
        self.cycle_days = int(cycle_days)
        self.rng = np.random.default_rng(rng_seed)
        self.action_space = spaces.Box(0.0, 1.0, (market.capacity + 1,), np.float32)
        self.observation_space = spaces.Dict({
            "stock_features": spaces.Box(-8, 8, (market.capacity, 12), np.float32),
            "security_ids": market.observation_space["security_ids"],
            "active_mask": market.observation_space["active_mask"],
            "price_valid_mask": market.observation_space["price_valid_mask"],
            "trade_eligible_mask": market.observation_space["trade_eligible_mask"],
            "global_features": spaces.Box(-8, 8, (10,), np.float32),
            "previous_selection": spaces.Box(0, 1, (market.capacity,), np.int8),
            "manager_days_remaining": spaces.Box(0, self.cycle_days, (1,), np.int16),
        })
        self.selection: frozenset[str] = frozenset()
        self.days_left = 0

    def _select(self):
        slots = self.market._ordered_slots(self.market._index)
        obs = self.market._obs()
        if hasattr(self.manager, "select"):
            self.selection = self.manager.select(obs, slots, self.rng)
        else:
            self.selection = frozenset(self.manager(obs, slots))
        eligible_ids = {sid for sid, ok in zip(slots, obs["trade_eligible_mask"]) if sid and ok}
        self.selection = frozenset(self.selection).intersection(eligible_ids)
        self.days_left = self.cycle_days

    def _obs(self):
        return _manager_observation(self.market, self.selection, self.days_left, self.cycle_days)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        _, info = self.market.reset(seed=seed, options=options)
        self.selection, self.days_left = frozenset(), 0
        self._select()
        return self._obs(), info

    def step(self, action):
        slots = self.market._ordered_slots(self.market._index)
        current = self.market._obs()
        selected_mask = np.asarray([sid in self.selection if sid else False for sid in slots])
        selected_mask &= current["trade_eligible_mask"].astype(bool)
        safe_action = mask_allocator_action(action, selected_mask, self.market.capacity)
        self.market._effective_eligibility_override = selected_mask
        try:
            obs, reward, terminated, truncated, info = self.market.step(safe_action)
        finally:
            self.market._effective_eligibility_override = None
        self.days_left = max(0, self.days_left - 1)
        if self.days_left == 0 and not (terminated or truncated):
            self._select()
        return self._obs(), reward, terminated, truncated, info | {
            "manager_selected_ids": sorted(self.selection),
            "manager_selected_count": len(self.selection),
            "manager_days_remaining": self.days_left,
        }

    def close(self):
        return self.market.close()


class DynamicMaskedAllocatorEnv(DynamicSP100Env):
    """DynamicSP100Env variant with an H-day, stable-ID manager approval mask.

    It preserves the existing Box(129) action and portfolio simulator. The
    manager can only remove names from the allocator's effective eligibility;
    selected names still must be active, priced, and trade eligible.
    """

    def __init__(self, *args, manager: SelectionPolicy | Callable | None = None,
                 cycle_days: int = 5, manager_seed: int = 0, **kwargs):
        self.manager = manager or RandomSubsetManager()
        self.cycle_days = int(cycle_days)
        if self.cycle_days < 1:
            raise ValueError("cycle_days must be positive")
        self.manager_rng = np.random.default_rng(manager_seed)
        self.manager_selection: frozenset[str] = frozenset()
        self.manager_days_left = 0
        self.manager_decision_count = 0
        super().__init__(*args, **kwargs)
        base_obs_space = self.observation_space
        self.action_space = spaces.Box(0.0, 1.0, (self.capacity + 1,), np.float32)
        self.observation_space = spaces.Dict({
            "stock_features": spaces.Box(-8, 8, (self.capacity, 12), np.float32),
            "security_ids": base_obs_space["security_ids"],
            "active_mask": base_obs_space["active_mask"],
            "price_valid_mask": base_obs_space["price_valid_mask"],
            "trade_eligible_mask": base_obs_space["trade_eligible_mask"],
            "global_features": spaces.Box(-8, 8, (10,), np.float32),
            "previous_selection": spaces.Box(0, 1, (self.capacity,), np.int8),
            "manager_days_remaining": spaces.Box(0, self.cycle_days, (1,), np.int16),
        })

    def _obs(self):
        base = super()._obs()
        slots = self._ordered_slots(self._index)
        stock = np.zeros((self.capacity, 12), dtype=np.float32)
        stock[:, :11] = base["stock_features"]
        stock[:, 11] = np.asarray([sid in self.manager_selection if sid else False for sid in slots], np.float32)
        effective_eligible = base["trade_eligible_mask"].astype(bool) & stock[:, 11].astype(bool)
        global_features = np.r_[base["global_features"], self.manager_days_left / max(self.cycle_days, 1)].astype(np.float32)
        return {**base, "stock_features": stock, "global_features": global_features,
                "trade_eligible_mask": effective_eligible.astype(np.int8),
                "previous_selection": stock[:, 11].astype(np.int8),
                "manager_days_remaining": np.asarray([self.manager_days_left], dtype=np.int16)}

    def _choose_manager_selection(self):
        obs = super()._obs()
        slots = self._ordered_slots(self._index)
        if hasattr(self.manager, "select"):
            chosen = self.manager.select(obs, slots, self.manager_rng)
        else:
            chosen = self.manager(obs, slots)
        eligible_ids = {sid for sid, valid in zip(slots, obs["trade_eligible_mask"]) if sid and valid}
        self.manager_selection = frozenset(chosen).intersection(eligible_ids)
        self.manager_days_left = self.cycle_days
        self.manager_decision_count += 1

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.manager_rng = np.random.default_rng(seed)
        self.manager_selection = frozenset()
        self.manager_days_left = 0
        self.manager_decision_count = 0
        obs, info = super().reset(seed=seed, options=options)
        self._choose_manager_selection()
        return self._obs(), info | {"manager_selected_ids": sorted(self.manager_selection)}

    def step(self, action):
        if self.manager_days_left <= 0:
            self._choose_manager_selection()
        slots = self._ordered_slots(self._index)
        selection_for_day = self.manager_selection
        selected = np.asarray([sid in selection_for_day if sid else False for sid in slots])
        eligible = super()._obs()["trade_eligible_mask"].astype(bool)
        selected &= eligible
        safe_action = mask_allocator_action(action, selected, self.capacity)
        obs, reward, terminated, truncated, info = super().step(safe_action)
        self.manager_days_left = max(0, self.manager_days_left - 1)
        decision_id = self.manager_decision_count
        if self.manager_days_left == 0 and not (terminated or truncated):
            self._choose_manager_selection()
        obs = self._obs()
        return obs, reward, terminated, truncated, info | {
            "manager_decision_id": decision_id,
            "manager_selected_ids": sorted(selection_for_day),
            "manager_selected_count": len(selection_for_day),
            "manager_days_remaining": self.manager_days_left,
        }


class StructuredBinaryExploration:
    """Action-space exploration helper; can be used inside an Stockfish RL wrapper."""

    def __init__(self, n_actions: int, *, seed: int = 0, eps_start: float = 0.5, eps_end: float = 0.05, anneal_steps: int = 100_000, cardinalities=(0, 4, 8, 16, 32)):
        self.n_actions, self.rng = int(n_actions), np.random.default_rng(seed)
        self.eps_start, self.eps_end = float(eps_start), float(eps_end)
        self.anneal_steps = max(1, int(anneal_steps))
        self.cardinalities = tuple(int(x) for x in cardinalities)

    def __call__(self, actions, local_step, eligible_mask=None):
        actions = np.asarray(actions, dtype=np.int8).copy()
        if actions.ndim == 1:
            actions = actions[None, :]
        eligible = np.ones_like(actions, dtype=bool) if eligible_mask is None else np.broadcast_to(np.asarray(eligible_mask, bool), actions.shape)
        step = float(np.asarray(local_step).max())
        frac = min(1.0, step / self.anneal_steps)
        eps = self.eps_start + frac * (self.eps_end - self.eps_start)
        for row in range(actions.shape[0]):
            valid = np.flatnonzero(eligible[row])
            if not len(valid) or self.rng.random() >= eps:
                actions[row, ~eligible[row]] = 0
                continue
            mode = int(self.rng.integers(0, 4))
            if mode == 0:
                k = int(self.rng.choice(self.cardinalities))
                chosen = self.rng.choice(valid, min(max(k, 0), len(valid)), replace=False)
                actions[row] = 0
                actions[row, chosen] = 1
            elif mode == 1:
                actions[row] = self.rng.binomial(1, min(1.0, 8 / len(valid)), size=self.n_actions)
            elif mode == 2:
                flip = self.rng.choice(valid, max(1, int(0.1 * len(valid))), replace=False)
                actions[row, flip] = 1 - actions[row, flip]
            else:
                actions[row] = self.rng.binomial(1, 0.5, size=self.n_actions)
            actions[row, ~eligible[row]] = 0
        return actions


@gin.configurable
@register_exploration("stockfish_binary")
class RLBinaryExploration(ExplorationWrapper):
    """Stockfish RL-compatible structured exploration for MultiBinary selections."""

    def __init__(self, rl_env, seed: int = 0, eps_start: float = 0.5,
                 eps_end: float = 0.05, steps_anneal: int = 100_000,
                 cardinalities=(0, 4, 8, 16, 32)):
        super().__init__(rl_env)
        self.binary = StructuredBinaryExploration(
            self.env.action_space.n, seed=seed, eps_start=eps_start,
            eps_end=eps_end, anneal_steps=steps_anneal,
            cardinalities=cardinalities,
        )

    def add_exploration_noise(self, action, local_step):
        eligible = None
        try:
            envs = getattr(self.env, "envs", None)
            if envs is None:
                envs = [self.env]
            masks = []
            for env in envs:
                base = env.unwrapped
                if hasattr(base, "market"):
                    base = base.market
                masks.append(np.asarray(base._obs()["trade_eligible_mask"], dtype=bool))
            if len(masks) == np.asarray(action).shape[0]:
                eligible = np.stack(masks)
        except (AttributeError, KeyError, IndexError, TypeError):
            # Generic MultiBinary smoke environments need no observation mask.
            eligible = None
        return self.binary(action, local_step, eligible_mask=eligible)
