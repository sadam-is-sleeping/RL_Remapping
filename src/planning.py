"""Discounted empirical Bellman planning (tile-only surrogate objective)."""
import numpy as np
from numba import njit

from .environment import ACTION_COUNT, SLOT_COUNT


@njit(cache=True)
def plan(counts, slots, bonus, discount, sweeps):
    """Synchronous discounted value iteration on the sparse empirical model."""
    state_count = len(slots)
    probabilities = np.zeros_like(counts)
    optimistic_rewards = np.zeros((state_count, ACTION_COUNT))
    q_values = np.zeros((state_count, ACTION_COUNT))
    state_values = np.zeros(state_count)

    for state in range(state_count):
        for action in range(ACTION_COUNT):
            total = counts[state, action].sum()
            if total > 0:
                probabilities[state, action] = counts[state, action] / total
            else:
                for slot in range(SLOT_COUNT):
                    if slots[state, slot] == state:
                        probabilities[state, action, slot] = 1.0
            reward = 0.0
            for slot in range(SLOT_COUNT):
                if slots[state, slot] >= 2 * state_count:
                    reward += probabilities[state, action, slot]
            optimistic_rewards[state, action] = reward + bonus / np.sqrt(total + 1.0)

    for _ in range(sweeps):
        for state in range(state_count):
            for action in range(ACTION_COUNT):
                continuation = 0.0
                for slot in range(SLOT_COUNT):
                    outcome = slots[state, slot]
                    if 0 <= outcome < state_count:
                        continuation += probabilities[state, action, slot] * state_values[outcome]
                q_values[state, action] = optimistic_rewards[state, action] + discount * continuation
        for state in range(state_count):
            state_values[state] = q_values[state].max()
    return q_values


