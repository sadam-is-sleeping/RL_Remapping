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

    # Normalize observed rows; unknown rows remain optimistic self-loops.
    for state in range(state_count):
        for action in range(ACTION_COUNT):
            row_total = counts[state, action].sum()
            if row_total > 0:
                probabilities[state, action] = counts[state, action] / row_total
            else:
                for slot in range(SLOT_COUNT):
                    if slots[state, slot] == state:
                        probabilities[state, action, slot] = 1.0
            goal_probability = 0.0
            for slot in range(SLOT_COUNT):
                if slots[state, slot] >= 2 * state_count:
                    goal_probability += probabilities[state, action, slot]
            optimistic_rewards[state, action] = goal_probability + bonus / np.sqrt(row_total + 1.0)

    # Synchronous updates: complete Q for every state before replacing V.
    for _ in range(sweeps):
        for state in range(state_count):
            for action in range(ACTION_COUNT):
                expected_continuation = 0.0
                for slot in range(SLOT_COUNT):
                    outcome = slots[state, slot]
                    if 0 <= outcome < state_count:
                        expected_continuation += probabilities[state, action, slot] * state_values[outcome]
                q_values[state, action] = optimistic_rewards[state, action] + discount * expected_continuation
        for state in range(state_count):
            state_values[state] = q_values[state].max()
    return q_values
