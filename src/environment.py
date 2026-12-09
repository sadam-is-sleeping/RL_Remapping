"""Size-independent tabular navigation with local successor storage.

The model knows the grid dimensions and that actions move at most one tile.
It does not know which tiles are holes, the target channel, or probabilities.
Each state has at most five geometric successors, each with three outcome
types (continuation, terminal failure, terminal goal). This avoids a dense
state-by-state Bellman multiplication.
"""

import gymnasium as gym
import numpy as np
from numba import njit

ACTION_COUNT = 4
SLOT_COUNT = 15


def outcome_slots(side):
    """Return sorted global outcome IDs for each geometric state; -1 is padding."""
    state_count = side * side
    slots = np.full((state_count, SLOT_COUNT), -1, dtype=np.int64)
    for state in range(state_count):
        row, column = divmod(state, side)
        neighbors = sorted({
            state,
            max(0, row - 1) * side + column,
            min(side - 1, row + 1) * side + column,
            row * side + max(0, column - 1),
            row * side + min(side - 1, column + 1),
        })
        # The three groups encode continuation, failure and goal respectively.
        outcomes = [
            group * state_count + neighbor
            for group in range(3)
            for neighbor in neighbors
        ]
        slots[state, :len(outcomes)] = outcomes
    return slots


def physical_kernel(layout, movement_success, slots):
    """Simulator-only transition probabilities from Gymnasium."""
    side = int(np.sqrt(len(layout)))
    state_count = side * side
    map_rows = [layout[i:i + side] for i in range(0, len(layout), side)]
    environment = gym.make(
        "FrozenLake-v1", desc=map_rows, is_slippery=True,
        success_rate=movement_success,
    )
    probabilities = np.zeros((state_count, ACTION_COUNT, SLOT_COUNT))
    try:
        for state in range(state_count):
            for action in range(ACTION_COUNT):
                for probability, next_state, reward, terminal in environment.unwrapped.P[state][action]:
                    outcome = next_state + (state_count * (1 + int(reward)) if terminal else 0)
                    matching_slots = np.flatnonzero(slots[state] == outcome)
                    if len(matching_slots) != 1:
                        raise ValueError("Non-local transition is unsupported")
                    probabilities[state, action, matching_slots[0]] += probability
    finally:
        environment.close()
    if not np.allclose(probabilities.sum(-1), 1):
        raise ValueError("Invalid simulator probabilities")
    return probabilities


def apply_channel(physical_probabilities, channel):
    return np.einsum("au,suo->sao", channel, physical_probabilities)


@njit(cache=True)
def sample_slot(probabilities, uniform_draw):
    cumulative = 0.0
    last_supported = 0
    for slot in range(len(probabilities)):
        probability = probabilities[slot]
        if probability > 0:
            last_supported = slot
        cumulative += probability
        if uniform_draw < cumulative:
            return slot
    # Rounding fallback selects a supported outcome, never padding.
    return last_supported


@njit(cache=True)
def collect(probabilities, slots, random_tape, episode_limit):
    """Collect uniform commands; the observation log stores (state, action, slot)."""
    state_count = len(slots)
    observations = np.empty((len(random_tape), 3), dtype=np.int64)
    state = 0
    episode_age = 0
    for step in range(len(random_tape)):
        action = int(random_tape[step, 0] * ACTION_COUNT)
        outcome_slot = sample_slot(probabilities[state, action], random_tape[step, 1])
        observations[step] = (state, action, outcome_slot)
        outcome = slots[state, outcome_slot]
        episode_age += 1
        if outcome >= state_count or episode_age >= episode_limit:
            state = 0
            episode_age = 0
        else:
            state = outcome
    return observations
