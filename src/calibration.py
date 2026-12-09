"""Observation-only empirical models and finite-family action calibration."""
import itertools

import numpy as np

from .environment import ACTION_COUNT, SLOT_COUNT, apply_channel

PERMUTATIONS = np.array(list(itertools.permutations(range(ACTION_COUNT))))
CHANNELS = np.array([
    (1 - noise) * np.eye(ACTION_COUNT)[permutation] + noise / ACTION_COUNT
    for permutation in PERMUTATIONS
    for noise in (0.0, 0.1, 0.2, 0.3, 0.4)
])


def counts_from_log(observations, state_count):
    counts = np.zeros((state_count, ACTION_COUNT, SLOT_COUNT))
    np.add.at(counts, tuple(observations.T), 1)
    return counts


def fit_prior(source_log, pilot_log, slots, mass, align=True):
    """Likelihood fit from observed data only; no simulator transition table."""
    state_count = len(slots)
    counts = counts_from_log(source_log, state_count)
    totals = counts.sum(-1, keepdims=True)
    probabilities = np.divide(
        counts, totals, out=np.zeros_like(counts), where=totals > 0,
    )
    for state, action in np.argwhere(totals[:, :, 0] == 0):
        self_slot = np.flatnonzero(slots[state] == state)[0]
        probabilities[state, action, self_slot] = 1.0

    # The smoothing denominator is the global 3N outcome alphabet, as before.
    states, actions, observed_slots = pilot_log.T
    source_predictions = probabilities[states, :, observed_slots]
    predictions = np.einsum("cau,pu->cpa", CHANNELS, source_predictions)
    selected_predictions = predictions[:, np.arange(len(pilot_log)), actions]
    likelihoods = np.log(0.995 * selected_predictions + 0.005 / (3 * state_count)).sum(-1)
    fitted_channel = CHANNELS[int(np.argmax(likelihoods))] if align else np.eye(ACTION_COUNT)
    aligned = apply_channel(probabilities, fitted_channel)
    supported = (totals[:, :, 0] > 0).all(1)[:, None, None]
    return mass * aligned * supported, fitted_channel


