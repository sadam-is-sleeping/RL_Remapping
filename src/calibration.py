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
    # Estimate source transition rows from observed commands, never simulator truth.
    source_counts = counts_from_log(source_log, state_count)
    source_row_totals = source_counts.sum(-1, keepdims=True)
    source_probabilities = np.divide(
        source_counts,
        source_row_totals,
        out=np.zeros_like(source_counts),
        where=source_row_totals > 0,
    )
    for state, action in np.argwhere(source_row_totals[:, :, 0] == 0):
        self_slot = np.flatnonzero(slots[state] == state)[0]
        source_probabilities[state, action, self_slot] = 1.0

    # The smoothing denominator is the global 3N outcome alphabet, as before.
    states, actions, observed_slots = pilot_log.T
    source_predictions = source_probabilities[states, :, observed_slots]
    # c: candidate channel, p: pilot observation, a: target command.
    # u: source command; sum over u to obtain candidate likelihoods.
    candidate_predictions = np.einsum("cau,pu->cpa", CHANNELS, source_predictions)
    selected_predictions = candidate_predictions[:, np.arange(len(pilot_log)), actions]
    log_likelihoods = np.log(0.995 * selected_predictions + 0.005 / (3 * state_count)).sum(-1)
    fitted_channel = (
        CHANNELS[int(np.argmax(log_likelihoods))]
        if align else np.eye(ACTION_COUNT)
    )
    aligned_probabilities = apply_channel(source_probabilities, fitted_channel)
    # A prior is admitted only when all four source actions were observed.
    supported_states = (source_row_totals[:, :, 0] > 0).all(1)[:, None, None]
    return mass * aligned_probabilities * supported_states, fitted_channel
