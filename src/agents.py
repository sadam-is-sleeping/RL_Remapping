"""Model-based RL and TD baselines sharing the same sparse simulator."""
import numpy as np
from numba import njit

from .environment import ACTION_COUNT, SLOT_COUNT, sample_slot
from .planning import plan


@njit(cache=True)
def rollout(probabilities, slots, random_tape, pilot_log, prior_counts,
            exploration, bonus, interval, discount, sweeps, episode_limit,
            fixed_planning_calls=0):
    """Carry the pilot forward once, then update counts and periodically replan.

    If fixed_planning_calls is positive, distribute exactly that many planning
    calls over the post-pilot horizon. Otherwise use the ordinary periodic clock.
    """
    state_count = len(slots)
    horizon = len(random_tape)
    pilot_length = len(pilot_log)
    outcome_counts = prior_counts.copy()
    cumulative_goals = np.zeros(horizon + 1, dtype=np.int64)
    trace = np.empty((horizon, 3), dtype=np.int64)
    state = 0
    episode_age = 0
    q_values = np.zeros((state_count, ACTION_COUNT))
    planning_calls = 0
    previous_planning_index = -1

    for step in range(horizon):
        # Replay the already observed pilot once; its steps and rewards count.
        if step < pilot_length:
            observed_state, action, outcome_slot = pilot_log[step]
            if observed_state != state:
                raise ValueError("Pilot state does not match reconstructed episode")
        else:
            post_pilot_step = step - pilot_length
            # A fixed clock is used only for the frozen and work-matched controls.
            if fixed_planning_calls > 0:
                planning_index = (
                    post_pilot_step * fixed_planning_calls // (horizon - pilot_length)
                )
                should_plan = planning_index != previous_planning_index
            else:
                planning_index = post_pilot_step // interval
                should_plan = post_pilot_step % interval == 0
            if should_plan:
                q_values = plan(outcome_counts, slots, bonus, discount, sweeps)
                planning_calls += 1
                previous_planning_index = planning_index
            if random_tape[step, 2] < exploration:
                action = int(random_tape[step, 0] * ACTION_COUNT)
            else:
                action = np.argmax(q_values[state] + 1e-10 * random_tape[step, 3:7])
            outcome_slot = sample_slot(probabilities[state, action], random_tape[step, 1])

        outcome = slots[state, outcome_slot]
        trace[step] = (state, action, outcome)
        # Update the empirical model using exactly the observed outcome.
        outcome_counts[state, action, outcome_slot] += 1
        cumulative_goals[step + 1] = cumulative_goals[step] + int(outcome >= 2 * state_count)
        episode_age += 1
        # Both terminal outcomes and time limits reset to the start tile.
        if outcome >= state_count or episode_age >= episode_limit:
            state = 0
            episode_age = 0
        else:
            state = outcome

    return cumulative_goals, planning_calls, trace


@njit(cache=True)
def td_rollout(probabilities, slots, random_tape, exploration,
               learning_rate, initial_q, discount, episode_limit,
               use_dyna):
    """Tabular Q-learning; Dyna adds five sampled model-update attempts.

    The first seven random columns are identical to the model-based learner.
    Dyna uses ten additional columns, two per planning attempt.
    """
    state_count = len(slots)
    outcome_counts = np.zeros_like(probabilities)
    q_values = np.full((state_count, ACTION_COUNT), initial_q)
    cumulative_goals = np.zeros(len(random_tape) + 1, dtype=np.int64)
    trace = np.empty((len(random_tape), 3), dtype=np.int64)
    state = 0
    episode_age = 0
    completed_updates = 0

    for step in range(len(random_tape)):
        if random_tape[step, 2] < exploration:
            action = int(random_tape[step, 0] * ACTION_COUNT)
        else:
            action = np.argmax(q_values[state] + 1e-10 * random_tape[step, 3:7])

        outcome_slot = sample_slot(probabilities[state, action], random_tape[step, 1])
        outcome = slots[state, outcome_slot]
        trace[step] = (state, action, outcome)
        reward = int(outcome >= 2 * state_count)
        # Terminal outcomes have no discounted continuation value.
        continuation_value = q_values[outcome].max() if outcome < state_count else 0.0
        q_values[state, action] += learning_rate * (
            reward + discount * continuation_value - q_values[state, action]
        )

        # Dyna samples previously observed state-command rows. Empty rows skip.
        if use_dyna:
            outcome_counts[state, action, outcome_slot] += 1
            for attempt in range(5):
                sampled_row_index = int(
                    random_tape[step, 7 + 2 * attempt] * state_count * ACTION_COUNT
                )
                sampled_state, sampled_action = divmod(sampled_row_index, ACTION_COUNT)
                sampled_counts = outcome_counts[sampled_state, sampled_action]
                sampled_total = sampled_counts.sum()
                if sampled_total == 0:
                    continue
                sampled_slot = sample_slot(
                    sampled_counts / sampled_total,
                    random_tape[step, 8 + 2 * attempt],
                )
                sampled_outcome = slots[sampled_state, sampled_slot]
                sampled_reward = int(sampled_outcome >= 2 * state_count)
                continuation_value = (
                    q_values[sampled_outcome].max()
                    if sampled_outcome < state_count else 0.0
                )
                q_values[sampled_state, sampled_action] += learning_rate * (
                    sampled_reward + discount * continuation_value
                    - q_values[sampled_state, sampled_action]
                )
                completed_updates += 1

        cumulative_goals[step + 1] = cumulative_goals[step] + reward
        episode_age += 1
        if outcome >= state_count or episode_age >= episode_limit:
            state = 0
            episode_age = 0
        else:
            state = outcome

    return cumulative_goals, completed_updates, trace


def trace_to_log(trace, slots):
    """Convert global outcome IDs to local slots for reuse on the same layout."""
    matches = slots[trace[:, 0]] == trace[:, 2, None]
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("Trace includes an invalid geometric outcome")
    observations = trace.copy()
    observations[:, 2] = matches.argmax(axis=1)
    return observations
