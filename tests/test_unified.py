"""Independent mathematical, geometry, budget, and runner checks."""
import copy
import unittest

import numpy as np

from src.environment import outcome_slots, physical_kernel, collect, apply_channel
from src.calibration import fit_prior
from src.planning import plan
from src.agents import rollout, td_rollout, trace_to_log
from run import (bound_protocol, standard_rows, validate_rows, select,
                 acquisition_rows, sensitivity_rows, target_case)


class UnifiedTests(unittest.TestCase):
    def test_geometry_and_probability_conservation(self):
        for side in (4, 8, 16):
            slots = outcome_slots(side)
            probabilities = physical_kernel("S" + "F" * (side * side - 2) + "G", .8, slots)
            self.assertEqual(slots.shape, (side * side, 15))
            np.testing.assert_allclose(probabilities.sum(axis=2), 1)
            np.testing.assert_array_equal(probabilities * (slots[:, None, :] < 0), 0)

    def test_analytic_bellman_terminal_and_self_loop(self):
        slots = outcome_slots(4)
        counts = np.zeros((16, 4, 15))
        for state in range(16):
            slot = np.flatnonzero(slots[state] == state)[0]
            counts[state, :, slot] = 1
        terminal_goal = np.flatnonzero(slots[0] == 32)[0]
        counts[0, 1] = 0
        counts[0, 1, terminal_goal] = 1
        result = plan(counts, slots, 0., .9, 10)
        self.assertAlmostEqual(result[0, 1], 1.)
        self.assertAlmostEqual(result[0, 0], .9)
        np.testing.assert_array_equal(result[1:], 0.)

    def test_pilot_trace_and_frozen_plan(self):
        slots = outcome_slots(4)
        model = physical_kernel("S" + "F" * 14 + "G", .8, slots)
        tape = np.random.default_rng(11).random((100, 17))
        pilot = collect(model, slots, tape[:20], 100)
        prior, _ = fit_prior(collect(model, slots, tape, 100), pilot, slots, 10)
        goals, calls, trace = rollout(model, slots, tape, pilot, prior, .05, .02, 25, .97, 3, 100)
        np.testing.assert_array_equal(trace_to_log(trace, slots)[:20], pilot)
        self.assertEqual(calls, 4)
        self.assertEqual(len(goals), 101)
        other, frozen_calls, _ = rollout(model, slots, tape, pilot, prior, .05, .02, 25, .97, 3, 100, 1)
        self.assertEqual(frozen_calls, 1)
        np.testing.assert_array_equal(goals[:21], other[:21])

    def test_prefix_and_planning_work(self):
        slots = outcome_slots(4)
        model = physical_kernel("S" + "F" * 14 + "G", .8, slots)
        tape = np.random.default_rng(17).random((200, 17))
        empty = np.empty((0, 3), dtype=np.int64)
        prior = np.zeros_like(model)
        long, _, _ = rollout(model, slots, tape, empty, prior, .05, .02, 25, .97, 3, 100)
        short, _, _ = rollout(model, slots, tape[:100], empty, prior, .05, .02, 25, .97, 3, 100)
        np.testing.assert_array_equal(long[:101], short)
        _, calls, _ = rollout(model, slots, tape, empty, prior, .05, .02, 25, .97, 3, 100, 7)
        self.assertEqual(calls, 7)

    def test_td_against_independent_python_reference(self):
        slots = outcome_slots(4)
        model = physical_kernel("S" + "F" * 14 + "G", .8, slots)
        tape = np.random.default_rng(7).random((100, 17))
        for dyna in (False, True):
            actual, updates, trace = td_rollout(model, slots, tape, .05, .1, 1., .97, 20, dyna)
            q = np.ones((16, 4))
            counts = np.zeros_like(model)
            expected_trace = []
            state, age, completed = 0, 0, 0
            for draws in tape:
                action = int(draws[0]*4) if draws[2] < .05 else np.argmax(q[state]+1e-10*draws[3:7])
                slot = np.searchsorted(model[state, action].cumsum(), draws[1], side="right")
                outcome = slots[state, slot]
                expected_trace.append([state, action, outcome])
                reward = int(outcome >= 32)
                value = q[outcome].max() if outcome < 16 else 0.
                q[state, action] += .1*(reward+.97*value-q[state, action])
                if dyna:
                    counts[state, action, slot] += 1
                    for attempt in range(5):
                        sampled_state, sampled_action = divmod(int(draws[7+attempt*2]*64), 4)
                        row = counts[sampled_state, sampled_action]
                        if not row.sum():
                            continue
                        sampled_slot = np.searchsorted((row/row.sum()).cumsum(), draws[8+2*attempt], side="right")
                        next_outcome = slots[sampled_state, sampled_slot]
                        value = q[next_outcome].max() if next_outcome < 16 else 0.
                        q[sampled_state, sampled_action] += .1*(int(next_outcome>=32)+.97*value-q[sampled_state,sampled_action])
                        completed += 1
                age += 1
                if outcome >= 16 or age >= 20:
                    state, age = 0, 0
                else:
                    state = outcome
            np.testing.assert_array_equal(trace, expected_trace)
            self.assertEqual(updates, completed)
            np.testing.assert_array_equal(actual[1:], np.cumsum(trace[:,2] >= 32))

    def test_stress_channel_families(self):
        protocol = bound_protocol(True)
        entry = protocol["banks"]["4"]["evaluation"][0]
        slots = outcome_slots(4)
        _, _, identity = target_case(entry, slots, "identity", protocol, 10, 101)
        np.testing.assert_array_equal(identity, np.eye(4))
        _, _, many = target_case(entry, slots, "many_to_one", protocol, 10, 102)
        self.assertLess(len(set(many.argmax(axis=1))), 4)
        _, _, structured = target_case(entry, slots, "structured", protocol, 10, 103)
        np.testing.assert_allclose(structured.sum(axis=1), 1)
        np.testing.assert_array_equal((structured > 0).sum(axis=1), 2)

    def test_runner_selection_and_adversarial_rows(self):
        protocol = bound_protocol(True)
        # One size, two genuine development layouts; no evaluation selection.
        protocol["banks"] = {"4": protocol["banks"]["4"]}
        banks = protocol["banks"]["4"]
        rows = []
        for entry in banks["development"]:
            observed = standard_rows("develop", 4, entry, protocol, {})
            validate_rows("develop", 4, entry, protocol, {}, observed)
            rows.extend(observed)
        selected = select(rows, protocol, "develop", {})
        adaptation = []
        for entry in banks["development"]:
            observed = standard_rows("adapt", 4, entry, protocol, selected)
            validate_rows("adapt", 4, entry, protocol, selected, observed)
            adaptation.extend(observed)
        selected = select(adaptation, protocol, "adapt", selected)
        entry = banks["evaluation"][0]
        observed = standard_rows("evaluate", 4, entry, protocol, selected)
        validate_rows("evaluate", 4, entry, protocol, selected, observed)
        for field, value in (("target_steps", 1), ("goals_25", 1000), ("pilot_steps", 999)):
            corrupted = copy.deepcopy(observed)
            corrupted[0][field] = value
            with self.assertRaises(ValueError):
                validate_rows("evaluate", 4, entry, protocol, selected, corrupted)
        with self.assertRaises(ValueError):
            validate_rows("evaluate", 4, entry, protocol, selected, observed[:-1])
        sensitivity = sensitivity_rows(4, entry, protocol, selected)
        validate_rows("sensitivity", 4, entry, protocol, selected, sensitivity)
        acquisition = acquisition_rows(4, entry, protocol, selected)
        validate_rows("amortize", 4, entry, protocol, selected, acquisition)
        for row in acquisition:
            group = [r for r in acquisition if r["source_budget"] == row["source_budget"]
                     and r["deployments"] == row["deployments"] and r["arm"] == row["arm"]]
            self.assertEqual(sum(r["target_steps"]+r["dedicated_source_steps"] for r in group),
                             row["source_budget"]+100*row["deployments"])
        corrupted = copy.deepcopy(acquisition)
        corrupted[0]["target_steps"] += 1
        with self.assertRaises(ValueError):
            validate_rows("amortize", 4, entry, protocol, selected, corrupted)


if __name__ == "__main__":
    unittest.main()
