"""Adversarial checks for the release-level evidence validators."""
import unittest
from pathlib import Path

import pandas as pd

from audit_statistics import verify_contrast_keys
from audit_robustness import check_invariants
from provenance import verify_refactor
from run import read_json

DATA = Path(__file__).resolve().parents[1] / "data/results"


class ReleaseAuditTests(unittest.TestCase):
    def test_executed_source_provenance(self):
        hashes = verify_refactor()
        self.assertEqual(hashes, read_json(DATA / "protocol.json")["code_sha256"])

    def test_contrast_completeness(self):
        protocol = read_json(DATA / "protocol.json")
        selection = read_json(DATA / "adapted.json")
        summary = pd.read_csv(DATA / "summary.csv")
        verify_contrast_keys(summary, protocol, selection)
        for broken in (summary[summary.family != "primary"],
                       pd.concat([summary, summary.iloc[:1]], ignore_index=True)):
            with self.assertRaises(ValueError):
                verify_contrast_keys(broken, protocol, selection)

    def test_single_deployment_and_timing_invariants(self):
        acquisition = pd.read_csv(DATA / "amortize.csv")
        timing = pd.read_csv(DATA / "timing.csv")
        check_invariants(acquisition, timing)
        altered = acquisition.copy()
        row = altered.index[(altered.deployments == 1) & (altered.arm == "continual")][0]
        altered.loc[row, "goals"] += 1
        with self.assertRaises(ValueError):
            check_invariants(altered, timing)
        altered_timing = timing.copy()
        altered_timing.loc[0, "goals"] += 1
        with self.assertRaises(ValueError):
            check_invariants(acquisition, altered_timing)
