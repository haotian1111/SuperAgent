import json
from pathlib import Path
import unittest

import numpy as np
from superagent.policy import evidence
from superagent.vector_bank import compress
from results.verify import compare


class SearchTests(unittest.TestCase):
    def test_metrics(self):
        scores = compare()
        early, full = scores["paired"], scores["full"]
        self.assertEqual((early["calls"], full["calls"]), (30, 72))
        self.assertAlmostEqual(1 - early["cost"] / full["cost"], 0.562738, places=5)
        self.assertAlmostEqual(
            early["test"] - scores["serial"]["test"], 0.02156447, places=6
        )

    def test_trace_from_counts(self):
        trace = Path(__file__).resolve().parents[1] / "results" / "trace.json"
        rounds = json.loads(trace.read_text(encoding="utf8"))
        streak = 0
        for row in rounds[1:]:
            ref = row["paired"]
            fixed, lost = ref["fixed"], ref["lost"]
            # Construct a compatible correctness table without any original labels.
            y = np.zeros(1661, dtype=int)
            before, after = y.copy(), y.copy()
            before[:fixed] = 1
            after[fixed : fixed + lost] = 1
            result = evidence(y, before, after)
            self.assertAlmostEqual(result["paired_se"], ref["paired_se"])
            self.assertAlmostEqual(result["gain"], ref["gain"])
            streak = streak + 1 if result["weak"] else 0
            self.assertEqual(streak, row["streak"])
        self.assertEqual(streak, 2)
        self.assertEqual(rounds[-1]["incumbent_after_round"], "gen-05/member-1")

    def test_projection(self):
        features = np.random.default_rng(1).normal(size=(4, 1024))
        a = compress(features)
        self.assertEqual(a.shape, (4, 512))
        np.testing.assert_array_equal(a, compress(features))
        np.testing.assert_allclose(
            np.linalg.norm(a.astype(float), axis=1), 1, atol=0.001
        )

    def test_threshold(self):
        labels = np.zeros(200, dtype=int)
        old = labels.copy()
        old[0] = 1
        self.assertFalse(evidence(labels, old, labels)["weak"])
        self.assertTrue(evidence(labels, old, old)["weak"])
