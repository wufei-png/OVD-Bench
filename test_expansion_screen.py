"""Check development support definitions and the frozen selection gate."""

import unittest

from expansion import evaluate
from expansion_screen import WORDS, choose, measures
from test_expansion import sample


class Screen(unittest.TestCase):
    def test_replacement_and_indirect_exposure(self):
        planes, item = sample(3)
        planes[:4, 1] = planes[:4, 0]
        planes[4] = [0.8, 0.7, 0.6]
        planes[10, 0] = 0.9
        cells = evaluate(planes, item, 0)["cells"]
        result = measures(planes, [cells["00"], cells["01"]])
        self.assertEqual(result["E"], ["1", "3"])
        self.assertEqual(result["direct"], ["1"])
        self.assertEqual(result["replaced"], ["1"])
        self.assertEqual(result["P"], [])

        planes, item = sample(3)
        planes[0] = [100, 135, 170]
        planes[4] = [0.9, 0.8, 0.7]
        planes[10, 0] = 0.95
        item["gt"] = [dict(id=1, category=1, box=[120, 50, 220, 150], difficult=0)]
        cells = evaluate(planes, item, 0)["cells"]
        result = measures(planes, [cells["00"], cells["01"]])
        self.assertEqual(result["E"], ["1"])
        self.assertEqual(result["direct"], [])
        self.assertEqual(result["indirect"], ["1"])
        self.assertEqual(result["P"], ["1"])

    def test_gate_and_tie_order(self):
        summary = {word: dict(P=dict(images=34), E=dict(images=60)) for word in WORDS}
        self.assertIsNone(choose(summary))
        for row in summary.values():
            row["P"]["images"] = 35
        self.assertEqual(choose(summary), WORDS[0])
        summary[WORDS[1]]["E"]["images"] += 1
        self.assertEqual(choose(summary), WORDS[1])
        summary[WORDS[2]]["P"]["images"] += 1
        self.assertEqual(choose(summary), WORDS[2])
