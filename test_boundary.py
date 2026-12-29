"""Analytic cases for the prospective CPU boundary pilot."""

import unittest

import numpy as np

from tools.boundary_cpu import crossing, points


def slot(*values):
    return np.array(values, np.float32).reshape(1, 1, 1, -1)


class Boundary(unittest.TestCase):
    def test_graph_order_depends_on_t(self):
        # M=1 and origin=0. At the endpoint 12 wins too.
        layers = [slot(-1, 1, end) for end in (2, 1, 4, 0)]
        self.assertEqual(crossing(layers, 2, 2), dict(t=0.25, sites=[[18, 0, 0, 0]]))
        biased = [layer + 7 for layer in layers]
        self.assertEqual(crossing(biased, 2, 2), crossing(layers, 2, 2))
        self.assertEqual(0.25 * layers[2][0, 0, 0, 2], 1)
        self.assertGreater(0.26 * 4, 1)
        self.assertLess(0.26 * 2, 1)

    def test_ties_and_position(self):
        layer = np.zeros((2, 3, 4, 3), np.float32)
        layer[1, 2, 3] = (3, 3, 4)
        self.assertEqual(
            crossing([layer] * 4, 2, 2),
            dict(t=0, sites=[[b, 1, 2, 3] for b in (12, 15, 18, 21)]),
        )
        self.assertEqual(points(0)["low"], 0)

    def test_censoring(self):
        for end in (-1, 0):
            self.assertEqual(
                crossing([slot(-1, 1, end)] * 4, 2, 2), dict(t=None, sites=[])
            )
        self.assertEqual(crossing([slot(-1, 1, 0.5)] * 4, 2, 2)["t"], 2)
        for t in (None, 2):
            self.assertNotIn("high", points(t))

    def test_mean_rounds_outside(self):
        u = 2.0**-23
        rows = np.array([[1, 1 + u], [1 + u, 1 + 2 * u]], np.float32)
        v = np.array([-1, 1], np.float32)
        mean = rows.mean(0, dtype=np.float64)
        self.assertEqual(mean @ v, (rows @ v).max())
        self.assertEqual(mean.astype(np.float32) @ v, 2 * u)

        # K=1, start at the first row and move to the second. The exact
        # projection is constant, but a rounded midpoint wins temporarily.
        samples = np.linspace(rows[0].astype(float), rows[1], 5).astype(np.float32)
        self.assertEqual((samples @ v > u).tolist(), [False, False, True, False, False])

    def test_normalizing_and_softmax(self):
        mean = np.eye(2).mean(0)
        v = np.ones(2)
        self.assertEqual(v @ mean, 1)
        self.assertGreater(v @ (mean / np.linalg.norm(mean)), 1)
        # Uniform attention over equal logits, duplicate the second value.
        self.assertNotEqual(np.mean([0, 1]), np.mean([0, 1, 1]))

    def test_strict_win_without_gate_shift(self):
        values = np.array([30, 31], np.float32)
        gate = 1 / (1 + np.exp(-values))
        self.assertEqual(gate[0], gate[1])
