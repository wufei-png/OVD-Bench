"""Offline checks for the B=1 discovery and confirmation clocks."""

import hashlib
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from endpoint_discovery import check_output, traced_final
from endpoint_path import analyze, calls, headroom, history, paired_groups, stability
from endpoint_trace import overlapping


class EndpointPath(unittest.TestCase):
    def test_stop_before_trace(self):
        times = np.full((3, 2, 2, 80), 19000000, np.int64)
        times[:, :, 0] += 200000
        times[0, :, 0] += 1
        self.assertTrue(stability(times)["stable"])
        times[1, :, 0] += 1
        self.assertFalse(stability(times)["stable"])
        times.fill(19000000)
        times[:2, 1] += 200001
        self.assertFalse(stability(times)["stable"])

    def test_wait_overlap(self):
        ops = [SimpleNamespace(start=4, end=12), SimpleNamespace(start=10, end=17)]
        self.assertEqual(overlapping(ops, 6, 20), 11)

    def test_holdout(self):
        groups = list(paired_groups(range(2, 125)))
        self.assertEqual(len(groups), 492)
        self.assertEqual(Counter(arm for _, _, arm in groups[::2]), {"A": 123, "B": 123})
        for index in range(123):
            first = groups[2 * index]
            self.assertEqual(first[1], index + 2)
            self.assertEqual(groups[246 + 2 * index], (1, first[1], groups[2 * index + 1][2]))

    def test_logs(self):
        ids = history()[:, 0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for mode, count in (("aa", 2064), ("trace", 344)):
                records = []
                for key in calls(mode, ids):
                    names = ["ort", "sync"]
                    names += ["numpy", "ranked_rows"] if key["tag"] == "yoloe26" else ["select", "nms"]
                    spans = [[25 * i, 25 * (i + 1), name] for i, name in enumerate(names)]
                    records.append(dict(key, ns=100, caller_ns=150,
                                        spans=spans if mode == "trace" else []))
                self.assertEqual(len(records), count)
                self.assertEqual({r["image"] for r in records}, set(ids[:80]))
                for valid in (True, False):
                    if not valid:
                        records[-1]["image"] = -1
                    log = "\n".join(map(json.dumps, records)).encode()
                    (folder / "calls.jsonl").write_bytes(log)
                    receipt = dict(mode=mode, sha256=hashlib.sha256(log).hexdigest())
                    (folder / "complete.json").write_text(json.dumps(receipt))
                    if valid:
                        with redirect_stdout(io.StringIO()):
                            analyze(folder)
                            if mode == "trace":
                                path = folder / "slices.json"
                                evidence = [dict(key=k, spans=[[1, 5, "gap"]])
                                            for k in calls(mode, ids) if k["slot"] >= 0]
                                path.write_text(json.dumps(dict(receipt, requests=evidence)))
                                analyze(folder, path)
                    else:
                        with self.assertRaises(ValueError):
                            analyze(folder)

    def test_tail_switch(self):
        # Removing work on the formerly slowest call moves the tail to another call.
        requests = [(10000000, [(0, 4000000, "x")]), (9000000, [])]
        self.assertAlmostEqual(headroom(requests)["x"], 1.1)
        with self.assertRaises(ValueError):
            headroom([(50, [(0, 40, "wait"), (10, 20, "kernel")])])

    def test_host_paths(self):
        with patch.dict("sys.modules", {"onnxruntime": Mock()}):
            from open_runtime import Runtime

        workspace = Mock()
        workspace.select.return_value = np.array(
            [[1, 0, .15, 1, 1, 2, 2], [3, 0, .15, 1, 1, 2, 2]], np.float32)
        raw = np.zeros((1, 300, 6), np.float32)
        raw[0, :2, 4] = .15
        raw[0, 1, 5] = 1
        for ranked in (False, True):
            net = SimpleNamespace(session=Mock(), io=Mock(), ranked=ranked, trt=False,
                                  active=80, output=Mock())
            net.output.numpy.return_value = raw
            net.run = lambda workspace: Runtime.run(net, workspace)
            reference = Runtime.final(net, workspace)
            rows, start, spans = traced_final(net, workspace)
            self.assertGreater(start, 0)
            self.assertEqual(rows[:, 0].tolist(), [0, 1] if ranked else [1])
            check_output(rows, 2, [], (reference, 2, []))
            self.assertEqual(len(headroom([(spans[-1][1], spans)])), 4)
            rows[0, 2] = np.nextafter(rows[0, 2], np.float32(1))
            with self.assertRaises(ValueError):
                check_output(rows, 2, [], (reference, 2, []))
        raw[0, -1, 5] = 80
        with self.assertRaises(ValueError):
            traced_final(net, workspace)
