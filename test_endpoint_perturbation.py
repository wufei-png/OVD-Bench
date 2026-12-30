import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from endpoint_path import calls, history
from endpoint_perturbation import evaluate


class Perturbation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folders = [Path(self.tmp.name) / name for name in ("aa", "host", "gpu")]
        self.rows = []
        for i, folder in enumerate(self.folders):
            folder.mkdir()
            mode = "aa" if i == 0 else "trace"
            records = []
            for j, key in enumerate(calls(mode, history()[:, 0])):
                ns = 20000000 + key["block"] * 100000 + i * 200000
                names = ["ort", "sync"] + (["select", "nms"] if key["tag"] == "yoloe" else ["numpy", "ranked_rows"])
                spans = [[0, ns-3, names[0]]] + [[ns-3+k, ns-2+k, names[k+1]] for k in range(3)]
                records.append(dict(key, ns=ns, start_ns=i*10**14+j*10**8, caller_ns=ns+1,
                                    candidates=1, final_bytes=28, spans=spans if i else []))
            self.rows.append(records)
            self.write(i)

    def write(self, i, **changes):
        folder = self.folders[i]
        log = "\n".join(map(json.dumps, self.rows[i])).encode()
        (folder/"calls.jsonl").write_bytes(log)
        receipt = dict(mode="trace" if i else "aa", gpu_trace=i==2, device="L4", seal="x",
                       placement={}, sha256=hashlib.sha256(log).hexdigest())
        receipt.update(changes)
        (folder/"complete.json").write_text(json.dumps(receipt))

    def evaluate(self):
        with redirect_stdout(StringIO()):
            return evaluate(self.folders)

    def test_exact_limit_and_pairs(self):
        result = self.evaluate()
        self.assertFalse(result["perturbation_stop"])
        for repeat in result["models"]["yoloe"]:
            self.assertEqual(len(repeat["host_vs_aa"]), 6)
            self.assertTrue(all(r["paired_ms"]["p50"] == .2 for r in repeat["host_vs_aa"]))
            self.assertEqual(repeat["gpu_vs_host"]["paired_ms"]["p50"], .2)
        for row in self.rows[2]:
            row["ns"] += 1
            row["caller_ns"] += 1
            row["spans"][-1][1] += 1
        self.write(2)
        self.assertTrue(self.evaluate()["perturbation_stop"])

    def test_mismatches(self):
        for changes in (dict(gpu_trace=False), dict(seal="wrong")):
            self.write(2, **changes)
            with self.assertRaises(ValueError):
                self.evaluate()
        self.rows[2][0]["image"] = -1
        self.write(2)
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_unstable(self):
        for r in self.rows[0]:
            if r["arm"] == "A":
                r["ns"] += 200001
                r["caller_ns"] += 200001
        self.write(0)
        with self.assertRaisesRegex(ValueError, "Unstable"):
            self.evaluate()
