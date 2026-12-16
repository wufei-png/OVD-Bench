"""Independent count check for the 128 image outputs."""
from model.vocabulary import K
import csv
import sys
from pathlib import Path
import numpy as np

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
counts = {}
for path in sorted(Path(sys.argv[2]).glob('*.bin')):
    x = np.fromfile(path, np.float32).reshape(84,33600)
    counts[path.name] = np.count_nonzero(x[4:4+K].max(axis=0) >= np.float32(.15))
assert len(counts) == 128 and len(rows) == 1280
assert set(counts) == {r['sample'] for r in rows}
assert all(counts[r['sample']] == int(r['candidates']) for r in rows)
print('NumPy agrees on candidate counts for all 128 tensors')
