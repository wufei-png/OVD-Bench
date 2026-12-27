"""Fixed estimands and exploratory FP32 cutoff intervals for four-mask replay."""

import numpy as np

FLOOR = float(np.float32(0.001))
SEED = 11827
DRAWS = 2000
AP_DRAWS = 400


def loss_cells(scores, cutoff):
    before, first, rest, after = scores >= np.float32(cutoff)
    loss = before & ~after
    return {
        "00": loss & ~first & ~rest,
        "01": loss & ~first & rest,
        "10": loss & first & ~rest,
        "11": loss & first & rest,
    }


def segments(before, first, rest, after):
    """Yield lower, upper, lower included, cell. Upper is always included."""
    if before < FLOOR or after >= before:
        return
    lower = max(after, FLOOR)
    closed = after < FLOOR
    for upper in sorted({before, first, rest}):
        if upper > before or upper < lower or (upper == lower and not closed):
            continue
        yield lower, upper, closed, f"{int(first >= upper)}{int(rest >= upper)}"
        lower, closed = upper, False


def signed(values):
    before, first, rest, after = np.asarray(values, dtype=np.float64)
    return after - first - rest + before
