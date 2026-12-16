"""Class-aware greedy NMS in padded input coordinates."""
import numpy as np


def corners(rows):
    center = rows[:, 3:5]
    half = rows[:, 5:7] * .5
    return np.column_stack((center - half, center + half))


def nms(rows, threshold=.45):
    boxes = corners(rows)
    area = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    order = np.argsort(-rows[:, 2], kind="stable")
    kept = []
    while order.size:
        i, rest = order[0], order[1:]
        kept.append(i)
        overlap = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
        intersection = np.prod(np.maximum(overlap, 0), axis=1)
        union = area[i] + area[rest] - intersection
        order = rest[(rows[i, 1] != rows[rest, 1]) | (intersection <= threshold * union)]
    return rows[kept]
