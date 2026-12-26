"""Encode raw blank controls on CPU without using the prompt cache."""

import argparse
import hashlib
from pathlib import Path

import clip
import numpy as np
import torch

from prompts import FILES, check


def encode(checkpoint, output):
    check(checkpoint, FILES["world"][1])
    torch.set_num_threads(4)
    encoder = clip.load(str(checkpoint.resolve()), device="cpu")[0].eval()
    tokens = clip.tokenize(["", " "], truncate=False)
    with torch.inference_mode():
        rows = torch.nn.functional.normalize(
            encoder.encode_text(tokens).float(), dim=-1
        ).numpy()
    if rows.shape != (2, 512) or not np.allclose(
        np.linalg.norm(rows, axis=1), 1, rtol=0, atol=1e-5
    ):
        raise ValueError("Invalid CLIP rows")
    with output.open("xb") as target:
        np.savez(target, tokens=tokens.numpy(), embeddings=rows)
    print("Torch", torch.__version__)
    for name, token, row in zip(("empty", "space"), tokens, rows, strict=True):
        print(name, token.tolist(), hashlib.sha256(row.tobytes()).hexdigest())
    print(
        "identical tokens",
        torch.equal(*tokens),
        "identical rows",
        rows[0].tobytes() == rows[1].tobytes(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    encode(args.checkpoint, args.output)
