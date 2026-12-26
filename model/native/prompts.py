"""Ordered text features for the two public checkpoints."""

import hashlib
import os
from pathlib import Path

import numpy as np

FILES = {
    "world": (
        "ViT-B-32.pt",
        "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    ),
    "yoloe": (
        "mobileclip_blt.ts",
        "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54",
    ),
    "yoloe26": (
        "mobileclip2_b.ts",
        "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
    ),
}
COUNTS = (1, 5, 20, 40, 80)


def validate(names):
    names = tuple(s.strip() for s in names)
    if not 1 <= len(names) <= 80 or not all(names) or len(set(names)) != len(names):
        raise ValueError("Use 1 to 80 distinct nonempty phrases")
    return names


def check(path, sha):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    if h.hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {path}")


class Vocabulary:
    def __init__(self, model):
        self.model = model
        self.file, sha = FILES[model]
        self.dir = Path("embeddings") / (model + "-" + sha[:16] + "-v1")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.encoder = None
        self.cache = {}
        self.last = None
        self.feature = None
        self.encoded = 0

    def encode(self, names):
        import clip
        import torch

        if self.encoder is None:
            check(self.file, FILES[self.model][1])
            torch.set_num_threads(4)
            if self.model == "world":
                self.encoder = clip.load(str(Path(self.file).resolve()), device="cpu")[
                    0
                ].eval()
            else:
                self.encoder = torch.jit.load(self.file, map_location="cpu").eval()
        with torch.inference_mode():
            tokens = clip.tokenize(list(names), truncate=False)
            out = (
                self.encoder.encode_text(tokens)
                if self.model == "world"
                else self.encoder(tokens)
            )
            return torch.nn.functional.normalize(out.float(), dim=-1).numpy()

    def features(self, names):
        names = validate(names)
        if self.last == names:
            return self.feature
        missing = {}
        for name in names:
            if name in self.cache:
                continue
            file = self.dir / (hashlib.sha256(name.encode()).hexdigest() + ".npy")
            if file.is_file():
                vec = np.load(file, allow_pickle=False)
                if (
                    vec.shape != (512,)
                    or vec.dtype != np.float32
                    or not np.isfinite(vec).all()
                ):
                    raise ValueError(f"Invalid cached feature {file}")
                self.cache[name] = vec
            else:
                missing[name] = file
        if missing:
            for (name, file), value in zip(
                missing.items(), self.encode(missing), strict=True
            ):
                tmp = file.with_suffix(f".{os.getpid()}.npy")
                np.save(tmp, value)
                tmp.replace(file)
                self.cache[name] = value.copy()
                self.encoded += 1
        self.feature = np.stack([self.cache[n] for n in names])[None]
        self.last = names
        return self.feature


if __name__ == "__main__":
    from vocabulary import COCO
    from time import perf_counter

    for tag in ("world", "yoloe"):
        encoder = Vocabulary(tag)
        for label, names in [
            ("first", COCO[:5]),
            ("repeat", COCO[:5]),
            ("reverse", COCO[:5][::-1]),
            ("edit", COCO[:4] + ("a red backpack",)),
            ("all", COCO),
        ]:
            start = perf_counter()
            before = encoder.encoded
            x = encoder.features(names)
            print(
                tag,
                label,
                encoder.encoded - before,
                round((perf_counter() - start) * 1000, 3),
                flush=True,
            )
        np.save(tag + ".npy", x)
