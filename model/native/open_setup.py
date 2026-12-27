"""Download only the public inputs required for the selected experiment."""

from pathlib import Path
import shutil
import subprocess
import zipfile

from prompts import FILES, check

ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
CLIP = "https://codeload.github.com/ultralytics/CLIP/zip/88ade288431a46233f1556d1e141901b3ef0a36b"
MODELS = {
    "world": (
        "yolov8s-worldv2.pt",
        "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
    ),
    "yoloe": (
        "yoloe-v8s-seg.pt",
        "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536",
    ),
    "yoloe26": (
        "yoloe-26s-seg.pt",
        "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654",
    ),
}


def download(name, url, sha):
    path = Path(name)
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "--retry", "4", "-fsSL", url, "-o", tmp], check=True)
        check(tmp, sha)
        tmp.replace(path)
    check(path, sha)
    return path


def prepare(tag):
    assets = ASSETS.replace("v8.3.0", "v8.4.0") if tag == "yoloe26" else ASSETS
    name, sha = MODELS[tag]
    download(name, assets + name, sha)
    name, sha = FILES[tag]
    base = (
        f"https://openaipublic.blob.core.windows.net/clip/models/{sha}/"
        if tag == "world"
        else assets
    )
    download(name, base + name, sha)
    archive = download(
        "clip.zip",
        CLIP,
        "a54e824d1215d8a92d61eaf0f2a431ca52af684d32f727d3f79db83faa4cc25b",
    )
    with zipfile.ZipFile(archive) as z:
        for item in z.namelist():
            if "/clip/" in item and not item.endswith("/"):
                dst = Path("clip") / Path(item).name
                dst.parent.mkdir(exist_ok=True)
                dst.write_bytes(z.read(item))


def evaluation_data():
    archives = [
        (
            "val.zip",
            COCO + "zips/val2017.zip",
            "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        ),
        (
            "annotations.zip",
            COCO + "annotations/annotations_trainval2017.zip",
            "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        ),
        (
            "lvis.zip",
            "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip",
            "5cae9a3c79aadb667550c2b5dcf7f4d86e059a41ec91ef690225b667e28e9ba5",
        ),
    ]
    for name, url, sha in archives:
        with zipfile.ZipFile(download(name, url, sha)) as z:
            for item in z.namelist():
                if item.endswith(".jpg"):
                    path = Path("val2017") / Path(item).name
                elif Path(item).name in ("instances_val2017.json", "lvis_v1_val.json"):
                    path = Path(item).name
                else:
                    continue
                path.parent.mkdir(exist_ok=True)
                with z.open(item) as src, path.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
