"""Rebuild the Charades development and held-out splits from public annotations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


BUILDER = Path(__file__).resolve().parents[1] / "legacy" / "pilot" / "build_vneg_pairs.py"
TIMELENS_REVISION = "5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9"
ANNOTATIONS = "charades-timelens.json"
SOURCES = {
    ANNOTATIONS: (
        "https://huggingface.co/datasets/TencentARC/TimeLens-Bench/resolve/"
        f"{TIMELENS_REVISION}/{ANNOTATIONS}",
        "03fce0f6ae7471d7bbaa0e9b86aaee3688d54884aac81a959fd37c4fc7d1cefd",
    ),
    "Charades.zip": (
        "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip",
        "c616913ef79c2ddde06d9c562eae57bb8901d459d7568a0d27bf09cbf33ae866",
    ),
}
LABEL_FILES = (
    "license.txt", "Charades_v1_classes.txt", "Charades_v1_mapping.txt",
    "Charades_v1_objectclasses.txt", "Charades_v1_verbclasses.txt", "Charades_v1_test.csv",
    "Charades_v1_train.csv",
)

# The original run files used CRLF. See docs/reproduction.md for provenance.
SPLIT_HASHES = {
    "dev": {
        "vneg_anno.json": "4f28c0d8036a9ee365e94c87cd204cf12a33a8cbc0bf3c9ff0843b9efb39f216",
        "vneg_map.json": "670e62cedd0664aab3528da448d47559fb8919939d142b535e6759ca34eb09e6",
        "vneg_meta.json": "b10ec80fd4e3ccb0bded81746dbd19aa6e7fd9ff7d74c3c6dda118673e90c682",
        "vneg_view.json": "7a4a64771da322dc6caebe0194a9fa932ddd0e33508b5fe102aa3be469518a50",
    },
    "heldout": {
        "vneg_anno.json": "09724ffea237bf90d2f28bd90aa18df00847d35ec7033a7ea8069f3d8c8d2224",
        "vneg_map.json": "8c1be2c5f57ba3cc299545bba8b2a0b9e46b18e5f8ae011698f98d1dc6488765",
        "vneg_meta.json": "8b8cc7177472a41d31882e3fa3aaa85999b5cd9988060e93eca017ef9a31ab11",
        "vneg_view.json": "374af374e4cd4f13b460b2b95491fee2e2c430fe6f6940ff00dea82545ef3d4e",
    },
}


def check_hash(data, expected, path):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def prepare_inputs(inputs, scratch):
    for name, (url, expected) in SOURCES.items():
        path = inputs / name
        if path.exists():
            check_hash(path.read_bytes(), expected, path)
        else:
            print(f"Downloading {name}", flush=True)
            with urlopen(url, timeout=60) as response:
                data = response.read()
            check_hash(data, expected, path)
            staged = scratch / name
            staged.write_bytes(data)
            staged.replace(path)

    labels = inputs / "Charades"
    labels.mkdir(exist_ok=True)
    with ZipFile(inputs / "Charades.zip") as archive:
        for name in LABEL_FILES:
            staged = scratch / name
            staged.write_bytes(archive.read(f"Charades/{name}"))
            staged.replace(labels / name)

    ids = json.loads((inputs / ANNOTATIONS).read_bytes())
    # The pinned annotation enumerates all 1,313 video IDs from the Charades shard.
    video_list = scratch / "timelens_charades_videos.txt"
    video_list.write_text("".join(f"{vid}.mp4\n" for vid in sorted(ids)), encoding="utf-8")
    return [sys.executable, "-X", "utf8", BUILDER, inputs / ANNOTATIONS, labels, video_list]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build"),
                        help="directory for inputs, dev, and heldout (default: build)")
    output = parser.parse_args().output.resolve()
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        command = prepare_inputs(inputs, scratch)
        subprocess.run([*command, scratch / "dev"], check=True)
        subprocess.run([*command, scratch / "heldout", scratch / "dev"], check=True)
        for split, files in SPLIT_HASHES.items():
            for name, expected in files.items():
                path = scratch / split / name
                data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                check_hash(data, expected, path)
                path.write_bytes(data)

        for split, files in SPLIT_HASHES.items():
            destination = output / split
            destination.mkdir(exist_ok=True)
            for name in files:
                (scratch / split / name).replace(destination / name)
            print(f"Verified {destination}")


if __name__ == "__main__":
    main()
