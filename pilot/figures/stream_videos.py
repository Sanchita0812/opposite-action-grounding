import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/datasets/TencentARC/TimeLens-Bench/resolve/5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9/"
       "video_shards/charades/charades_shard_01.tar.gz")
want = set(json.loads(Path(sys.argv[1]).read_text()))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
want -= {p.stem for p in out.glob("*.mp4")}
print(len(want), "videos to fetch", flush=True)
t0, seen = time.time(), 0
req = urllib.request.Request(URL, headers={"User-Agent": "generic-client"})
with urllib.request.urlopen(req) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
    for member in tar:
        seen += 1
        stem = Path(member.name).stem
        if member.isfile() and stem in want:
            (out / f"{stem}.mp4").write_bytes(tar.extractfile(member).read())
            want.discard(stem)
            print(f"{stem} ({seen} entries in, {time.time() - t0:.0f} s, {len(want)} left)", flush=True)
            if not want:
                break
print("missing:", sorted(want), flush=True)
