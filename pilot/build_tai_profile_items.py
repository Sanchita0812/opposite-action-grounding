import json
import sys
from pathlib import Path

flip, out = Path(sys.argv[1]), Path(sys.argv[2])
items = json.loads(flip.read_text(encoding="utf-8"))
own = sorted(k for k, v in items.items() if v["tier"] == "own_video")[:50]
assert len(own) == 50, len(own)
out.write_text(json.dumps({k: items[k] for k in own}, indent=0), encoding="utf-8", newline="\r\n")
print(f"{len(own)} own-video items from {flip.name}, first {own[0]}, last {own[-1]}")
