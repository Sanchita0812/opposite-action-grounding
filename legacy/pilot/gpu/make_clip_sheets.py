import json
import sys
from pathlib import Path

import cv2
import numpy as np

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
video_dir, out_dir = Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
STEP, MAX_FRAMES, COLS, W = 0.5, 28, 6, 320

index = []
for c in cases:
    cap = cv2.VideoCapture(str(video_dir / f"{c['vid']}.mp4"))
    assert cap.isOpened(), f"cannot open {c['vid']}"
    s, e = c["clip"]
    times = list(np.arange(s, e + 1e-6, STEP).round(2))
    if len(times) > MAX_FRAMES:
        times = [times[i] for i in np.linspace(0, len(times) - 1, MAX_FRAMES).round().astype(int)]
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (W, int(frame.shape[0] * W / frame.shape[1])))
        cv2.putText(frame, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(frame)
    cap.release()
    assert tiles, f"case {c['case']}: no frame decoded"
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
    grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
    lines = [f"case {c['case']} | clip {s:.1f} to {e:.1f} s | {len(times)} frames, read left to right, top to bottom",
             f"which happens in this clip?   1: {c['actions'][0]}   2: {c['actions'][1]}"]
    header = np.full((26 * len(lines) + 10, grid.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    name = f"case{c['case']:02d}.jpg"
    cv2.imwrite(str(out_dir / name), np.vstack([header, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    index.append({"case": c["case"], "sheet": name, "frames": len(tiles)})
(out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
print(f"{len(index)} sheets written to {out_dir}")
