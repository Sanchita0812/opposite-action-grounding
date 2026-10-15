import json
import sys
from pathlib import Path

import cv2
import numpy as np

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
video_dir, out_dir = Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
STEP, PAD, MAX_FRAMES, COLS, W = 0.5, 1.0, 24, 6, 320

index = []
for c in cases:
    path = video_dir / f"{c['vid']}.mp4"
    if not path.exists():
        index.append({**c, "sheet": None, "status": "video not in the TimeLens copy"})
        continue
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    length = n / fps
    times = []
    for _, s, e in c["labelled"]:
        t = max(0.0, s - PAD)
        while t <= min(length, e + PAD):
            times.append(round(t, 2))
            t += STEP
    times = sorted(set(times))
    if len(times) > MAX_FRAMES:
        times = [times[i] for i in np.linspace(0, len(times) - 1, MAX_FRAMES).round().astype(int)]
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (W, int(frame.shape[0] * W / frame.shape[1])))
        inside = any(s <= t <= e for _, s, e in c["labelled"])
        cv2.rectangle(frame, (0, 0), (W - 1, frame.shape[0] - 1), (0, 200, 0) if inside else (90, 90, 90), 3)
        cv2.putText(frame, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(frame)
    cap.release()
    if not tiles:
        index.append({**c, "sheet": None, "status": "no frames decoded"})
        continue
    h = tiles[0].shape[0]
    tiles = [cv2.resize(t, (W, h)) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
    grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
    lines = [f"case {c['case']} | {c['vid']} | edit level {c['level']} | video {length:.1f}s, Charades says {c['charades_length']:.1f}s",
             f"EDITED (labelled irrelevant): {c['edit']}",
             "Charades label: " + "; ".join(f"{a} {s:.1f}-{e:.1f}s" for a, s, e in c["labelled"]),
             f"original query: {c['orig']}  {c['orig_window']}",
             "green frame = inside the labelled interval"]
    header = np.full((26 * len(lines) + 10, grid.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    name = f"case{c['case']:02d}_{c['vid']}.jpg"
    cv2.imwrite(str(out_dir / name), np.vstack([header, grid]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    index.append({**c, "sheet": name, "status": "ok", "video_length": length, "frames": len(tiles)})

(out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
ok = [x for x in index if x["status"] == "ok"]
gap = max(abs(x["video_length"] - x["charades_length"]) for x in ok)
print(f"{len(ok)} sheets written, {len(index) - len(ok)} skipped: "
      f"{[(x['vid'], x['status']) for x in index if x['status'] != 'ok']}; "
      f"max length gap to Charades {gap:.2f} s")
