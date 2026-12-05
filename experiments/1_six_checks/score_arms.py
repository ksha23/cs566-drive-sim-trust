"""Score arms exactly as src/eval/evaluate.py does (its own functions), only on frames where an arm's output exists.
usage: score_arms.py <out.json> <items: all|sub4> name=root [name=root ...]   (raw is always included)"""
import json, os, sys
import numpy as np, torch
from PIL import Image
from common.config import DATA, YOLO_WEIGHTS
from eval.evaluate import marking_mask, mark_agree, MOVABLE
from eval.metrics import Metrics
from fixers.apply import eval_items
from ultralytics import YOLO
OUT, WHICH = sys.argv[1], sys.argv[2]; ARMS = [a.split("=", 1) for a in sys.argv[3:]]; PAIRS = f"{DATA}/pairs"
ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
yolo = YOLO(YOLO_WEIGHTS); M = Metrics("cuda"); rows = []
def det(img):
    r = yolo(np.ascontiguousarray(img[..., ::-1]), verbose=False, conf=0.3, device=0)[0].boxes
    return r.xyxy.cpu().numpy(), r.cls.cpu().numpy().astype(int)
for s in ROADS:
    it = [m for m in eval_items(PAIRS, s) if not m["onpath_test"] and 1.0 < abs(m["offset_m"]) <= 4.5]
    if WHICH == "sub4": it = it[::4]
    for m in it:
        have = [("raw", f"{PAIRS}/{m['path']}")] + [(n, f"{r}/{m['path']}") for n, r in ARMS if os.path.exists(f"{r}/{m['path']}")]
        if len(have) < 2: continue
        real = np.array(Image.open(f"{PAIRS}/{m['real']}")); fg = np.array(Image.open(f"{PAIRS}/{m['fg']}")) > 127; gmask = marking_mask(real, fg)
        G = torch.from_numpy(real).float().cuda() / 255; FG = torch.from_numpy(fg).cuda()
        for n, p in have:
            x = np.array(Image.open(p).convert("RGB")); r = M(torch.from_numpy(x).float().cuda() / 255, G, FG); f1, pr, rc = mark_agree(marking_mask(x, fg), gmask)
            b, c = det(x); hall = 0
            for x1, y1, x2, y2 in b[np.isin(c, list(MOVABLE))].astype(int):
                patch = fg[max(y1, 0):y2, max(x1, 0):x2]; hall += int(patch.size == 0 or patch.mean() < 0.3)
            rows.append(dict(scene=m["scene"], src=m["src"], dst=m["dst"], ts=m["ts"], offset_m=m["offset_m"], method=n, lpips=float(r["lpips"]),
                             mark_f1=float(f1), mark_prec=float(pr), mark_rec=float(rc), spurious=hall))
    print(s, len(rows), flush=True); json.dump(rows, open(OUT, "w"))
print("done", len(rows))
