"""Score raw + methods on the EUVS L3 and MV2 test items with the published functions. usage: x3_score.py <out.json> <dataset: euvs|mv2> name=root ..."""
import json, os, sys
import numpy as np, torch
from PIL import Image
from common.config import YOLO_WEIGHTS
from eval.evaluate import marking_mask, mark_agree, MOVABLE
from eval.metrics import Metrics
from ultralytics import YOLO
OUT, DS = sys.argv[1], sys.argv[2]; ARMS = [a.split("=", 1) for a in sys.argv[3:]]; D = os.path.expanduser("~/cs566/data/D")
if DS == "euvs": items, root = json.load(open(f"{D}/euvs/out/L3/meta_all.json")), f"{D}/euvs/out"
else: items, root = [m for d in ("car2scooty", "scooty2car") for m in json.load(open(f"{D}/mv2/out/{d}/meta_all.json")) if m["kind"] == "cross"], f"{D}/mv2/out"
yolo = YOLO(YOLO_WEIGHTS); M = Metrics("cuda"); rows = []
def det(img):
    r = yolo(np.ascontiguousarray(img[..., ::-1]), verbose=False, conf=0.3, device=0)[0].boxes; return r.xyxy.cpu().numpy(), r.cls.cpu().numpy().astype(int)
for n, m in enumerate(items):
    real = np.array(Image.open(f"{root}/{m['real']}").convert("RGB")); fg = np.array(Image.open(f"{root}/{m['fg']}")) > 127; gm = marking_mask(real, fg); G = torch.from_numpy(real).float().cuda() / 255; FG = torch.from_numpy(fg).cuda()
    for name, p in [("raw", f"{root}/{m['path']}")] + [(a, f"{r}/{m['path']}") for a, r in ARMS]:
        if not os.path.exists(p): continue
        x = np.array(Image.open(p).convert("RGB")); x = x if x.shape == real.shape else np.array(Image.fromarray(x).resize(real.shape[1::-1], Image.BICUBIC))
        r = M(torch.from_numpy(x).float().cuda() / 255, G, FG); f1, pr, rc = mark_agree(marking_mask(x, fg), gm); b, c = det(x); hall = 0
        for x1, y1, x2, y2 in b[np.isin(c, list(MOVABLE))].astype(int):
            q = fg[max(y1, 0):y2, max(x1, 0):x2]; hall += int(q.size == 0 or q.mean() < 0.3)
        rows.append(dict(method=name, scene=m["scene"], seq=str(m.get("channel")) if DS == "euvs" else m["dir"], name=m["name"], lpips=float(r["lpips"]), mark_f1=float(f1), spurious=hall))
    if n % 100 == 0: print(n, flush=True)
json.dump(rows, open(OUT, "w")); print("done", len(rows))
