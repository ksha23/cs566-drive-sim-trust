"""Example figure for the reference-photo test. Frames chosen by a rule (largest drop in spurious vehicles A to B for released Difix-ref, at most one per road, ties by name); boxes mark vehicles that the real photo does not have."""
import json, os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
T = os.path.expanduser("~/cs566/scratch_reftest"); D = os.path.expanduser("~/cs566/data/D/pairs"); F = "difix_ref"
from ultralytics import YOLO
from common.config import YOLO_WEIGHTS
yolo = YOLO(YOLO_WEIGHTS); MOV = {0, 1, 2, 3, 5, 7}
def boxes(img, fg):
    r = yolo(np.ascontiguousarray(img[..., ::-1]), verbose=False, conf=0.3, device="cpu")[0].boxes; out = []
    for b, c in zip(r.xyxy.numpy(), r.cls.numpy().astype(int)):
        if c in MOV:
            x1, y1, x2, y2 = b.astype(int); p = fg[max(y1, 0):y2, max(x1, 0):x2]
            if p.size == 0 or p.mean() < 0.3: out.append((x1, y1, x2, y2))
    return out
S = {}
for r in json.load(open(f"{T}/scores/e1.json")): S.setdefault((r["scene"], r["src"], r["dst"], str(r["ts"])), {})[r["method"]] = r["spurious"]
it = {(m["scene"], m["src"], m["dst"], str(m["ts"])): m for m in json.load(open(f"{T}/out/items_{F}.json"))}
c = sorted([(S[k][f"{F}_A"] - S[k][f"{F}_B"], k) for k in S if f"{F}_A" in S[k]], key=lambda x: (-x[0], x[1])); pick, seen = [], set()
for d, k in c:
    if k[0] not in seen: seen.add(k[0]); pick.append(k)
    if len(pick) == 4: break
W, H = 620, 349; fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
for n, k in enumerate(pick):
    m = it[k]; fg = np.array(Image.open(f"{D}/{m['fg']}").resize((960, 540))) > 127; ref = np.array(Image.open(m["ref"]).convert("RGB")); rfg = np.array(Image.open(m["ref"].replace("/real/", "/fg/")).convert("L")) > 127
    pr = cv2.inpaint(ref, cv2.dilate(rfg.astype(np.uint8), np.ones((9, 9), np.uint8)), 6, cv2.INPAINT_TELEA)
    A = np.array(Image.open(f"{T}/out/{F}/A/{m['path']}").convert("RGB")); B = np.array(Image.open(f"{T}/out/{F}/B/{m['path']}").convert("RGB"))
    tiles = [("The real photo", np.array(Image.open(f"{D}/{m['real']}").convert("RGB")), []), ("The reference photo the fixer sees", ref, []),
             ("Fixer with that reference", A, boxes(A, fg)), ("Fixer, vehicles hidden in the reference", B, boxes(B, fg))]
    g = Image.new("RGB", (2 * W + 8, 2 * (H + 30) + 8), "white")
    for j, (l, im, bx) in enumerate(tiles):
        im = Image.fromarray(im); dr = ImageDraw.Draw(im)
        for b in bx: dr.rectangle(b, outline=(220, 40, 40), width=4)
        im = im.resize((W, H)); x, y = (j % 2) * (W + 8), (j // 2) * (H + 34); g.paste(im, (x, y + 26)); ImageDraw.Draw(g).text((x + 2, y + 3), l, fill="black", font=fnt)
    g.save(f"{T}/ex{n}_{k[0]}.jpg", quality=90); print(n, k, "boxes A", len(boxes(A, fg)), "B", len(boxes(B, fg)))
