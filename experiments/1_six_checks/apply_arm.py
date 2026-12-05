"""Apply one trained fixer to the ~3 m evaluation frames of the eight roads. usage: apply_arm.py <reimpl|reimpl_noref|difix_ft> <ckpt> <out_name>"""
import os, sys, time
import numpy as np, torch
from PIL import Image
from fixers.apply import eval_items, ref_path
ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
PAIRS, OUT, KIND, CKPT, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
if KIND == "difix_ft":
    from fixers.registry import load_fixer
    fix = load_fixer("difix_ft", CKPT)
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__import__("fixers").__file__)), "difix_reimpl"))
    from infer import load as load_reimpl
    f = load_reimpl("ours", CKPT, use_ref=(KIND == "reimpl"))
n = 0; t0 = time.time()
for road in ROADS:
    for m in [m for m in eval_items(PAIRS, road) if not m["onpath_test"] and 1.0 < abs(m["offset_m"]) <= 4.5]:
        p = f"{OUT}/{NAME}/{m['path']}"
        if os.path.exists(p): continue
        if KIND == "difix_ft":
            img = torch.from_numpy(np.array(Image.open(f"{PAIRS}/{m['path']}").convert("RGB"))).float().cuda() / 255
            o = fix(img, None); o = Image.fromarray((o.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8))
        else:
            img = Image.open(f"{PAIRS}/{m['path']}").convert("RGB"); rp, _ = ref_path(PAIRS, m)
            o = f(img, Image.open(rp).convert("RGB"))
        os.makedirs(os.path.dirname(p), exist_ok=True); o.save(p + ".tmp.png"); os.rename(p + ".tmp.png", p); n += 1
    print(road, n, f"{time.time() - t0:.0f}s", flush=True)
print("done", NAME, n, flush=True)
