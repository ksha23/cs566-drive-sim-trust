import json, os, sys
import torch
from PIL import Image
sys.path.insert(0, os.environ["NVF"])
from infer import load_fixer, run_one, DATA
ckpt, out = sys.argv[1], sys.argv[2]; lim = int(sys.argv[3]) if len(sys.argv) > 3 else 0
model = load_fixer()
miss = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=False); print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]; n = 0
for s in ROADS:
    meta = [m for m in json.load(open(f"{DATA}/pairs/{s}/meta.json")) if m["variant"] == "full"]
    for k, m in enumerate(meta):
        if m["onpath_test"] or k % 2 or not (1.0 < abs(m["offset_m"]) <= 4.5): continue
        p = f"{out}/{m['path']}"
        if os.path.exists(p) or (lim and n >= lim): continue
        o = run_one(model, Image.open(f"{DATA}/pairs/{m['path']}").convert("RGB"))
        os.makedirs(os.path.dirname(p), exist_ok=True); o.save(p); n += 1
    print(s, n, flush=True)
