"""Experiment 6: NVIDIA Harmonizer (non-temporal, as released). The released file is a compiled program that needs one
Transformer Engine operation, RMS normalization, which is implemented here from its definition (the same situation as the
shim used for NVIDIA Fixer; not numerically verified against the original library)."""
import json, os, sys, time
import numpy as np, torch
from PIL import Image
DATA = os.path.expanduser(os.environ.get("CS566D_DATA", "~/cs566/data/D")); OUT = sys.argv[1]; LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
lib = torch.library.Library("tex_ts", "DEF")
lib.define("rmsnorm_fwd_inf_ts(Tensor input, Tensor weight, float eps, int a, bool b) -> Tensor")
def rms(x, w, eps, a, b):
    y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
lib.impl("rmsnorm_fwd_inf_ts", rms, "CompositeExplicitAutograd")
m = torch.jit.load(os.path.expanduser("~/cs566/scratch_harmonizer/harmonizer_nontemporal.pt")).eval()   # no map_location: small shape constants stay on the CPU, weights on cuda:0
ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]; n = 0; times = []
with torch.no_grad():
    for s in ROADS:
        meta = [x for x in json.load(open(f"{DATA}/pairs/{s}/meta.json")) if x["variant"] == "full"]
        for k, x in enumerate(meta):
            if x["onpath_test"] or k % 2 or not (1.0 < abs(x["offset_m"]) <= 4.5): continue
            p = f"{OUT}/{x['path']}"
            if os.path.exists(p) or (LIMIT and n >= LIMIT): continue
            im = Image.open(f"{DATA}/pairs/{x['path']}").convert("RGB"); a = torch.from_numpy(np.array(im.resize((1024, 576), Image.BILINEAR))).permute(2, 0, 1).float() / 255 * 2 - 1
            inp = a[None, :, None].to("cuda", torch.bfloat16); t = time.time(); o = m(inp); torch.cuda.synchronize(); times.append(time.time() - t)
            o = (o.float()[0, :, 0] if o.dim() == 5 else o.float()[0]) * 0.5 + 0.5
            if n == 0: print("input", inp.shape, "output", tuple(o.shape), "min/max", float(o.min()), float(o.max()), flush=True)
            im2 = Image.fromarray((o.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).resize(im.size, Image.BILINEAR)
            os.makedirs(os.path.dirname(p), exist_ok=True); im2.save(p); n += 1
        print(s, n, f"{np.median(times[3:] or [0])*1000:.0f} ms/img", flush=True)
