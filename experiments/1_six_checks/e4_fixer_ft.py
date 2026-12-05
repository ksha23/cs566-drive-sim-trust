"""Experiment 4: fine-tune NVIDIA Fixer on our Para-Lane pairs (same items and variant weights as Difix-FT), pilot trainer."""
import argparse, json, os, random, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.environ["NVF"])            # src/fixers/nv_fixer
import finetune_pilot as P                        # build / step / validate / to_t (unchanged)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--minutes", type=float, default=58); ap.add_argument("--val_every", type=int, default=1000); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
W = {"full": 1.0, "underfit": 0.5, "cycle": 1.0, "identity": 0.6}          # fixers/unet/train.py VARIANT_WEIGHT
items = [m for s in P.TRAIN for m in json.load(open(f"{P.DATA}/pairs/{s}/meta.json")) if m["variant"] in W and not m["onpath_test"]]
cnt = {v: sum(m["variant"] == v for m in items) for v in W}
w = np.array([W[m["variant"]] / cnt[m["variant"]] for m in items]); w /= w.sum()
rng = np.random.default_rng(0); random.seed(0); torch.manual_seed(0)


def batch():
    m = items[rng.choice(len(items), p=w)]
    x, y = P.to_t(f"{P.DATA}/pairs/{m['path']}"), P.to_t(f"{P.DATA}/pairs/{m['real']}")
    fg = torch.from_numpy(np.array(Image.open(f"{P.DATA}/pairs/{m['fg']}").resize(P.SIZE, Image.NEAREST)) > 127)[None].float()
    if rng.random() < 0.5:
        x, y, fg = x.flip(-1), y.flip(-1), fg.flip(-1)
    return x[None].cuda(), y[None].cuda(), fg[None].cuda()


P.import_fixer_module(); print("unwrapped", P.unpatch_no_grad(), flush=True)
import lpips
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
lpa = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
val = [m for m in json.load(open(f"{P.DATA}/pairs/scene_19/meta.json")) if m["variant"] == "full"]
val = [m for k, m in enumerate(val) if m["onpath_test"] or k % 6 == 0]      # as Difix-FT's validation items (every=6)
if a.smoke: a.steps, a.val_every, val = 4, 2, val[:4]
model, params, opt = P.build("fp32m_adam8"); torch.cuda.reset_peak_memory_stats()
v = P.validate(model, val, lpa); print(f"VAL step 0: lpips {v:.4f} ({len(val)} imgs)", flush=True)
t0 = time.time(); run, log, best, s = [], [dict(step=0, val=v)], dict(val=v, step=0), 0
while s < a.steps and time.time() - t0 < a.minutes * 60:
    x, y, fg = batch(); run.append(P.step(model, params, opt, lp, x, y, fg, rng)); s += 1
    if s % 50 == 0 or a.smoke:
        r = np.mean(run, 0); run = []; print(f"step {s} l2 {r[0]:.4f} lpips {r[1]:.4f} {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
    if s % a.val_every == 0 or s == a.steps:
        v = P.validate(model, val, lpa); log.append(dict(step=s, val=v)); print(f"VAL step {s}: lpips {v:.4f}", flush=True)
        if v < best["val"]:
            best = dict(val=v, step=s); torch.save({k: t.to(torch.bfloat16) if t.is_floating_point() else t for k, t in model.state_dict().items()}, f"{a.out}/best.pt")
json.dump(dict(log=log, best=best, steps=s, counts=cnt, n_val=len(val)), open(f"{a.out}/ft_log.json", "w"), indent=1); print("done", s, best, flush=True)
