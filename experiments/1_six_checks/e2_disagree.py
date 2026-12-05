"""Experiment 2: does disagreement between fixers flag invented lane paint? (PLAN_ADDENDUM.txt). CPU only."""
import json, os, sys
import numpy as np, cv2
from multiprocessing import Pool
cv2.setNumThreads(1)
from common.config import DATA as D
from eval.evaluate import marking_mask
from progressive.faithfusion.halluc_auroc import labels_for, auc_roc, HW
from PIL import Image
ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
FX = ["difix", "difix_ref", "nv_fixer", "difix_ft", "difix_reimpl_ref"]
K = np.ones((11, 11), np.uint8)


def half(p):
    return np.array(Image.open(p).convert("RGB").resize(HW, Image.BILINEAR))


def work(m):
    rng = np.random.default_rng(int(m["ts"]) % 2**31)
    try:
        Z = np.load(f"{D}/faithfusion/maps/{m['scene']}/{m['src']}_to_{m['dst']}/{m['ts']}.npz")
    except Exception:
        return None
    if not all(os.path.exists(f"{D}/fixed/{f}/{m['path']}") for f in FX):
        return None
    fg = np.array(Image.open(f"{D}/pairs/{m['fg']}").convert("L").resize(HW, Image.NEAREST)) > 127
    masks = {}
    for f in FX:
        masks[f] = marking_mask(half(f"{D}/fixed/{f}/{m['path']}"), fg)
    dil = {f: cv2.dilate(masks[f].astype(np.uint8), K) > 0 for f in FX}
    out = {}
    gain, alpha = Z["gain"].astype(np.float32), Z["alpha"].astype(np.float32)
    for f in FX:
        (y, road) = labels_for(f, m)["paint"]
        pm = masks[f] & road
        dis = 1 - np.mean([dil[o] for o in FX if o != f], axis=0)          # share of the other fixers that do not paint here
        ip = np.flatnonzero(pm.ravel()); ir = np.flatnonzero(road.ravel())
        if len(ip) == 0 or len(ir) == 0:
            continue
        ip = rng.choice(ip, min(400, len(ip)), replace=False); ir = rng.choice(ir, min(1500, len(ir)), replace=False)
        yv = y.ravel(); d = dis.ravel()
        full = np.where(pm.ravel(), d, 0.0)
        out[f] = dict(p=(np.c_[d[ip], gain.ravel()[ip], 1 - alpha.ravel()[ip]].astype(np.float32), yv[ip].astype(np.uint8)),
                      r=(np.c_[full[ir], gain.ravel()[ir], 1 - alpha.ravel()[ir]].astype(np.float32), yv[ir].astype(np.uint8)))
    return (m["scene"], f"{m['src']}->{m['dst']}", out)


def main(outp):
    items = []
    for s in ROADS:
        meta = [m for m in json.load(open(f"{D}/pairs/{s}/meta.json")) if m["variant"] == "full"]
        items += [m for k, m in enumerate(meta) if (not m["onpath_test"]) and k % 2 == 0 and 1.0 < abs(m["offset_m"]) <= 4.5]
    print(len(items), "frames", flush=True)
    with Pool(8) as pool:
        res = [r for r in pool.imap_unordered(work, items, chunksize=8) if r]
    print(len(res), "frames used", flush=True)
    rng = np.random.default_rng(0); rows = []
    for f in FX:
        L = [r[2][f] for r in res if f in r[2]]
        for key, names in (("p", "painted pixels"), ("r", "road region")):
            S = [l[key][0] for l in L]; Y = [l[key][1] for l in L]
            row = dict(fixer=f, pixels=names, n_images=len(L), pos_rate=float(np.concatenate(Y).mean()))
            for j, sn in enumerate(["disagree", "eig", "one_minus_alpha"]):
                s = np.concatenate([a[:, j] for a in S]); y = np.concatenate(Y); row[f"auroc_{sn}"] = float(auc_roc(s, y))
                bs = []
                for _ in range(200):
                    ii = rng.integers(0, len(L), len(L)); bs.append(auc_roc(np.concatenate([S[i][:, j] for i in ii]), np.concatenate([Y[i] for i in ii])))
                row[f"lo_{sn}"], row[f"hi_{sn}"] = [float(np.nanpercentile(bs, q)) for q in (2.5, 97.5)]
            rows.append(row); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(outp, "w"), indent=1)


main(sys.argv[1])
