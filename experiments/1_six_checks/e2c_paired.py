"""Post-hoc checks of experiment 2 (written after its result was seen): baselines, per-road values, intervals over roads
and lane-pair sequences, and how many other fixers are needed. CPU only."""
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
    rawd = cv2.dilate(marking_mask(half(f"{D}/pairs/{m['path']}"), fg).astype(np.uint8), K) > 0
    for f in FX:
        (y, road) = labels_for(f, m)["paint"]; pm = masks[f] & road; ip = np.flatnonzero(pm.ravel())
        if len(ip) == 0: continue
        ip = rng.choice(ip, min(400, len(ip)), replace=False); oth = [o for o in FX if o != f]
        indep = [o for o in oth if not (o.startswith("difix") and f.startswith("difix"))]     # different model line
        cols = [1 - np.mean([dil[o] for o in oth], axis=0), 1 - rawd.astype(np.float32), gain, 1 - alpha,
                1 - np.mean([dil[o] for o in oth] + [rawd], axis=0)] + [1 - dil[o].astype(np.float32) for o in FX]
        out[f] = (np.stack([np.asarray(c, np.float32).ravel()[ip] for c in cols], 1), y.ravel()[ip].astype(np.uint8))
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
    N = ["disagree4", "not_in_raw", "eig", "one_minus_alpha", "disagree4+raw"] + [f"alone_{o}" for o in FX]
    for f in FX:
        L = [(r[0], r[1], *r[2][f]) for r in res if f in r[2]]; seqs = sorted({(a, b) for a, b, _, _ in L})
        row = dict(fixer=f, n_images=len(L), n_seq=len(seqs), pooled={}, per_road={}, seq_ci={})
        cat = lambda sel, j: auc_roc(np.concatenate([x[2][:, j] for x in sel]), np.concatenate([x[3] for x in sel]))
        by = {q: [x for x in L if (x[0], x[1]) == q] for q in seqs}
        for j, n in enumerate(N):
            row["pooled"][n] = float(cat(L, j))
            if False:
                row["per_road"][n] = {s: float(cat([x for x in L if x[0] == s], j)) for s in ROADS}
                bs = []
                for _ in range(100):
                    pick = [seqs[i] for i in rng.integers(0, len(seqs), len(seqs))]; bs.append(cat([x for q in pick for x in by[q]], j))
                row["seq_ci"][n] = [float(np.nanpercentile(bs, q)) for q in (2.5, 97.5)]
        dd = []
        for _ in range(200):                                                      # paired: the same resampled sequences for both scores
            pick = [x for i in rng.integers(0, len(seqs), len(seqs)) for x in by[seqs[i]]]
            dd.append([cat(pick, 0) - cat(pick, 2), cat(pick, 0) - cat(pick, 1)])
        row["paired_vs_eig"] = [float(cat(L, 0) - cat(L, 2))] + [float(np.nanpercentile([d[0] for d in dd], q)) for q in (2.5, 97.5)]
        row["paired_vs_not_in_raw"] = [float(cat(L, 0) - cat(L, 1))] + [float(np.nanpercentile([d[1] for d in dd], q)) for q in (2.5, 97.5)]
        rows.append(row); print(f, {k: round(v, 3) for k, v in row["pooled"].items()}, flush=True)
    json.dump(rows, open(outp, "w"), indent=1); print("posthoc done")


main(sys.argv[1])
