import os, glob, hashlib, collections
import numpy as np, cv2
D = os.path.expanduser("~/cs566/data/D/pairs"); X = os.path.expanduser("~/cs566/data/D/paralane/extracted/0315")
S = ["scene_20", "scene_21", "scene_22", "scene_23", "scene_24", "scene_19", "scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
# 1. identical files and identical frame times across roads
h, names = collections.defaultdict(list), collections.defaultdict(set)
for s in S:
    for f in glob.glob(f"{D}/{s}/real/*/*.png"):
        h[hashlib.md5(open(f, "rb").read()).hexdigest()].append(os.path.relpath(f, D)); names[os.path.basename(f)].add(s)
dup = [v for v in h.values() if len({p.split("/")[0] for p in v}) > 1]; print("identical picture files shared by two roads:", len(dup), dup[:3]); cr = {k: v for k, v in names.items() if len(v) > 1}; print("frame times appearing in two roads:", len(cr), list(cr.items())[:3])
# 2. near-identical pictures (32x18 thumbnails, mean absolute difference) between every test road and every train/val road
T = {}
for s in S:
    fs = sorted(glob.glob(f"{D}/{s}/real/*/*.png")); T[s] = (fs, np.stack([cv2.resize(cv2.imread(f, 0), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for f in fs]))
print("\nclosest thumbnail distance (gray levels); same-road neighbors in time are typically a few levels apart")
for s in S[6:]:
    r = []
    for q in S[:6]:
        d = np.abs(T[s][1][:, None, :] - T[q][1][None, :, :]).mean(-1); r.append(f"{q[6:]}:{d.min():.1f}")
    print(" ", s, " ".join(r))
# 3. the suspicious pair: which frames match, and what they look like
sift = cv2.SIFT_create(2500); bf = cv2.BFMatcher()
def ft(f):
    im = cv2.imread(f, 0); m = np.full(im.shape, 255, np.uint8); m[int(0.75 * im.shape[0]):] = 0; fg = cv2.imread(f.replace("/real/", "/fg/"), 0)
    if fg is not None and fg.shape == im.shape: m[cv2.dilate(fg, np.ones((15, 15))) > 127] = 0
    k, d = sift.detectAndCompute(im, m); return np.float32([p.pt for p in k]), d
a, b = [sorted(glob.glob(f"{D}/{s}/real/clip_0/*.png")) for s in ("scene_4", "scene_19")]; A = [(f, *ft(f)) for f in a[:: max(1, len(a) // 14)]]; B = [(f, *ft(f)) for f in b[:: max(1, len(b) // 14)]]; best = []
for fa, pa, da in A:
    for fb, pb, db in B:
        g = [m for m, n in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        if len(g) >= 12:
            F, mk = cv2.findFundamentalMat(pa[[m.queryIdx for m in g]], pb[[m.trainIdx for m in g]], cv2.FM_RANSAC, 2.0, 0.99); n = 0 if mk is None else int(mk.sum())
            uq = len({m.trainIdx for m, k in zip(g, mk.ravel()) if k}) if n else 0; best.append((n, uq, len(g), os.path.relpath(fa, D), os.path.relpath(fb, D)))
best.sort(reverse=True); print("\nbest pairs scene_4 / scene_19: (inliers, distinct points hit in scene_19, raw matches, files)"); [print("  ", x) for x in best[:5]]
ia, ib = cv2.imread(f"{D}/{best[0][3]}"), cv2.imread(f"{D}/{best[0][4]}"); print("pixel difference of that pair:", float(np.abs(ia.astype(int) - ib.astype(int)).mean())); cv2.imwrite(os.path.expanduser("~/cs566/scratch_reftest/dup_pair.jpg"), np.hstack([ia, ib]))
