"""Do a test road and a training road show the same place? SIFT matches with a RANSAC fundamental matrix; foreground objects and the lowest part (ego lane) masked. Control: two lanes of the same road."""
import os, glob, sys
import numpy as np, cv2
from multiprocessing import Pool
cv2.setNumThreads(1); D = os.path.expanduser("~/cs566/data/D/pairs"); sift = cv2.SIFT_create(2500)
TR = ["scene_20", "scene_21", "scene_22", "scene_23", "scene_24", "scene_19"]; TE = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
def feats(a):
    s, c = a; fs = sorted(glob.glob(f"{D}/{s}/real/{c}/*.png")); out = []
    for f in fs[:: max(1, len(fs) // 14)]:
        im = cv2.imread(f, 0); m = np.full(im.shape, 255, np.uint8); fg = cv2.imread(f.replace("/real/", "/fg/"), 0)
        if fg is not None and fg.shape == im.shape: m[cv2.dilate(fg, np.ones((15, 15))) > 127] = 0
        m[int(0.75 * im.shape[0]):] = 0; k, d = sift.detectAndCompute(im, m); out.append((np.float32([p.pt for p in k]), d))
    return (s, c), out
bf = cv2.BFMatcher()
def inl(a, b):
    if a[1] is None or b[1] is None or len(a[1]) < 8 or len(b[1]) < 8: return 0
    g = [m for m, n in (x for x in bf.knnMatch(a[1], b[1], k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(g) < 12: return 0
    F, mk = cv2.findFundamentalMat(a[0][[m.queryIdx for m in g]], b[0][[m.trainIdx for m in g]], cv2.FM_RANSAC, 2.0, 0.99)
    return 0 if mk is None else int(mk.sum())
F = {}
def pair(p): return p, max(inl(x, y) for x in F[p[0]] for y in F[p[1]])
if __name__ == "__main__":
    with Pool(12) as pool: F.update(dict(pool.map(feats, [(s, c) for s in TR + TE for c in ("clip_0", "clip_1")])))
    jobs = [((s, "clip_0"), (t, "clip_0")) for s in TE for t in TR] + [((s, "clip_0"), (s, "clip_1")) for s in TE + TR]
    with Pool(12) as pool: R = dict(pool.map(pair, jobs, chunksize=1))
    print("best inlier matches between any two sampled frames. test road vs each training/validation road; last column: control, same road, other lane")
    print("          " + " ".join(f"{t[6:]:>6s}" for t in TR) + "   control")
    for s in TE: print(f"{s:9s} " + " ".join(f"{R[((s, 'clip_0'), (t, 'clip_0'))]:6d}" for t in TR) + f"   {R[((s, 'clip_0'), (s, 'clip_1'))]:6d}")
    print("control for the training roads:", {t: R[((t, 'clip_0'), (t, 'clip_1'))] for t in TR})
