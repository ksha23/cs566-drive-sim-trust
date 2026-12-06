import os, json, glob, datetime
import numpy as np
from splats.paralane import load_cameras, clip_dir
TR = ["scene_20", "scene_21", "scene_22", "scene_23", "scene_24"]; VA = ["scene_19"]; TE = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
P = {}
for s in TR + VA + TE:
    for c in ("clip_0", "clip_1", "clip_2"):
        _, ts, cam = load_cameras(clip_dir(s, c)); P.setdefault(s, {})[c] = (ts, cam[:, :3, 3])
    a = np.concatenate([P[s][c][1] for c in P[s]]); t0 = [datetime.datetime.utcfromtimestamp(int(P[s][c][0][0]) / 1e6) + datetime.timedelta(hours=8) for c in P[s]]
    L = np.linalg.norm(np.diff(P[s]["clip_0"][1], axis=0), axis=1).sum()
    print(f"{s:9s} {'train' if s in TR else 'val' if s in VA else 'TEST':5s} start {[t.strftime('%m-%d %H:%M') for t in t0]} center {a.mean(0).round(1)} extent {(a.max(0) - a.min(0)).round(0)} length {L:.0f} m")
print("\nclosest distance (m) between any camera positions, if all poses share one frame:")
for s in TE:
    b = np.concatenate([P[s][c][1] for c in P[s]]); r = []
    for q in TR + VA:
        a = np.concatenate([P[q][c][1] for c in P[q]]); d = np.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1)).min(); r.append(f"{q}:{d:.0f}")
    print(" ", s, " ".join(r))
d = clip_dir("scene_20", "clip_0"); print("\nfiles in a clip:", sorted(os.listdir(d))[:20]); up = os.path.dirname(d); print("scene folder:", up, sorted(os.listdir(up))[:12])
