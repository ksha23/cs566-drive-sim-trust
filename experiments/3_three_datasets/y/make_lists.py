"""File lists for copying PLAN_3 inputs to Euler (relative to ~/cs566/data/D)."""
import json, os
from fixers.apply import eval_items
D = os.path.expanduser("~/cs566/data/D"); out = os.path.expanduser("~/cs566/scratch_reftest/y")
tr = set()
for s in ["scene_19", "scene_20", "scene_21", "scene_22", "scene_23", "scene_24"]:
    tr.add(f"pairs/{s}/meta.json")
    for m in json.load(open(f"{D}/pairs/{s}/meta.json")):
        for k in ("path", "real", "fg"): tr.add(f"pairs/{m[k]}")
ev = set()
for r in ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]:
    ev.add(f"pairs/{r}/meta.json")
    for m in [m for m in eval_items(f"{D}/pairs", r) if not m["onpath_test"] and 1.0 < abs(m["offset_m"]) <= 4.5]: ev.add("pairs/" + m["path"])
xc = set(["euvs/out/L3/meta_all.json", "mv2/out/car2scooty/meta_all.json", "mv2/out/scooty2car/meta_all.json"])
for m in json.load(open(f"{D}/euvs/out/L3/meta_all.json")):
    for k in ("path", "real", "fg"): xc.add(f"euvs/out/{m[k]}")
for d in ("car2scooty", "scooty2car"):
    for m in json.load(open(f"{D}/mv2/out/{d}/meta_all.json")):
        if m["kind"] == "cross":
            for k in ("path", "real", "fg"): xc.add(f"mv2/out/{m[k]}")
for n, S in (("train", tr), ("eval", ev), ("xcity", xc)):
    S = sorted(S); open(f"{out}/list_{n}.txt", "w").write("\n".join(S) + "\n")
    print(n, len(S), "files", round(sum(os.path.getsize(f"{D}/{p}") for p in S) / 1e9, 2), "GB")
