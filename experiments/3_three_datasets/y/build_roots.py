"""Training roots for PLAN_3 (A, B, C1). Items built exactly as x3_prepare.py (variant full, not on-path test).
Each root links the data folders it needs; meta dirs: scene_19..24 (Para-Lane), us_<place>, in_<place>, or tr<j> (C1)."""
import json, os
Y = os.path.expanduser(os.environ.get("YROOT", "~/cs566/D/y")); D = os.path.expanduser(os.environ.get("YDATA", f"{Y}/data"))
E = json.load(open(f"{D}/euvs/out/L3/meta_all.json"))
M = json.load(open(f"{D}/mv2/out/car2scooty/meta_all.json")) + json.load(open(f"{D}/mv2/out/scooty2car/meta_all.json"))
US = sorted({m["scene"] for m in E}); IN = sorted({m["scene"] for m in M})
assert US == ["MARS_location_24_scene_01", "MARS_location_41_scene_02", "MARS_location_43_scene_01"] and IN == ["seq1", "seq12", "seq13", "seq17", "seq21"], (US, IN)
us_items = lambda p: [m for m in E if m["scene"] == p]
in_items = lambda p: [m for m in M if m["scene"] == p and m["kind"] == "cross"]
PL = ["scene_19", "scene_20", "scene_21", "scene_22", "scene_23", "scene_24"]
LINKS = {**{s: f"{D}/pairs/{s}" for s in PL}, "L3": f"{D}/euvs/out/L3", "car2scooty": f"{D}/mv2/out/car2scooty", "scooty2car": f"{D}/mv2/out/scooty2car"}
def root(name, train, tests, val):
    r = f"{Y}/roots/{name}"; os.makedirs(r, exist_ok=True)
    for k, v in LINKS.items():
        if not os.path.islink(f"{r}/{k}"): os.symlink(v, f"{r}/{k}")
    for d, it in train.items():
        if it is None: continue  # Para-Lane road: its own meta.json through the link
        os.makedirs(f"{r}/{d}", exist_ok=True)
        json.dump([dict(path=m["path"], real=m["real"], fg=m["fg"], variant="full", onpath_test=False, scene=d) for m in it], open(f"{r}/{d}/meta.json", "w"))
    for t, it in tests.items(): json.dump(it, open(f"{r}/test_{t}.json", "w"))
    json.dump(dict(scenes=[d for d in train if d != "scene_19"], val=val), open(f"{r}/args.json", "w"))
    print(name, {d: (len(it) if it is not None else "pl") for d, it in train.items()}, {t: len(i) for t, i in tests.items()}, "val", val)
pl = {s: None for s in PL[1:]}
for k in range(5):
    us = {f"us_{p}": us_items(p) for j, p in enumerate(US) if j != k}; ind = {f"in_{p}": in_items(p) for j, p in enumerate(IN) if j != k}
    tests = {"in": in_items(IN[k])}
    if k < 3: tests["us"] = us_items(US[k])
    root(f"A_f{k}", {**pl, **us, **ind}, tests, ["scene_19", next(iter(us)), next(iter(ind))])
root("B_us", {**pl, **{f"in_{p}": in_items(p) for p in IN}}, {"us": E}, ["scene_19", "in_seq1"])
root("B_in", {**pl, **{f"us_{p}": us_items(p) for p in US}}, {"in": [m for m in M if m["kind"] == "cross"]}, ["scene_19", f"us_{US[0]}"])
root("B_pl", {**{f"us_{p}": us_items(p) for p in US}, **{f"in_{p}": in_items(p) for p in IN}}, {}, [f"us_{US[0]}", "in_seq1"])
for k in range(3):  # C1: X3 folds exactly as x3_prepare.py (tr<j> = place j)
    root(f"C1_euvs_f{k}", {f"tr{j}": us_items(p) for j, p in enumerate(US) if j != k}, {"us": us_items(US[k])}, [f"tr{[j for j in range(3) if j != k][0]}"])
for k in range(5):
    root(f"C1_mv2_f{k}", {f"tr{j}": in_items(p) for j, p in enumerate(IN) if j != k}, {"in": in_items(IN[k])}, [f"tr{[j for j in range(5) if j != k][0]}"])
