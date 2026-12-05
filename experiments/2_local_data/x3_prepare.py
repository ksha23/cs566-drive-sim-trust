"""Build leave-one-place-out training folders for X3 from the published evaluation items (renders with the real photo at the same pose, off the recorded path)."""
import json, os, sys
D = os.path.expanduser("~/cs566/data/D"); X = os.path.expanduser("~/cs566/scratch_reftest/x3")
def put(name, root, items_by_train, test_items, root_link):
    os.makedirs(f"{X}/{name}", exist_ok=True)
    for d in root_link:
        p = f"{X}/{name}/{d}"
        if not os.path.islink(p): os.symlink(f"{root}/{d}", p)
    for s, it in items_by_train.items():
        os.makedirs(f"{X}/{name}/{s}", exist_ok=True); json.dump([dict(path=m["path"], real=m["real"], fg=m["fg"], variant="full", onpath_test=False, scene=s) for m in it], open(f"{X}/{name}/{s}/meta.json", "w"))
    json.dump(test_items, open(f"{X}/{name}/test_meta.json", "w")); print(name, {s: len(i) for s, i in items_by_train.items()}, "test", len(test_items))
E = json.load(open(f"{D}/euvs/out/L3/meta_all.json")); locs = sorted({m["scene"] for m in E})
for k, loc in enumerate(locs):
    put(f"euvs_f{k}", f"{D}/euvs/out", {f"tr{j}": [m for m in E if m["scene"] == s] for j, s in enumerate(locs) if s != loc}, [m for m in E if m["scene"] == loc], ["L3"])
a = json.load(open(f"{D}/mv2/out/car2scooty/meta_all.json")) + json.load(open(f"{D}/mv2/out/scooty2car/meta_all.json")); seqs = sorted({m["scene"] for m in a})
for k, q in enumerate(seqs):
    put(f"mv2_f{k}", f"{D}/mv2/out", {f"tr{j}": [m for m in a if m["scene"] == s and m["kind"] == "cross"] for j, s in enumerate(seqs) if s != q}, [m for m in a if m["scene"] == q and m["kind"] == "cross"], ["car2scooty", "scooty2car"])
json.dump(dict(euvs=locs, mv2=seqs), open(f"{X}/folds.json", "w")); print("folds", locs, seqs)
