"""Collect every number used in the new deliverables into one file (run on sbel in the project env, CPU). usage: collect_numbers.py out.json"""
import glob, json, os, sys
import numpy as np
from eval.more_scenes_summary import load_rows
T = os.path.expanduser("~/cs566/scratch_reftest"); P = os.path.expanduser("~/cs566/proj/D/results"); ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
rng = np.random.default_rng(0); D = {}
def put(m, k, **v): D.setdefault(m, {}).setdefault(k, {}).update(v)
def paired(a, b, key):
    road = {}
    for k, va in D.get(a, {}).items():
        vb = D.get(b, {}).get(k)
        if vb is not None and va.get(key) is not None and vb.get(key) is not None and not (np.isnan(va[key]) or np.isnan(vb[key])): road.setdefault(k[0], {}).setdefault((k[1], k[2]), []).append(va[key] - vb[key])
    m = lambda q: np.mean(np.concatenate([np.array(v) for v in q])); bs = []
    for _ in range(2000):
        t = []
        for q in road.values():
            ks = list(q); t.append(m([q[ks[i]] for i in rng.integers(0, len(ks), len(ks))]))
        bs.append(np.mean(t))
    per = {s: float(m(list(q.values()))) for s, q in road.items()}
    return dict(diff=float(np.mean(list(per.values()))), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), per_road=per, n=sum(len(v) for q in road.values() for v in q.values()))
def mean(m, key):
    v = [x[key] for x in D.get(m, {}).values() if x.get(key) is not None and not np.isnan(x[key])]; return float(np.mean(v)) if v else None
out = dict(published=json.load(open(f"{P}/final/key_numbers.json")))
# experiment 1: subset (709 frames, pre-registered) and, when finished, all 2,825 frames
def e1(score, lanes, label):
    global D; D = {}
    for r in json.load(open(score)): put(r["method"], (r["scene"], r["src"], r["dst"], str(r["ts"])), spurious=r["spurious"], lpips=r["lpips"])
    for f in glob.glob(f"{lanes}/ntl_*.json"):
        for r in json.load(open(f)):
            k = (r["scene"], r["src"], r["dst"], str(r["ts"]))
            if k in D["raw"]: put(r["method"], k, lane_f1=r["lane_f1"])          # one-lane frames only (the stored arms also hold other offsets)
    if "full" in label or "all" in label:
        for f, pub in (("difix_ref", "difix_ref"), ("difix_reimpl", "difix_reimpl_ref")):
            for key, kk in (("spurious", "spurious_3m"), ("lane_f1", "lane_f1")):
                want = out["published"][kk][pub] if key == "spurious" else out["published"][kk][pub]["~3m"]
                got = mean(f"{f}_A", key); assert abs(got - want) < 0.002, (f, key, got, want)      # must reproduce the published values
    e = dict(label=label, n_frames=len(D["raw"]), raw_spurious=mean("raw", "spurious"), noref_spurious=mean("stored_difix", "spurious"), fixers={})
    for f in ("difix_ref", "difix_reimpl"):
        g = dict(means={c: {k: mean(f"{f}_{c}", k) for k in ("spurious", "lane_f1", "lpips")} for c in "A A2 B C D".split() if f"{f}_{c}" in D})
        for n, a, b, key in (("BA", "B", "A", "spurious"), ("CA", "C", "A", "spurious"), ("BC", "B", "C", "spurious"), ("BA_lane", "B", "A", "lane_f1"), ("BA_lpips", "B", "A", "lpips")):
            if f"{f}_{a}" in D and f"{f}_{b}" in D: g[n] = paired(f"{f}_{a}", f"{f}_{b}", key)
        e["fixers"][f] = g
    return e
out["e1_subset"] = e1(f"{T}/scores/e1.json", f"{T}/scores/lanes_e1", "every 4th frame, 8 roads")
if os.path.exists(f"{T}/scores/e1full.json") and "ALL DONE" in open(f"{T}/chainN.status").read(): out["e1_full"] = e1(f"{T}/scores/e1full.json", f"{T}/scores/lanes_e1full", "all one-lane frames, 8 roads")
# experiment 2
out["e2"] = json.load(open(f"{T}/e2.json")); out["e2b"] = json.load(open(f"{T}/e2b.json")); out["e2c"] = json.load(open(f"{T}/e2c.json"))
# experiments 3 to 6 (and the stored arms they are compared with)
D = {}
df = load_rows(); df = df[(~df.onpath.astype(bool)) & (df.offset_m.abs() > 1.0) & (df.offset_m.abs() <= 4.5)]
for r in df.itertuples(): put(r.method, (r.scene, r.src, r.dst, str(r.ts)), spurious=r.yolo_halluc_veh, lpips=r.lpips, lane_f1=r.lane_f1)
for sc, la in ((f"{T}/scores/e345.json", f"{T}/scores/lanes_e345"), (f"{T}/scores/e6.json", f"{T}/scores/lanes_e6")):
    for r in json.load(open(sc)):
        if r["method"] not in ("raw", "nv_fixer_stored", "difix_ref", "difix_reimpl_ref", "difix_ft"): put(r["method"], (r["scene"], r["src"], r["dst"], str(r["ts"])), spurious=r["spurious"], lpips=r["lpips"])
    for f in glob.glob(f"{la}/ntl_*.json"):
        for r in json.load(open(f)): put(r["method"], (r["scene"], r["src"], r["dst"], str(r["ts"])), lane_f1=r["lane_f1"])
arms = ["raw", "nv_fixer", "difix_ft", "difix_reimpl_ref", "reimpl_noref", "reimpl_s1", "reimpl_s2", "ft_s1", "ft_s2", "fixer_ft", "harmonizer", "difix", "difix_ref"]
out["means3m"] = {a: {k: mean(a, k) for k in ("lane_f1", "lpips", "spurious")} for a in arms if a in D}
out["pairs"] = {f"{a}__{b}": {k: paired(a, b, k) for k in ("lane_f1", "lpips", "spurious")} for a, b in (("reimpl_noref", "difix_reimpl_ref"), ("fixer_ft", "difix_ft"), ("fixer_ft", "nv_fixer"), ("harmonizer", "nv_fixer"), ("harmonizer", "difix_ft"), ("difix_ft", "difix_reimpl_ref"), ("ft_s1", "reimpl_s1"), ("ft_s2", "reimpl_s2")) if a in D and b in D}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float); print("written", list(out))
