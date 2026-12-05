"""PLAN_3 analysis (written 2026-12-02 before any PLAN_3 result existed). Same loaders and estimators as collect_x.py.
Para-Lane: paired per-road differences, 95% bootstrap over lane-pair sequences, other-day roads primary.
US/India: paired item differences, mean over places, 95% bootstrap over items within places.
usage: analyze_y.py out.json   (missing arms are reported as not finished)"""
import json, os, sys
exec(open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split("print(\"sanity")[0])
T = os.path.expanduser("~/cs566/scratch_reftest")
load_new(f"{T}/scores/x12.json", f"{T}/scores/lanes_x12"); load_new(f"{T}/scores/y12.json", f"{T}/scores/lanes_y12")
OTHER, SAME = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14"], ["scene_15", "scene_16", "scene_17"]
KEYS = ("lane_f1", "lpips", "spurious")
full = {m: dict(v) for m, v in D.items()}
def avg(arms, name):
    o = {}
    for k in set.intersection(*[set(full[a]) for a in arms]):
        o[k] = {m: float(np.mean([full[a][k][m] for a in arms])) for m in KEYS if all(full[a][k].get(m) is not None for a in arms)}
    full[name] = o
avg(["difix_ft", "ft_s1", "ft_s2"], "five")
for sub in ("r20_21", "r23_24"):
    if all(f"x_{sub}{s}" in full for s in ("", "_s1", "_s2")): avg([f"x_{sub}", f"x_{sub}_s1", f"x_{sub}_s2"], f"x_{sub}_3")
def view(roads):
    D.clear(); D.update({m: {k: x for k, x in v.items() if k[0] in roads} for m, v in full.items()})
def P(a, b, key):
    global rng
    rng = np.random.default_rng(0); e, lo, hi, per, n = paired(a, b, key)
    return dict(diff=e, lo=lo, hi=hi, per_road=per, n=n)
out = {"finished": {}, "paralane": {}}
PL_ARMS = ["raw", "difix", "difix_ft", "five", "y_mix", "y_newcity", "x_r20_21_3", "x_r23_24_3"] + [f"x_{s}{t}" for s in ("r20_21", "r23_24") for t in ("", "_s1", "_s2")]
for g, roads in (("other", OTHER), ("same", SAME)):
    view(roads); o = dict(means={a: {k: mean(a, k)[0] for k in KEYS} for a in PL_ARMS if a in D}, pairs={})
    for a, b in [("y_mix", "five"), ("y_newcity", "difix"), ("y_newcity", "raw"), ("y_newcity", "five"), ("y_mix", "difix")]:
        if a in D and b in D: o["pairs"][f"{a}__{b}"] = {k: P(a, b, k) for k in KEYS}
    out["paralane"][g] = o
pl = out["paralane"]["other"]["pairs"]
# US / India
def load3(files):
    R = {}
    for f in files:
        if not os.path.exists(f): print("missing", f); continue
        for r in json.load(open(f)):
            k = (r["scene"], r["seq"], r["name"])
            if r["method"] == "raw" and "raw" in R.get(k, {}): continue
            R.setdefault(k, {})[r["method"]] = r
    for r in R.values():
        if all(m in r for m in ("ft_local", "ft_local_s1", "ft_local_s2")):
            r["ft_local_3"] = {q: float(np.mean([r[m][q] for m in ("ft_local", "ft_local_s1", "ft_local_s2")])) for q in ("lpips", "spurious")}
    return R
def d(R, a, b, key):
    rr = np.random.default_rng(1); pl_ = {}
    for k, r in R.items():
        if a in r and b in r: pl_.setdefault(k[0], {}).setdefault(k[1], []).append(r[a][key] - r[b][key])
    if not pl_: return None
    m = lambda q: np.mean(np.concatenate([np.array(v) for v in q])); est = float(np.mean([m(list(q.values())) for q in pl_.values()])); bs = []
    for _ in range(2000):
        t = []
        for q in pl_.values():
            ks = list(q); t.append(m([q[ks[i]] for i in rr.integers(0, len(ks), len(ks))]))
        bs.append(np.mean(t))
    return dict(diff=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), per_place={s: float(m(list(q.values()))) for s, q in pl_.items()}, n=sum(len(v) for q in pl_.values() for v in q.values()))
out["cities"] = {}
for ds in ("euvs", "mv2"):
    R = load3([f"{T}/scores/x3_{ds}.json", f"{T}/scores/y_{ds}.json"])
    ms = ["raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "ft_local", "ft_local_s1", "ft_local_s2", "ft_local_3", "mix", "newcity"]
    o = dict(means={m: dict(lpips=float(np.mean([r[m]["lpips"] for r in R.values() if m in r])), spurious=float(np.mean([r[m]["spurious"] for r in R.values() if m in r])), n=sum(m in r for r in R.values())) for m in ms if any(m in r for r in R.values())}, diffs={})
    for a, b in [("mix", "ft_local"), ("newcity", "difix"), ("newcity", "raw"), ("newcity", "ft_local"), ("newcity", "difix_ft"), ("ft_local_3", "difix"), ("ft_local_3", "raw")]:
        if a in o["means"] and b in o["means"]: o["diffs"][f"{a}__{b}"] = {k: d(R, a, b, k) for k in ("lpips", "spurious")}
    out["cities"][ds] = o
C = out["cities"]; tol = 0.02
def have(*keys): return all(k is not None for k in keys)
# Rule A
ra = {}
for ds in ("euvs", "mv2"):
    x = C[ds]["diffs"].get("mix__ft_local"); full_n = C[ds]["means"].get("mix", {}).get("n", 0) == C[ds]["means"]["raw"]["n"]
    ra[ds] = None if not x or not full_n else bool(x["lpips"]["diff"] <= tol and x["spurious"]["diff"] <= tol)
x = pl.get("y_mix__five"); ra["paralane"] = None if not x else bool(x["lane_f1"]["diff"] >= -tol and x["spurious"]["diff"] <= tol)
out["rule_A_one_model_replaces"] = dict(per_dataset=ra, holds=None if None in ra.values() else all(ra.values()))
# Rule B
rb = {}
for ds in ("euvs", "mv2"):
    a, c = C[ds]["diffs"].get("newcity__difix"), C[ds]["diffs"].get("newcity__raw")
    rb[ds] = None if not (a and c) else bool(a["lpips"]["hi"] < 0 and c["lpips"]["hi"] < 0 and not a["spurious"]["lo"] > 0)
a, c = pl.get("y_newcity__difix"), pl.get("y_newcity__raw")
rb["paralane"] = None if not (a and c) else bool(a["lane_f1"]["lo"] > 0 and c["lane_f1"]["lo"] > 0 and not a["spurious"]["lo"] > 0)
out["rule_B_new_dataset"] = dict(per_dataset=rb, holds=None if None in rb.values() else all(rb.values()))
# C1: X3 rule on the 3-run mean; run spread
c1 = {}
for ds in ("euvs", "mv2"):
    a, c = C[ds]["diffs"].get("ft_local_3__difix"), C[ds]["diffs"].get("ft_local_3__raw")
    c1[ds] = dict(rule=None if not (a and c) else bool(a["lpips"]["hi"] < 0 and c["lpips"]["hi"] < 0 and not a["spurious"]["lo"] > 0),
                  runs={m: C[ds]["means"][m] for m in ("ft_local", "ft_local_s1", "ft_local_s2") if m in C[ds]["means"]})
out["C1_x3_three_runs"] = c1
# C2: X1 "enough" rule with 3-run means of the two two-road subsets (other-day roads)
mo = out["paralane"]["other"]["means"]
if "x_r20_21_3" in mo and "x_r23_24_3" in mo:
    m2 = {k: float(np.mean([mo[f"x_{s}_3"][k] for s in ("r20_21", "r23_24")])) for k in ("lane_f1", "spurious")}
    out["C2_two_roads_three_runs"] = dict(two_roads=m2, five=mo["five"], enough=bool(abs(m2["lane_f1"] - mo["five"]["lane_f1"]) <= tol and abs(m2["spurious"] - mo["five"]["spurious"]) <= tol),
                                          runs={f"{s}{t}": mo[f"x_{s}{t}"] for s in ("r20_21", "r23_24") for t in ("", "_s1", "_s2") if f"x_{s}{t}" in mo})
else: out["C2_two_roads_three_runs"] = None
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
print("Rule A (one model replaces the city-specific ones):", out["rule_A_one_model_replaces"])
print("Rule B (works on a dataset it has not seen):", out["rule_B_new_dataset"])
print("C1 (X3 rule, 3 runs):", {k: v["rule"] for k, v in c1.items()}, "| C2 (two roads enough, 3 runs):", None if not out["C2_two_roads_three_runs"] else out["C2_two_roads_three_runs"]["enough"])
for ds in ("euvs", "mv2"):
    print(ds, {m: (round(v["lpips"], 3), round(v["spurious"], 3), v["n"]) for m, v in C[ds]["means"].items()})
print("paralane other", {m: tuple(round(v[k], 3) for k in KEYS) for m, v in mo.items()})
