"""Collect the numbers of PLAN_2 (X1-X4) and the filming-day groups for the deliverables (run on sbel, CPU, after analyze_x.py).
Same loaders, estimators and decision rules as analyze_x.py and x4.py; every bootstrap is reseeded per call so the file is reproducible.
usage: collect_x.py out.json"""
import json, os, re, sys
exec(open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split('print("sanity')[0])
from scipy.stats import spearmanr
T = os.path.expanduser("~/cs566/scratch_reftest")
load_new(f"{T}/scores/x12.json", f"{T}/scores/lanes_x12")
OTHER, SAME = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14"], ["scene_15", "scene_16", "scene_17"]
GROUPS = {"other": OTHER, "same": SAME, "all": ROADS}
KEYS = ("lane_f1", "lpips", "spurious")
full = {m: dict(v) for m, v in D.items()}
five = {}
for k in set(full["difix_ft"]) & set(full["ft_s1"]) & set(full["ft_s2"]):
    five[k] = {m: float(np.mean([full[s][k][m] for s in ("difix_ft", "ft_s1", "ft_s2")])) for m in KEYS if all(full[s][k].get(m) is not None for s in ("difix_ft", "ft_s1", "ft_s2"))}
full["five"] = five
def view(roads):
    D.clear(); D.update({m: {k: x for k, x in v.items() if k[0] in roads} for m, v in full.items()})
def P(a, b, key):
    global rng
    rng = np.random.default_rng(0); e, lo, hi, per, n = paired(a, b, key)
    better = sum((v > 0) if key == "lane_f1" else (v < 0) for v in per.values())
    return dict(diff=e, lo=lo, hi=hi, per_road=per, n=n, better_on=better, roads=len(per))
X1 = {1: ["x_r20", "x_r22", "x_r24"], 2: ["x_r20_21", "x_r23_24"], 3: ["x_r20_21_22", "x_r22_23_24"]}
X2 = ["x_nolane_s0", "x_nolane_s1", "x_lane_s0"]
ARMS = ["raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "ft_s1", "ft_s2", "five", "difix_reimpl_ref", "reimpl_s1", "reimpl_s2", "reimpl_noref", "fixer_ft", "ours_hfgan_s0"] + sum(X1.values(), []) + X2
out = {"groups": {}}
for g, roads in GROUPS.items():
    view(roads)
    o = dict(roads=roads, n_frames=mean("raw", "spurious")[1], means={a: {k: mean(a, k)[0] for k in KEYS} for a in ARMS if a in D}, pairs={})
    for a, b in [("five", x) for x in ("nv_fixer", "harmonizer", "difix", "raw", "difix_reimpl_ref")] + [(s, x) for s in ("difix_ft", "ft_s1", "ft_s2") for x in ("nv_fixer", "harmonizer")] \
            + [(a, "five") for a in sum(X1.values(), []) + X2] + [(a, x) for a in sum(X1.values(), []) + X2 for x in ("nv_fixer", "harmonizer")]:
        o["pairs"][f"{a}__{b}"] = {k: P(a, b, k) for k in KEYS}
    f5 = [o["means"]["five"][k] for k in ("lane_f1", "spurious")]; o["x1"] = {}
    for size, arms in X1.items():
        m = [float(np.mean([o["means"][a][k] for a in arms])) for k in ("lane_f1", "spurious")]
        o["x1"][size] = dict(arms=arms, lane_f1=m[0], spurious=m[1], enough=bool(abs(m[0] - f5[0]) <= 0.02 and abs(m[1] - f5[1]) <= 0.02))
    if g == "other": out["x2_rule_next_lane_photos_matter"] = [bool(o["pairs"][f"{a}__five"]["lane_f1"]["diff"] <= -0.03 and o["pairs"][f"{a}__five"]["lane_f1"]["hi"] < 0) for a in ("x_nolane_s0", "x_nolane_s1")]
    out["groups"][g] = o
# training-set sizes (X1, X2) from the training logs: 'full' = lane-change pairs; 'cycle' has one pair per real photo
out["train"] = {}
for a in sum(X1.values(), []) + X2:
    L = json.load(open(f"{T}/x12/{a[2:]}/ft_log.json")); out["train"][a] = dict(counts=L["counts"], pairs=sum(L["counts"].values()), best_step=L["best"]["step"], steps=L["args"]["total_steps"])
st = open(f"{T}/x.status").read().splitlines(); times = {}
prev = None
for line in st:
    mm = re.match(r"(\S+) exit (\d+) (\d+):(\d+)", line)
    if mm:
        t = int(mm.group(3)) * 60 + int(mm.group(4))
        if prev is not None: times[mm.group(1)] = (t - prev) % 1440
        prev = t
out["minutes"] = times
# X3 ----------------------------------------------------------------------------------------------------------
def x3(score, folds_dir, n_folds):
    R = {}
    for r in json.load(open(score)): R.setdefault((r["scene"], r["seq"], r["name"]), {})[r["method"]] = r
    ms = ["raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "difix_reimpl_ref", "ft_local"]
    o = dict(n_items=len(R), places=sorted({k[0] for k in R}), means={}, diffs={})
    o["items_per_place"] = {p: sum(k[0] == p for k in R) for p in o["places"]}
    for m in ms:
        v = [r[m] for r in R.values() if m in r]; o["means"][m] = dict(lpips=float(np.mean([x["lpips"] for x in v])), spurious=float(np.mean([x["spurious"] for x in v])), n=len(v))
    def d(a, b, key):
        rr = np.random.default_rng(1); pl = {}
        for k, r in R.items():
            if a in r and b in r: pl.setdefault(k[0], {}).setdefault(k[1], []).append(r[a][key] - r[b][key])
        m = lambda q: np.mean(np.concatenate([np.array(v) for v in q])); est = float(np.mean([m(list(q.values())) for q in pl.values()])); bs = []
        for _ in range(2000):
            t = []
            for q in pl.values():
                ks = list(q); t.append(m([q[ks[i]] for i in rr.integers(0, len(ks), len(ks))]))
            bs.append(np.mean(t))
        per = {s: float(m(list(q.values()))) for s, q in pl.items()}
        better = sum(v < 0 for v in per.values())
        return dict(diff=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), per_place=per, better_on=better, places=len(per))
    for b in ms[:-1]:
        o["diffs"][f"ft_local__{b}"] = {k: d("ft_local", b, k) for k in ("lpips", "spurious")}
    a, c, s = o["diffs"]["ft_local__difix"]["lpips"], o["diffs"]["ft_local__raw"]["lpips"], o["diffs"]["ft_local__difix"]["spurious"]
    o["rule_works_elsewhere"] = bool(a["hi"] < 0 and c["hi"] < 0 and not s["lo"] > 0)
    tr = []
    for k in range(n_folds):
        fd = f"{folds_dir}_f{k}"; trs = sorted(x for x in os.listdir(fd) if x.startswith("tr"))
        tr.append(sum(len(json.load(open(f"{fd}/{x}/meta.json"))) for x in trs))
    o["train_pairs_per_fold"] = tr
    return o
out["x3"] = {"euvs": x3(f"{T}/scores/x3_euvs.json", f"{T}/x3/euvs", 3), "mv2": x3(f"{T}/scores/x3_mv2.json", f"{T}/x3/mv2", 5)}
# X4 (descriptive) ------------------------------------------------------------------------------------------------
F = [m for m in ("difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "ft_s1", "ft_s2", "difix_reimpl_ref", "reimpl_s1", "reimpl_s2", "reimpl_noref", "fixer_ft", "ours_hfgan_s0") if m in full]
out["x4"] = {"fixers": F}
for g, roads in GROUPS.items():
    view(roads); R = {m: {k: mean(m, k)[0] for k in KEYS} for m in F}; L = [R[m]["lpips"] for m in F]
    out["x4"][g] = dict(table=R, spearman_lpips_lane=float(spearmanr([R[m]["lane_f1"] for m in F], L).correlation), spearman_lpips_spurious=float(spearmanr([R[m]["spurious"] for m in F], L).correlation))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
g = out["groups"]["other"]
print("written", sys.argv[1], "| frames other/same/all", [out["groups"][x]["n_frames"] for x in GROUPS], "| X1 enough (other):", {s: v["enough"] for s, v in g["x1"].items()},
      "| X2 rule:", out["x2_rule_next_lane_photos_matter"], "| X3 rule:", {k: v["rule_works_elsewhere"] for k, v in out["x3"].items()}, "| X4 other rho:", round(out["x4"]["other"]["spearman_lpips_lane"], 2), round(out["x4"]["other"]["spearman_lpips_spurious"], 2))
