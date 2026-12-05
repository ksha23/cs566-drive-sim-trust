"""Analysis of X1-X3 (PLAN_2.txt), written before any of their results existed. Other-day roads are the primary group."""
import json, os, glob
src = open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split('print("sanity')[0]
exec(src)
T = os.path.expanduser("~/cs566/scratch_reftest")
load_new(f"{T}/scores/x12.json", f"{T}/scores/lanes_x12")
OTHER, SAME = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14"], ["scene_15", "scene_16", "scene_17"]
full = {m: dict(v) for m, v in D.items()}
def five():                                                        # frame-wise mean of the three five-road seeds
    out = {}
    for k in set(full["difix_ft"]) & set(full["ft_s1"]) & set(full["ft_s2"]):
        out[k] = {m: float(np.mean([full[s][k][m] for s in ("difix_ft", "ft_s1", "ft_s2")])) for m in ("lane_f1", "lpips", "spurious") if all(full[s][k].get(m) is not None for s in ("difix_ft", "ft_s1", "ft_s2"))}
    return out
full["five"] = five()
def view(roads):
    D.clear(); D.update({m: {k: x for k, x in v.items() if k[0] in roads} for m, v in full.items()})
def line(a, b, roads):
    r = {k: paired(a, b, k) for k in ("lane_f1", "lpips", "spurious")}
    return " | ".join(f"{k} {r[k][0]:+.3f} [{r[k][1]:+.3f},{r[k][2]:+.3f}] better on {sum((v > 0) if k == 'lane_f1' else (v < 0) for v in r[k][3].values())}/{len(roads)}" for k in r)
for name, roads in (("OTHER-DAY roads (primary)", OTHER), ("SAME-DAY roads", SAME), ("ALL 8 roads", ROADS)):
    view(roads); print(f"\n######## {name}")
    print("## X1 subsets: lane F1 / LPIPS / fake vehicles (means over frames)")
    for size, arms in ((1, ["x_r20", "x_r22", "x_r24"]), (2, ["x_r20_21", "x_r23_24"]), (3, ["x_r20_21_22", "x_r22_23_24"])):
        arms = [a for a in arms if a in full]; v = {a: [mean(a, k)[0] for k in ("lane_f1", "lpips", "spurious")] for a in arms}
        for a in arms: print(f"   {size} road(s) {a:16s} lane {v[a][0]:.3f} LPIPS {v[a][1]:.3f} fake {v[a][2]:.3f}")
        if arms:
            m = [np.mean([v[a][j] for a in arms]) for j in (0, 1, 2)]; f5 = [mean("five", k)[0] for k in ("lane_f1", "lpips", "spurious")]
            print(f"   size {size}: mean lane {m[0]:.3f} fake {m[2]:.3f} | five roads {f5[0]:.3f} / {f5[2]:.3f} | RULE 'enough' (within 0.02 lane and 0.02 fake): {abs(m[0] - f5[0]) <= 0.02 and abs(m[2] - f5[2]) <= 0.02}")
    print("## X2 pair types: minus the five-road mean of three seeds")
    for a in ("x_nolane_s0", "x_nolane_s1", "x_lane_s0"):
        if a in full: print(f"   {a:12s} lane {mean(a, 'lane_f1')[0]:.3f} LPIPS {mean(a, 'lpips')[0]:.3f} fake {mean(a, 'spurious')[0]:.3f} | minus five-road: {line(a, 'five', roads)}")
    print("   five-road seeds minus downloaded:", {b: line("five", b, roads) for b in ("nv_fixer", "harmonizer")})
view(OTHER)
def rule(a):
    e = paired(a, "five", "lane_f1"); return e[0] <= -0.03 and e[2] < 0
if "x_nolane_s0" in full: print("\nX2 RULE 'next-lane photos matter' (both seeds):", [rule(a) for a in ("x_nolane_s0", "x_nolane_s1") if a in full])
# X3 ----------------------------------------------------------------------------------------------------------------------------------------------------
rng2 = np.random.default_rng(1)
def x3(score, label):
    if not os.path.exists(score): print("missing", score); return
    R = {}
    for r in json.load(open(score)): R.setdefault((r["scene"], r["seq"], r["name"]), {})[r["method"]] = r
    places = sorted({k[0] for k in R}); print(f"\n######## {label}: {len(R)} test items, held-out places {places}")
    ms = ["raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "difix_reimpl_ref", "ft_local"]
    for m in ms:
        v = [r[m] for r in R.values() if m in r]
        if v: print(f"   {m:18s} LPIPS {np.mean([x['lpips'] for x in v]):.3f}  fake vehicles {np.mean([x['spurious'] for x in v]):.3f}  n {len(v)}")
    def d(a, b, key):
        pl = {}
        for k, r in R.items():
            if a in r and b in r: pl.setdefault(k[0], {}).setdefault(k[1], []).append(r[a][key] - r[b][key])
        m = lambda q: np.mean(np.concatenate([np.array(v) for v in q])); est = np.mean([m(list(q.values())) for q in pl.values()]); bs = []
        for _ in range(2000):
            t = []
            for q in pl.values():
                ks = list(q); t.append(m([q[ks[i]] for i in rng2.integers(0, len(ks), len(ks))]))
            bs.append(np.mean(t))
        return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), {s: round(float(m(list(q.values()))), 3) for s, q in pl.items()}
    ok = []
    for b in ("raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "difix_reimpl_ref"):
        for key in ("lpips", "spurious"):
            e = d("ft_local", b, key); print(f"   ft_local - {b:16s} {key:9s} {e[0]:+.3f} [{e[1]:+.3f},{e[2]:+.3f}] per place {e[3]}")
    a, c, s = d("ft_local", "difix", "lpips"), d("ft_local", "raw", "lpips"), d("ft_local", "difix", "spurious")
    print("   RULE 'works elsewhere':", bool(a[2] < 0 and c[2] < 0 and not s[1] > 0), "(LPIPS better than Difix and raw; fakes not clearly more than Difix)")
x3(f"{T}/scores/x3_euvs.json", "X3 EUVS L3 (US city), leave-one-location-out"); x3(f"{T}/scores/x3_mv2.json", "X3 MV2 (India), leave-one-sequence-out, cross-vehicle pairs")
