"""X4 (descriptive, results seen before the plan): does LPIPS pick the model that is right? Existing results, one lane over."""
import os
exec(open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split('print("sanity')[0])
from scipy.stats import spearmanr
F = [m for m in ("difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "ft_s1", "ft_s2", "difix_reimpl_ref", "reimpl_s1", "reimpl_s2", "reimpl_noref", "fixer_ft", "ours_hfgan_s0") if m in D]
print("fixers", len(F), F)
def table(roads):
    R = {}
    for m in F:
        x = {k: [v[k] for kk, v in D[m].items() if kk[0] in roads and v.get(k) is not None and not np.isnan(v[k])] for k in ("lane_f1", "lpips", "spurious")}; R[m] = {k: float(np.mean(a)) for k, a in x.items()}
    return R
def rep(name, roads):
    R = table(roads); L = [R[m]["lpips"] for m in F]; print(f"\n## {name}")
    for k in ("lane_f1", "spurious"): s = spearmanr([R[m][k] for m in F], L); print(f"  Spearman rank correlation of LPIPS with {k}: {s.correlation:+.2f} (n={len(F)} fixers; + means better LPIPS goes with " + ("more" if k == "spurious" else "lower") + f" {k})")
    best = min(F, key=lambda m: R[m]["lpips"]); mx = max(R[m]["lane_f1"] for m in F); C = [m for m in F if R[m]["lane_f1"] >= mx - 0.03]; alt = min(C, key=lambda m: R[m]["spurious"])
    print(f"  best by LPIPS: {best} (LPIPS {R[best]['lpips']:.3f}, lane {R[best]['lane_f1']:.3f}, fake vehicles {R[best]['spurious']:.3f}); fewest fake vehicles among models within 0.03 of the best lane score: {alt} (lane {R[alt]['lane_f1']:.3f}, fake vehicles {R[alt]['spurious']:.3f})")
rep("all 8 roads", ROADS); rep("other-day roads (3,4,10,11,14)", ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14"]); rep("same-day roads (15,16,17)", ["scene_15", "scene_16", "scene_17"])
print("\n## per road: does the LPIPS-best model have more fake vehicles than the best alternative with a lane score within 0.03 of that road's best?"); bad = 0
for s in ROADS:
    R = table([s]); best = min(F, key=lambda m: R[m]["lpips"]); mx = max(R[m]["lane_f1"] for m in F); C = [m for m in F if R[m]["lane_f1"] >= mx - 0.03]; a = min(C, key=lambda m: R[m]["spurious"]); d = R[best]["spurious"] - R[a]["spurious"]; bad += d > 0.005; print(f"  {s:9s} LPIPS-best {best:17s} fake {R[best]['spurious']:.2f} | alternative {a:17s} fake {R[a]['spurious']:.2f} lane {R[a]['lane_f1']:.2f} vs {R[best]['lane_f1']:.2f}  {'more fakes' if d > 0.005 else 'same'}")
print(f"  LPIPS-best has more fake vehicles on {bad} of {len(ROADS)} roads")
