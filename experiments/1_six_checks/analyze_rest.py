"""Analysis of experiments 3-6 (written before their results were read). Frames: one lane over (2,825). Paired differences are
means over roads of per-road means with 95% bootstrap over lane-pair sequences within roads; per-road values are printed."""
import json, os, glob
import numpy as np
from eval.more_scenes_summary import load_rows
T = os.path.expanduser("~/cs566/scratch_reftest"); ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
D = {}                                                                # method -> key -> dict(spurious, lpips, lane_f1)
def put(m, k, **v): D.setdefault(m, {}).setdefault(k, {}).update(v)
df = load_rows(); df = df[(~df.onpath.astype(bool)) & (df.offset_m.abs() > 1.0) & (df.offset_m.abs() <= 4.5)]
for r in df.itertuples(): put(r.method, (r.scene, r.src, r.dst, str(r.ts)), spurious=r.yolo_halluc_veh, lpips=r.lpips, lane_f1=r.lane_f1)
def load_new(sc, lanes):
    if not os.path.exists(sc): print("missing", sc); return
    for r in json.load(open(sc)):
        if r["method"] in ("raw", "nv_fixer_stored", "difix_ref", "difix_reimpl_ref", "difix_ft"): continue
        put(r["method"], (r["scene"], r["src"], r["dst"], str(r["ts"])), spurious=r["spurious"], lpips=r["lpips"])
    for f in glob.glob(f"{lanes}/ntl_*.json"):
        for r in json.load(open(f)): put(r["method"], (r["scene"], r["src"], r["dst"], str(r["ts"])), lane_f1=r["lane_f1"])
load_new(f"{T}/scores/e345.json", f"{T}/scores/lanes_e345"); load_new(f"{T}/scores/e6.json", f"{T}/scores/lanes_e6")
rng = np.random.default_rng(0)
def paired(a, b, key):
    road = {}
    for k, va in D.get(a, {}).items():
        vb = D.get(b, {}).get(k)
        if vb and va.get(key) is not None and vb.get(key) is not None and not (np.isnan(va[key]) or np.isnan(vb[key])): road.setdefault(k[0], {}).setdefault((k[1], k[2]), []).append(va[key] - vb[key])
    m = lambda q: np.mean(np.concatenate([np.array(v) for v in q])); bs = []
    for _ in range(2000):
        t = []
        for q in road.values():
            ks = list(q); t.append(m([q[ks[i]] for i in rng.integers(0, len(ks), len(ks))]))
        bs.append(np.mean(t))
    per = {s: float(m(list(q.values()))) for s, q in road.items()}
    return float(np.mean(list(per.values()))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), per, sum(len(v) for q in road.values() for v in q.values())
def mean(a, key): 
    v = [x[key] for x in D.get(a, {}).values() if x.get(key) is not None and not np.isnan(x[key])]; return float(np.mean(v)), len(v)
def show(title, a, b):
    print(f"\n{title}: {a} minus {b}")
    for key in ("lane_f1", "lpips", "spurious"):
        e, lo, hi, per, n = paired(a, b, key); print(f"   {key:9s} {mean(a, key)[0]:.3f} vs {mean(b, key)[0]:.3f} | diff {e:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={n}  per road " + " ".join(f"{per[s]:+.2f}" for s in ROADS if s in per))
print("sanity, stored arms (mean over frames, so equal to the published pooled values):")
for m in ("raw", "nv_fixer", "difix_ft", "difix_reimpl_ref"): print("  ", m, [round(mean(m, k)[0], 3) for k in ("lane_f1", "lpips", "spurious")], mean(m, "spurious")[1])
show("E3 training without a reference photo", "reimpl_noref", "difix_reimpl_ref")
show("E4 Fixer fine-tuned vs Difix-FT", "fixer_ft", "difix_ft"); show("E4 Fixer fine-tuned vs released Fixer", "fixer_ft", "nv_fixer")
show("E6 Harmonizer vs released Fixer", "harmonizer", "nv_fixer"); show("E6 Harmonizer vs Difix-FT", "harmonizer", "difix_ft")
print("\nE5 seeds (lane F1 | LPIPS | spurious, means over frames)")
for m, seeds in (("our re-implementation", ["difix_reimpl_ref", "reimpl_s1", "reimpl_s2"]), ("Difix-FT", ["difix_ft", "ft_s1", "ft_s2"])):
    v = [[mean(s, k)[0] for k in ("lane_f1", "lpips", "spurious")] for s in seeds if s in D]; print("  ", m, [[round(x, 3) for x in r] for r in v], "| lane F1 spread", round(max(r[0] for r in v) - min(r[0] for r in v), 3))
for sa, sb in (("difix_ft", "difix_reimpl_ref"), ("ft_s1", "reimpl_s1"), ("ft_s2", "reimpl_s2")):
    if sa in D and sb in D: e, lo, hi, per, n = paired(sa, sb, "lane_f1"); print(f"   Difix-FT - re-impl ({sa} / {sb}): {e:+.3f} [{lo:+.3f}, {hi:+.3f}] roads ahead {sum(v > 0 for v in per.values())}/8")
