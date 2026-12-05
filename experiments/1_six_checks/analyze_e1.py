"""Experiment 1 analysis (written before the results were read; decision rule in PLAN.txt / PLAN_ADDENDUM.txt)."""
import json, os, sys
import numpy as np
T = os.path.expanduser("~/cs566/scratch_reftest"); ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
R = json.load(open(f"{T}/scores/e1.json")); S, L, P = {}, {}, {}
for r in R:
    k = (r["scene"], r["src"], r["dst"], str(r["ts"])); S.setdefault(k, {})[r["method"]] = r["spurious"]; P.setdefault(k, {})[r["method"]] = r["lpips"]
import glob
for f in glob.glob(f"{T}/scores/lanes_e1/ntl_*.json"):
    for r in json.load(open(f)): L.setdefault((r["scene"], r["src"], r["dst"], str(r["ts"])), {})[r["method"]] = r["lane_f1"]
it = {}
for f in ("difix_ref", "difix_reimpl"):
    p = f"{T}/out/items_{f}.json"
    if os.path.exists(p):
        for m in json.load(open(p)): it[(m["scene"], m["src"], m["dst"], str(m["ts"]))] = m
rng = np.random.default_rng(0)
def paired(D, a, b, keep=None):
    """mean over roads of per-road mean (a - b); 95% bootstrap over lane-pair sequences within roads"""
    road = {}
    for k, v in D.items():
        if a in v and b in v and v[a] is not None and v[b] is not None and (keep is None or keep(k)):
            x = v[a] - v[b]
            if not np.isnan(x): road.setdefault(k[0], {}).setdefault((k[1], k[2]), []).append(x)
    road = {s: q for s, q in road.items() if q}
    m = lambda q: np.mean(np.concatenate([np.array(v) for v in q]))
    est = np.mean([m(list(q.values())) for q in road.values()]); bs = []
    for _ in range(2000):
        t = []
        for q in road.values():
            ks = list(q); pick = [ks[i] for i in rng.integers(0, len(ks), len(ks))]; t.append(m([q[p] for p in pick]))
        bs.append(np.mean(t))
    per = {s: round(float(m(list(q.values()))), 3) for s, q in road.items()}
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(road), per
def avg(D, a, keep=None):
    v = [x[a] for k, x in D.items() if a in x and (keep is None or keep(k)) and x[a] is not None and not np.isnan(x[a])]
    return np.mean(v) if v else np.nan, len(v)
has = lambda k: it.get(k, {}).get("ref_fg", 0) >= 0.002
print("frames with reference movable objects >= 0.2%:", sum(has(k) for k in S), "of", len(S), "| frames", len(S), "| control overlap median", np.median([m["ctrl_overlap"] for m in it.values()]).round(3))
for f in ("difix_ref", "difix_reimpl"):
    name = {"difix_ref": "released Difix-ref", "difix_reimpl": "our re-implementation"}[f]; A = f"{f}_A"
    print(f"\n##### {name}   raw {avg(S,'raw')[0]:.3f}  no-reference Difix {avg(S,'stored_difix')[0]:.3f}")
    for c in ("A", "A2", "B", "C", "D"):
        print(f"  {c:3s} spurious/img all {avg(S,f'{f}_{c}')[0]:.3f} | with ref objects {avg(S,f'{f}_{c}',has)[0]:.3f} | lane F1 {avg(L,f'{f}_{c}')[0]:.3f} | LPIPS {avg(P,f'{f}_{c}')[0]:.3f}")
    for lab, a, b in [("B-A vehicles painted over", "B", "A"), ("C-A control patches", "C", "A"), ("B-C", "B", "C"), ("D-A other road's photo", "D", "A"), ("A2-A noise", "A2", "A")]:
        for strat, kp in (("all", None), ("ref has objects", has)):
            e, lo, hi, n, per = paired(S, f"{f}_{a}", f"{f}_{b}", kp)
            print(f"  {lab:28s} {strat:16s} {e:+.3f} [{lo:+.3f}, {hi:+.3f}] roads {n} per road {list(per.values())}")
    for lab, D in (("lane F1", L), ("LPIPS", P)):
        e, lo, hi, n, _ = paired(D, f"{f}_B", A); print(f"  B-A {lab}: {e:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    e1 = paired(S, f"{f}_B", A)[:3]; e2 = paired(S, f"{f}_B", f"{f}_C")[:3]
    print("  RULE (copying supported):", bool(e1[2] < 0 and e2[2] < 0), "| B-A", [round(x, 3) for x in e1], "B-C", [round(x, 3) for x in e2])
