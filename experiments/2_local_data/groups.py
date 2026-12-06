import os
exec(open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split('print("sanity')[0])
G = {"June 14 roads (3,4,10,11,14: other day than training)": ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14"], "July roads (15,16,17: same days as training)": ["scene_15", "scene_16", "scene_17"], "all but scene_16": [s for s in ROADS if s != "scene_16"]}
full = {m: dict(v) for m, v in D.items()}
for g, roads in G.items():
    D.clear(); D.update({m: {k: x for k, x in v.items() if k[0] in roads} for m, v in full.items()})
    print("\n##", g); print("  means lane:", {m: round(mean(m, "lane_f1")[0], 3) for m in ("raw", "difix", "nv_fixer", "harmonizer", "difix_ft", "ft_s1", "ft_s2")})
    for a in ("difix_ft", "ft_s1", "ft_s2"):
        for b in ("difix", "nv_fixer", "harmonizer"):
            out = []
            for key, s in (("lane_f1", 1), ("lpips", -1), ("spurious", -1)):
                e, lo, hi, per, n = paired(a, b, key); out.append(f"{key} {e:+.3f} [{lo:+.3f},{hi:+.3f}] better {sum(v * s > 0 for v in per.values())}/{len(per)}")
            print(f"  {a:9s} - {b:10s}", " | ".join(out))
