import os
src = open(os.path.expanduser("~/cs566/scratch_reftest/analyze_rest.py")).read().split('print("sanity')[0]
exec(src)
print("means (lane, lpips, fake vehicles):")
for m in ("raw", "difix", "difix_ref", "nv_fixer", "harmonizer", "difix_ft", "ft_s1", "ft_s2", "difix_reimpl_ref", "reimpl_s1", "reimpl_s2", "reimpl_noref"):
    print(f"  {m:18s}", [round(mean(m, k)[0], 3) for k in ("lane_f1", "lpips", "spurious")])
print("\ntrained on our lane pairs MINUS downloaded model; roads better counts the better direction")
for a in ("difix_ft", "ft_s1", "ft_s2", "reimpl_noref", "difix_reimpl_ref", "reimpl_s1", "reimpl_s2"):
    for b in ("difix", "nv_fixer", "harmonizer"):
        out = []
        for key, good in (("lane_f1", 1), ("lpips", -1), ("spurious", -1)):
            e, lo, hi, per, n = paired(a, b, key); out.append(f"{key} {e:+.3f} [{lo:+.3f},{hi:+.3f}] better on {sum(v * good > 0 for v in per.values())}/8")
        print(f"  {a:17s} - {b:10s}", " | ".join(out))
