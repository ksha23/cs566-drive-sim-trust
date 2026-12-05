"""Reference-photo test: rerun a reference-conditioned fixer with altered references. See PLAN.txt. Resumable."""
import json, os, sys, time, random
import numpy as np, cv2, torch
from PIL import Image
from fixers.apply import eval_items, ref_path
from fixers.registry import load_fixer

ROADS = ["scene_3", "scene_4", "scene_10", "scene_11", "scene_14", "scene_15", "scene_16", "scene_17"]
PAIRS, OUT, FIXER, CKPT, STRIDE = sys.argv[1], sys.argv[2], sys.argv[3], (sys.argv[4] if sys.argv[4] != "-" else None), int(sys.argv[5])
CONDS = sys.argv[6].split(",") if len(sys.argv) > 6 else ["A", "A2", "B", "C", "D"]
LIMIT = int(sys.argv[7]) if len(sys.argv) > 7 else 0


def items(road):
    return [m for m in eval_items(PAIRS, road) if not m["onpath_test"] and 1.0 < abs(m["offset_m"]) <= 4.5][::STRIDE]


def paint(img, mask):
    return cv2.inpaint(img, cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)), 6, cv2.INPAINT_TELEA)


def shifted(mask, seed):
    """Same shape, moved sideways (wrapping) to the least overlap with the original mask."""
    W = mask.shape[1]; rng = random.Random(seed); best = None
    for f in rng.sample(range(15, 86), 24):
        c = np.roll(mask, int(f / 100 * W), axis=1); o = (c & mask).sum()
        if best is None or o < best[0]: best = (o, c)
    return best[1]


def main():
    fix = load_fixer(FIXER, CKPT); times = []; log = []
    for ri, road in enumerate(ROADS):
        for k, m in enumerate(items(road)):
            if LIMIT and k >= LIMIT: break
            rp, _ = ref_path(PAIRS, m); fgp = rp.replace("/real/", "/fg/")
            ref = np.array(Image.open(rp).convert("RGB")); fg = np.array(Image.open(fgp).convert("L"))
            if fg.shape != ref.shape[:2]: fg = cv2.resize(fg, ref.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            fg = fg > 127; sh = shifted(fg, m["ts"])
            other = ROADS[(ri + 1) % len(ROADS)]; pool = sorted(os.listdir(f"{PAIRS}/{other}/real/{m['src']}"))
            op = f"{PAIRS}/{other}/real/{m['src']}/{pool[(k * 37) % len(pool)]}"
            img = torch.from_numpy(np.array(Image.open(f"{PAIRS}/{m['path']}").convert("RGB"))).float().cuda() / 255
            for c in CONDS:
                p = f"{OUT}/{FIXER}/{c}/{m['path']}"
                if os.path.exists(p): continue
                if c in ("A", "A2"): r = Image.fromarray(ref)
                elif c == "B": r = Image.fromarray(paint(ref, fg)) if fg.any() else Image.fromarray(ref)
                elif c == "C": r = Image.fromarray(paint(ref, sh)) if sh.any() else Image.fromarray(ref)
                else: r = Image.open(op).convert("RGB")
                t = time.time(); o = fix(img, r); times.append(time.time() - t)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                Image.fromarray((o.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(p + ".tmp.png"); os.rename(p + ".tmp.png", p)
                if c in ("B", "C") and k < 2:
                    q = f"{OUT}/refs/{road}_{k}_{c}.jpg"; os.makedirs(os.path.dirname(q), exist_ok=True); r.save(q)
            log.append(dict(path=m["path"], scene=road, src=m["src"], dst=m["dst"], ts=m["ts"], real=m["real"], fg=m["fg"], ref=rp,
                            ref_fg=float(fg.mean()), ctrl_overlap=float((sh & fg).sum() / max(fg.sum(), 1)), offset=m["offset_m"]))
        print(road, len(log), f"{np.median(times[3:] or [0]):.2f} s/img", flush=True)
    json.dump(log, open(f"{OUT}/items_{FIXER}{'_smoke' if LIMIT else ''}.json", "w"))
    print("done", FIXER, len(log), flush=True)


main()
