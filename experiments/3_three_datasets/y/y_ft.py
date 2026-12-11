"""finetune.py with a seed and the same total sampling weight for each dataset (PLAN_3 A/B).
Usage: y_ft.py <seed> <finetune args...>"""
import os, random, runpy, sys
from collections import Counter
import numpy as np, torch
seed = int(sys.argv[1]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
import fixers.unet.train as U
_orig = U.Pairs.__init__
def _init(self, *a, **k):
    _orig(self, *a, **k)
    city = lambda m: "pl" if m["scene"].startswith("scene_") else m["scene"][:2]
    cv = Counter((city(m), m["variant"]) for m in self.items)
    w = [U.VARIANT_WEIGHT[m["variant"]] / cv[(city(m), m["variant"])] for m in self.items]
    tot = Counter()
    for m, x in zip(self.items, w): tot[city(m)] += x
    self.weights = [x / tot[city(m)] for m, x in zip(self.items, w)]
    self.counts = {f"{c}:{v}": n for (c, v), n in sorted(cv.items())}
    share = Counter()
    for m, x in zip(self.items, self.weights): share[city(m)] += x
    print("items", self.counts, "sampling share", {c: round(s / sum(share.values()), 3) for c, s in share.items()}, flush=True)
U.Pairs.__init__ = _init
sys.argv = ["finetune.py"] + sys.argv[2:]
runpy.run_path(os.path.join(os.environ["REPO"], "src/fixers/difix_ft/finetune.py"), run_name="__main__")
