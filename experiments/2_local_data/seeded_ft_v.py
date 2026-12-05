"""finetune.py with a seed and a chosen set of pair variants. usage: seeded_ft_v.py <seed> <variants|all> <finetune args...>"""
import os, random, runpy, sys
import numpy as np, torch
seed, var = int(sys.argv[1]), sys.argv[2]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
import fixers.unet.train as U
if var != "all": U.Pairs.__init__.__defaults__ = (U.Pairs.__init__.__defaults__[0], tuple(var.split(",")))
sys.argv = ["finetune.py"] + sys.argv[3:]
runpy.run_path(os.path.join(os.environ["REPO"], "src/fixers/difix_ft/finetune.py"), run_name="__main__")
