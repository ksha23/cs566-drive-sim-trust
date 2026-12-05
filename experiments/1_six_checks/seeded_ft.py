import os, random, runpy, sys
import numpy as np, torch
seed = int(sys.argv[1]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
sys.argv = ["finetune.py"] + sys.argv[2:]
runpy.run_path(os.path.join(os.environ["REPO"], "src/fixers/difix_ft/finetune.py"), run_name="__main__")
