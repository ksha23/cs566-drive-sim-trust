"""Harmonizer (non-temporal) on a list of 'src<TAB>dst' images (the same loading and preprocessing as e6_harm.py)."""
import os, sys
import numpy as np, torch
from PIL import Image
lib = torch.library.Library("tex_ts", "DEF"); lib.define("rmsnorm_fwd_inf_ts(Tensor input, Tensor weight, float eps, int a, bool b) -> Tensor")
def rms(x, w, eps, a, b): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
lib.impl("rmsnorm_fwd_inf_ts", rms, "CompositeExplicitAutograd")
m = torch.jit.load(os.path.expanduser("~/cs566/scratch_harmonizer/harmonizer_nontemporal.pt")).eval(); n = 0
with torch.no_grad():
    for l in open(sys.argv[1]):
        s, d = l.rstrip("\n").split("\t")
        if os.path.exists(d): continue
        im = Image.open(s).convert("RGB"); a = torch.from_numpy(np.array(im.resize((1024, 576), Image.BILINEAR))).permute(2, 0, 1).float() / 255 * 2 - 1
        o = m(a[None, :, None].to("cuda", torch.bfloat16)); o = (o.float()[0, :, 0] if o.dim() == 5 else o.float()[0]) * 0.5 + 0.5
        os.makedirs(os.path.dirname(d), exist_ok=True); Image.fromarray((o.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).resize(im.size, Image.BILINEAR).save(d); n += 1
print("done", n)
