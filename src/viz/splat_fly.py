"""Short video that shows that the simulator is a 3D Gaussian splat: the bare points grow into colored blobs, the camera leaves the road, the recorded path
and the next lane are drawn, and the camera drops into the next lane, where the render breaks. Real splat, real camera poses; no image is generated.
Makes the video "The simulator is a 3D scene" on the project page.
usage (from the repository root): scripts/lib/py.sh src/viz/splat_fly.py <scene> <src_clip> <dst_clip> <out_prefix> <stills|video>
(stills: 10 key frames as JPEG)"""
import os, sys, subprocess
import numpy as np, torch, cv2
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp
from gsplat import rasterization
from splats.paralane import clip_dir, load_cameras
from splats.gs import load_splat
from common.config import DATA
SCENE, SRC, DST, OUT, MODE = sys.argv[1:6]
params, sky = load_splat(f"{DATA}/splats/{SCENE}/{SRC}/splat.pt"); N = params["means"].shape[0]
K, ts, c0 = load_cameras(clip_dir(SCENE, SRC)); _, _, c1 = load_cameras(clip_dir(SCENE, DST)); W, H = 1280, 720; K = K * (W / 960); K[2, 2] = 1; K = torch.tensor(K, device="cuda")
vv, uu = torch.meshgrid(torch.arange(H, device="cuda") + 0.5, torch.arange(W, device="cuda") + 0.5, indexing="ij"); dirs = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1); P0, P1 = c0[:, :3, 3], c1[:, :3, 3]
i0 = int(0.15 * len(c0)); fwd = c0[i0][:3, 2]; up = np.array([0, 0, 1.0]); right = np.cross(fwd, up); right /= np.linalg.norm(right); fwdh = np.cross(up, right); fwdh /= np.linalg.norm(fwdh)
j = int(np.argmin(np.linalg.norm(P1 - (P0[i0] + 3 * fwdh), axis=1)))                        # next-lane pose near the start view
font = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s)
S0 = torch.exp(params["scales"]); O0 = torch.sigmoid(params["opacities"]); col = torch.cat([params["sh0"], params["shN"]], 1); Q0 = F.normalize(params["quats"], dim=-1)
MEAN = S0.mean(-1, keepdim=True)


def draw(c2w, t):
    """t = 0: bare points on a dark background; t = 1: the finished splat with its sky."""
    s = torch.exp(torch.lerp(torch.log(torch.full_like(S0, 0.007)), torch.log(S0), t)) if t < 1 else S0
    o = torch.lerp(torch.full_like(O0, 0.9), O0, t) if t < 1 else O0
    with torch.no_grad():
        out, a, _ = rasterization(params["means"], Q0, s, o, col, torch.linalg.inv(c2w)[None], K[None], W, H, sh_degree=3, packed=False, render_mode="RGB"); out, a = out[0][..., :3], a[0, ..., 0]
        bg = sky(F.normalize(dirs @ c2w[:3, :3].T, dim=-1)); bg = torch.lerp(torch.full_like(bg, 0.07), bg, t); return (out + (1 - a[..., None]) * bg).clamp(0, 1).cpu().numpy()


def look(pos, target):
    f = target - pos; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r); d = np.cross(f, r); m = np.eye(4, dtype=np.float32); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, d, f, pos; return m
def mix(a, b, u):
    u = u * u * (3 - 2 * u); m = np.eye(4, dtype=np.float32); m[:3, 3] = (1 - u) * a[:3, 3] + u * b[:3, 3]; m[:3, :3] = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))(u).as_matrix(); return m
start, p = c0[i0], P0[i0]
tgt = lambda d: p + fwdh * d - up * 1.2
high = look(p - fwdh * 7 + up * 8 - right * 3, tgt(16)); side = look(p - fwdh * 3 + up * 9 + right * 14, tgt(14)); low = look(p - fwdh * 7 + up * 8 + right * 5, tgt(16)); end = c1[j]
# (seconds, start pose, end pose, t-start, t-end, caption)
SEG = [(1.0, start, start, 0.0, 0.0, f"The scene is {N / 1e6:.1f} million points in 3D"), (2.0, start, start, 0.0, 1.0, "Each point grows into a soft colored blob: a Gaussian splat"), (0.9, start, start, 1.0, 1.0, "All blobs together look like the recorded video"),
       (2.2, start, high, 1.0, 1.0, "But it is a 3D scene: the camera can go anywhere"), (2.0, high, side, 1.0, 1.0, "Blue: the path that was recorded.  Orange: the next lane"), (1.4, side, low, 1.0, 1.0, "Blue: the path that was recorded.  Orange: the next lane"),
       (1.9, low, end, 1.0, 1.0, "Now move the camera into the next lane"), (1.6, end, end, 1.0, 1.0, "One lane over it breaks: it was built only from the blue path")]
def line(im, c2w, pts, color):
    w2c = np.linalg.inv(c2w); q = (w2c[:3, :3] @ (pts - np.array([0, 0, 1.4])).T + w2c[:3, 3:4]).T; k = K.cpu().numpy()
    for a, b in zip(q[:-1], q[1:]):
        if a[2] > 0.6 and b[2] > 0.6:
            f = lambda v: (int(k[0, 0] * v[0] / v[2] + k[0, 2]), int(k[1, 1] * v[1] / v[2] + k[1, 2])); cv2.line(im, f(a), f(b), color, max(2, int(14 / max(a[2], 2))), cv2.LINE_AA)
def frame(c2w, t, cap, lines):
    im = (draw(torch.tensor(c2w, device="cuda"), t) * 255 + 0.5).astype(np.uint8).copy()
    if lines > 0:
        o = im.copy(); line(o, c2w, P0, (60, 130, 240)); line(o, c2w, P1, (240, 120, 40)); im = cv2.addWeighted(o, lines, im, 1 - lines, 0)
    p = Image.fromarray(im); d = ImageDraw.Draw(p, "RGBA"); w = d.textlength(cap, font=font(28)); d.rectangle((0, 660, 1280, 720), fill=(10, 16, 30, 190)); d.text(((1280 - w) / 2, 672), cap, fill="white", font=font(28)); return np.array(p)
FPS = 30; frames = []
for n, (sec, a, b, t0, t1, cap) in enumerate(SEG):
    k = max(2, int(sec * FPS))
    for i in range(k):
        u = i / (k - 1); ln = {3: max(0.0, 2 * u - 1), 4: 1.0, 5: 1.0, 6: max(0.0, 1 - 1.5 * u)}.get(n, 0.0); frames.append((mix(a, b, u), t0 + (t1 - t0) * u, cap, ln))
print("gaussians", N, "frames", len(frames), f"{len(frames) / FPS:.1f} s", "lane distance", round(float(np.linalg.norm((P1[j] - P0[int(np.argmin(np.linalg.norm(P0 - P1[j], axis=1)))]))), 2), flush=True)
if MODE == "stills":
    for n, i in enumerate(np.linspace(0, len(frames) - 1, 12).astype(int)): cv2.imwrite(f"{OUT}_{n:02d}.jpg", frame(*frames[i])[..., ::-1])
else:
    ff = subprocess.Popen([__import__("imageio_ffmpeg").get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", f"{OUT}.mp4"], stdin=subprocess.PIPE)
    for fr in frames: ff.stdin.write(frame(*fr).tobytes())
    ff.stdin.close(); ff.wait(); print("wrote", f"{OUT}.mp4")
