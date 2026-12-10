"""Figures of the follow-up studies (project page Figures 4, 5, 7 and 8, and the talk), drawn from numbers.json, numbers_x.json and
numbers_y.json in this folder. Run: python results/followups/make_figures.py (needs matplotlib; writes the PNGs here)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); N = json.load(open(f"{HERE}/numbers.json")); K = N["published"]; M = N["means3m"]
BLUE, ORANGE, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#9aa1ab", "#1f2937", "#e4e6ea"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 16, "axes.edgecolor": GRAY, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
E1 = N.get("e1_full") or N["e1_subset"]
seed3 = lambda base, s: [M[base]["lane_f1"]] + [M[x]["lane_f1"] for x in s]
seed3s = lambda base, s: [M[base]["spurious"]] + [M[x]["spurious"] for x in s]


def base(w=9, h=5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_axisbelow(True); return fig, ax


def lane_bars(path):
    """Lane score one lane over: one horizontal bar per method; the trained fixers show the mean and range of three runs."""
    ours, ft = seed3("difix_reimpl_ref", ["reimpl_s1", "reimpl_s2"]), seed3("difix_ft", ["ft_s1", "ft_s2"])
    rows = [("No repair", [M["raw"]["lane_f1"]], GRAY), ("Difix", [M["difix"]["lane_f1"]], BLUE), ("Difix-ref", [M["difix_ref"]["lane_f1"]], BLUE),
            ("NVIDIA Fixer", [M["nv_fixer"]["lane_f1"]], BLUE), ("Harmonizer", [M["harmonizer"]["lane_f1"]], BLUE),
            ("Our Difix (3 runs)", ours, ORANGE), ("Difix fine-tuned (3 runs)", ft, ORANGE)]
    fig, ax = base(8.6, 5.6); y = list(range(len(rows)))[::-1]
    for yy, (n, v, c) in zip(y, rows):
        m = sum(v) / len(v); ax.barh(yy, m, color=c, height=0.62)
        if len(v) > 1: ax.plot([min(v), max(v)], [yy, yy], color=INK, lw=2.2); ax.plot([min(v), max(v)], [yy, yy], "|", color=INK, ms=11, mew=2)
        ax.text(m + (0.02 if len(v) == 1 else 0.03), yy, f"{m:.2f}", va="center", fontsize=15, fontweight="bold")
    ax.axvline(0.98, color=GRAY, ls="--", lw=1.5); ax.text(0.97, y[0] + 0.62, "recorded lane: 0.98", ha="right", fontsize=12, color="#5c6270")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 1.08); ax.set_ylim(-0.6, len(rows) - 0.1); ax.set_xlabel("Lane score, one lane over (1 = same lanes as the photo)"); ax.xaxis.grid(True, color=GRID); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def vehicle_bars(path):
    """Fake vehicles per picture, one lane over. Orange: the fixers that look at a reference photo."""
    ours, ft = seed3s("difix_reimpl_ref", ["reimpl_s1", "reimpl_s2"]), seed3s("difix_ft", ["ft_s1", "ft_s2"])
    rows = [("No repair", [M["raw"]["spurious"]], GRAY), ("Difix", [M["difix"]["spurious"]], BLUE), ("NVIDIA Fixer", [M["nv_fixer"]["spurious"]], BLUE), ("Harmonizer", [M["harmonizer"]["spurious"]], BLUE),
            ("Difix fine-tuned (3 runs)", ft, BLUE), ("Our Difix, sees a reference (3 runs)", ours, ORANGE), ("Difix-ref, sees a reference", [M["difix_ref"]["spurious"]], ORANGE)]
    fig, ax = base(8.6, 5.6); y = list(range(len(rows)))[::-1]
    for yy, (n, v, c) in zip(y, rows):
        m = sum(v) / len(v); ax.barh(yy, m, color=c, height=0.62)
        if len(v) > 1: ax.plot([min(v), max(v)], [yy, yy], color=INK, lw=2.2); ax.plot([min(v), max(v)], [yy, yy], "|", color=INK, ms=11, mew=2)
        ax.text(max(v) + 0.006, yy, f"{m:.2f}", va="center", fontsize=15, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 0.25); ax.set_xlabel("Fake vehicles per picture, one lane over"); ax.xaxis.grid(True, color=GRID); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def ref_test(path):
    """Reference-photo test: fake vehicles per picture under four references, for both fixers."""
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 5.2), dpi=200, sharey=True); labels = ["normal", "vehicles\nhidden", "random\npatches", "another\nroad"]
    for ax, (f, nm) in zip(axs, (("difix_ref", "Difix-ref"), ("difix_reimpl", "Our re-implementation"))):
        g = E1["fixers"][f]; cs = [c for c in "ABCD" if c in g["means"]]; v = [g["means"][c]["spurious"] for c in cs]
        ax.bar(range(len(v)), v, color=[ORANGE if c == "B" else BLUE for c in cs], width=0.62)
        for i, x in enumerate(v): ax.text(i, x + 0.004, f"{x:.2f}", ha="center", fontsize=16, fontweight="bold")
        ax.axhline(E1["raw_spurious"], color=GRAY, ls="--", lw=1.5)
        ax.set_xticks(range(len(v)), [labels["ABCD".index(c)] for c in cs]); ax.set_title(nm, fontsize=18, fontweight="bold")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_ylim(0, 0.27)
    from matplotlib.lines import Line2D
    axs[1].legend(handles=[Line2D([], [], color=GRAY, ls="--", lw=1.5)], labels=[f"no repair ({E1['raw_spurious']:.2f})"], frameon=False, loc="upper right", fontsize=13)
    axs[0].set_ylabel("Fake vehicles per picture"); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def disagree(path):
    """Spotting invented paint: AUROC on painted pixels, for each fixer, the other fixers' disagreement against FaithFusion's map."""
    R = {r["fixer"]: r for r in N["e2"] if r["pixels"] == "painted pixels"}; names = {"difix": "Difix", "difix_ref": "Difix-ref", "nv_fixer": "NVIDIA Fixer", "difix_ft": "Difix fine-tuned", "difix_reimpl_ref": "Our Difix"}
    fig, ax = base(9.2, 5.6); x = list(range(len(R)))
    for i, (k, nm) in enumerate(names.items()):
        r = R[k]; ax.bar(i - 0.2, r["auroc_disagree"], 0.36, color=ORANGE); ax.bar(i + 0.2, r["auroc_eig"], 0.36, color=BLUE)
        for dx, key in ((-0.2, "disagree"), (0.2, "eig")): ax.text(i + dx, r[f"auroc_{key}"] + 0.012, f"{r[f'auroc_{key}']:.2f}", ha="center", fontsize=14, fontweight="bold")
    ax.axhline(0.5, color=GRAY, ls="--", lw=1.5)
    ax.set_xticks(x, list(names.values())); ax.set_ylim(0.4, 0.9); ax.set_ylabel("How well it spots invented paint"); ax.yaxis.grid(True, color=GRID)
    from matplotlib.lines import Line2D
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE), Line2D([], [], color=GRAY, ls="--", lw=1.5)], labels=["Other fixers disagree", "FaithFusion's map", "guessing"], frameon=False, loc="upper left", ncol=3, fontsize=14)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


X = json.load(open(f"{HERE}/numbers_x.json")); G = X["groups"]["other"]["means"]; LIGHT_OR = "#f4b393"
DL = [("No repair", "raw", GRAY), ("Difix", "difix", BLUE), ("Difix-ref", "difix_ref", BLUE), ("NVIDIA Fixer", "nv_fixer", BLUE), ("Harmonizer", "harmonizer", BLUE)]


def downloaded(path):
    """Slide 4: the downloaded fixers on the five other-day roads: how close the picture looks, lane score, fake vehicles."""
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.3), dpi=200, sharey=True); y = list(range(len(DL)))[::-1]
    spec = [("lpips", "Difference from the photo\n(LPIPS, lower is better)", 0.55, "{:.2f}"), ("lane_f1", "Lane score\n(higher is better)", 1.0, "{:.2f}"), ("spurious", "Fake vehicles per picture\n(lower is better)", 0.25, "{:.2f}")]
    for ax, (k, ttl, xmax, fmt) in zip(axs, spec):
        for yy, (n, m, c) in zip(y, DL):
            v = G[m][k]; ax.barh(yy, v, color=c, height=0.62); ax.text(v + xmax * 0.015, yy, fmt.format(v), va="center", fontsize=14, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
        ax.axvline(G["raw"][k], color=GRAY, ls="--", lw=1.4)
        ax.set_xlim(0, xmax * 1.12); ax.set_title(ttl, fontsize=15, loc="left"); ax.xaxis.grid(True, color=GRID)
        for sd in ("top", "right"): ax.spines[sd].set_visible(False)
        ax.set_axisbelow(True); ax.tick_params(axis="x", labelsize=12)
    axs[0].set_yticks(y, [r[0] for r in DL]); fig.tight_layout(w_pad=2.5); fig.savefig(path); plt.close(fig)


NAMES = {"difix": "Difix", "difix_ref": "Difix-ref", "nv_fixer": "NVIDIA Fixer", "harmonizer": "Harmonizer"}
def lpips_vs(path):
    """Slide 7: across 13 versions of 9 fixers (five other-day roads), looking closer goes with better lanes, not with fewer fake vehicles.
    The LPIPS axis is flipped (closer to the right), so both correlations are given with the sign of that orientation."""
    T4 = X["x4"]["other"]; R = T4["table"]; F = X["x4"]["fixers"]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
    for ax, (k, ttl, lab) in zip(axs, (("lane_f1", f"Lane score: follows it (rank correlation {-T4['spearman_lpips_lane']:.2f})", "Lane score"), ("spurious", f"Fake vehicles: do not (rank correlation {-T4['spearman_lpips_spurious']:.2f})", "Fake vehicles per picture"))):
        for m in F:
            dl = m in NAMES; ax.scatter(R[m]["lpips"], R[m][k], s=110, color=BLUE if dl else ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
            if m in NAMES:
                off = {"harmonizer": (8, -16), "nv_fixer": (8, 6)} if k == "lane_f1" else {"harmonizer": (8, 4), "nv_fixer": (8, -16)}
                ax.annotate(NAMES[m], (R[m]["lpips"], R[m][k]), xytext=off.get(m, (8, 6)), textcoords="offset points", fontsize=13)
        ax.invert_xaxis(); ax.set_xlabel(r"Looks closer to the photo (LPIPS)  $\rightarrow$", fontsize=14); ax.set_ylabel(lab, fontsize=14); ax.set_title(ttl, fontsize=15, loc="left")
        ax.grid(True, color=GRID); ax.set_axisbelow(True)
        for sd in ("top", "right"): ax.spines[sd].set_visible(False)
    axs[1].set_ylim(0, 0.245)
    LAB = {"lane_f1": [("difix_ft", "fine-tuned Difix and\nour re-implementation", (-150, -8)), ("fixer_ft", "fine-tuned NVIDIA Fixer", (8, 6)), ("ours_hfgan_s0", "small U-Net", (8, -4))],
           "spurious": [("difix_ft", "fine-tuned Difix", (-62, -22)), ("reimpl_s1", "our re-implementation", (-60, 10)), ("fixer_ft", "fine-tuned\nNVIDIA Fixer", (-36, 10)), ("ours_hfgan_s0", "small U-Net", (-30, -22))]}
    for ax, k in zip(axs, ("lane_f1", "spurious")):   # name the orange dots (models we trained)
        for m, nm, off in LAB[k]:
            ax.annotate(nm, (R[m]["lpips"], R[m][k]), xytext=off, textcoords="offset points", fontsize=11.5, color="#9a3d0f")
    from matplotlib.lines import Line2D
    axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=10), Line2D([], [], marker="o", ls="", color=ORANGE, ms=10)], labels=["downloaded", "trained by us on Para-Lane"], frameon=False, loc="upper left", fontsize=13)
    fig.tight_layout(w_pad=3); fig.savefig(path); plt.close(fig)


def local_data(path):
    """Slide 8: lane score and fake vehicles against the number of training roads (five other-day roads); dashed: downloaded models."""
    runs = {1: ["x_r20", "x_r22", "x_r24"], 2: ["x_r20_21", "x_r23_24"], 3: ["x_r20_21_22", "x_r22_23_24"], 5: ["difix_ft", "ft_s1", "ft_s2"]}
    photos = {n: (sum(X["train"][a]["counts"]["cycle"] for a in r) / len(r) if n != 5 else 1830) for n, r in runs.items()}
    Yp = json.load(open(f"{HERE}/numbers_y.json"))["paralane"]["other"]["means"]; GG = {**G, **Yp}   # PLAN_3 C2: two more runs of each two-road subset
    runs[2] = runs[2] + [a + t for a in ("x_r20_21", "x_r23_24") for t in ("_s1", "_s2") if a + t in Yp]
    xs = {1: 0, 2: 1, 3: 2, 5: 3}; fig, axs = plt.subplots(1, 2, figsize=(8.6, 5.0), dpi=200)
    for ax, (k, lab, lo, hi) in zip(axs, (("lane_f1", "Lane score\n(higher is better)", 0.74, 0.92), ("spurious", "Fake vehicles per picture\n(lower is better)", 0.0, 0.185))):
        mu = []
        for n, r in runs.items():
            v = [GG[a][k] for a in r]; mu.append(sum(v) / len(v)); ax.scatter([xs[n]] * len(v), v, s=40, color=LIGHT_OR, zorder=3)
        ax.plot(list(xs.values()), mu, "-o", color=ORANGE, lw=2.2, ms=10, zorder=4)
        refs = [("nv_fixer", "--", "NVIDIA Fixer"), ("harmonizer", ":", "Harmonizer")] if k == "spurious" else [("nv_fixer", "--", "NVIDIA Fixer,\nHarmonizer")]
        for m, ls, nm in refs:
            ax.axhline(G[m][k], xmax=0.74, color=BLUE, ls=ls, lw=1.6); ax.text(3.3, G[m][k], nm, va="center", fontsize=11.5, color=BLUE)
        if k == "spurious": ax.axhline(G["raw"][k], xmax=0.74, color=GRAY, ls="--", lw=1.4); ax.text(3.3, G["raw"][k], "No repair", va="center", fontsize=11.5, color="#5c6270")
        ax.set_xticks(list(xs.values()), [f"{n}\n({photos[n]:,.0f})" if n == 5 else f"{n}\n(~{round(photos[n], -1):,.0f})" for n in runs], fontsize=12)
        ax.set_xlabel("Training roads (real photos)", fontsize=12.5)
        ax.set_xlim(-0.4, 4.65); ax.set_ylim(lo, hi); ax.set_title(lab, fontsize=13.5, loc="left"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis="y", labelsize=12)
        for sd in ("top", "right"): ax.spines[sd].set_visible(False)
    fig.tight_layout(w_pad=2.0); fig.savefig(path); plt.close(fig)


def elsewhere(path):
    """Slide 9: US city (EUVS) and India (MV2), held-out places: picture difference and fake vehicles. Light orange: models that saw no photos
    from this dataset; orange: models that saw photos from other places of the same city. Dots: single training runs of the local model."""
    Y = json.load(open(f"{HERE}/numbers_y.json"))["cities"]
    rows = [("No repair", ["raw"], GRAY), ("Difix", ["difix"], BLUE), ("Difix-ref", ["difix_ref"], BLUE), ("NVIDIA Fixer", ["nv_fixer"], BLUE), ("Harmonizer", ["harmonizer"], BLUE),
            ("Trained on Para-Lane", ["difix_ft"], LIGHT_OR), ("Trained on the other two", ["newcity"], LIGHT_OR), ("Trained on all three", ["mix"], ORANGE)]
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.1), dpi=200, sharey=True)
    for i, (ds, nm) in enumerate((("euvs", "US city"), ("mv2", "India"))):
        Mx = Y[ds]["means"]; loc = [m for m in ("ft_local", "ft_local_s1", "ft_local_s2") if m in Mx]
        rr = rows + [(f"Trained locally ({len(loc)} runs)" if len(loc) > 1 else "Trained locally", loc, ORANGE)]; y = list(range(len(rr)))[::-1]
        for j, (k, ttl, xmax) in enumerate((("lpips", "LPIPS (lower is better)", 0.65), ("spurious", "fake vehicles per picture", 0.36))):
            ax = axs[i, j]
            for yy, (n, ms, c) in zip(y, rr):
                v = [Mx[m][k] for m in ms]; mu = sum(v) / len(v); ax.barh(yy, mu, color=c, height=0.66)
                if len(v) > 1: ax.scatter(v, [yy] * len(v), s=14, color=INK, zorder=3)
                ax.text(max(v) + xmax * 0.02, yy, f"{mu:.2f}", va="center", fontsize=10.5, fontweight="bold" if c == ORANGE else "normal")
            ax.set_xlim(0, xmax * 1.13); ax.set_title(f"{nm}: {ttl}", fontsize=12.5, loc="left"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis="x", labelsize=10)
            for sd in ("top", "right"): ax.spines[sd].set_visible(False)
        axs[i, 0].set_yticks(y, [r[0] for r in rr], fontsize=10.5)
    fig.tight_layout(h_pad=1.6, w_pad=1.5, rect=(0, 0.04, 1, 1))
    fig.text(0.01, 0.012, "Light orange: trained without photos from this dataset. Orange: trained with photos from other streets of the same city." + (" Dots: single runs." if len(loc) > 1 else ""), fontsize=9.5, color="#5c6270")
    fig.savefig(path); plt.close(fig)


OUT = HERE
downloaded(f"{OUT}/downloaded.png"); lpips_vs(f"{OUT}/lpips_vs.png"); local_data(f"{OUT}/local_data.png"); elsewhere(f"{OUT}/elsewhere.png")
lane_bars(f"{OUT}/lane_bars.png"); vehicle_bars(f"{OUT}/vehicle_bars.png"); ref_test(f"{OUT}/ref_test.png"); disagree(f"{OUT}/disagree.png"); print("figures written; reference test from", E1["label"], "n =", E1["n_frames"])
