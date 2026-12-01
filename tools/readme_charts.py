"""Draw the README charts into figures/.

Scores are copied from Kaggle's submission list (public/private, read after the competition closed)
and from the saved model summaries, so this script needs no data files.

Usage: python tools/readme_charts.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "figures")

# palette (validated: first three categorical slots pass all-pairs CVD checks on white)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f5f5f5"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 26,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.labelcolor": INK2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
})

# (date, file, cv or None, public, private, uses public members)
SUBS = [
    ("11-01", "lgbm_d3", 0.94763, 0.94814, 0.94462, False),
    ("11-01", "ens_hillclimb", 0.94777, 0.94817, 0.94473, False),
    ("11-01", "ens_hillclimb v2", 0.94780, 0.94813, 0.94466, False),
    ("11-01", "ens_lr_stack", 0.94768, 0.94811, 0.94470, False),
    ("11-01", "ens_hc_plus_stack", 0.94776, 0.94812, 0.94468, False),
    ("11-01", "xgb_d3", 0.94749, 0.94804, 0.94467, False),
    ("11-01", "cat_d4", 0.94677, 0.94731, 0.94412, False),
    ("11-01", "lgbm_raw_gpt2pca", 0.94682, 0.94699, 0.94331, False),
    ("11-01", "lr_spline", 0.94391, 0.94386, 0.94039, False),
    ("11-01", "realmlp_td", 0.94296, 0.94466, 0.93959, False),
    ("11-02", "1_ens_hc_plus_stack", 0.94786, 0.94823, 0.94501, False),
    ("11-02", "2_ens_lr_stack", 0.94784, 0.94825, 0.94514, False),
    ("11-02", "3_lgbm_d3_5seed", 0.94774, 0.94809, 0.94477, False),
    ("11-02", "lgbm_digits_h10", 0.95028, 0.95083, 0.94770, False),
    ("11-02", "ens_hc_plus_stack digits", 0.95036, 0.95091, 0.94775, False),
    ("11-02", "ens_hillclimb digits", 0.95050, 0.95112, 0.94806, False),
    ("11-02", "submission_hillclimb", None, 0.95086, 0.94797, False),
    ("11-04", "mega_all v1", 0.95199, 0.95194, 0.94925, True),
    ("11-04", "mega_all v2", 0.95204, 0.95200, 0.94930, True),
    ("11-04", "mega_public_ourhelpful", 0.95206, 0.95202, 0.94931, True),
    ("11-04", "mega_all v3", 0.95212, 0.95204, 0.94932, True),
    ("11-04", "public_only_stack_90", 0.95210, 0.95210, 0.94936, True),
    ("11-05", "k8_twostack_w05", 0.95204, 0.95223, 0.94922, True),
    ("11-05", "k8_fusion two+sov+p8", None, 0.95235, 0.94918, True),
    ("11-05", "k8_fusion sov+p8+stackB", None, 0.95236, 0.94909, True),
    ("11-05", "k8_fusion sov+p8+core2", None, 0.95233, 0.94916, True),
    ("11-05", "k8_target_degpt2", None, 0.95240, 0.94903, True),
    ("11-05", "k8_twostack_103", 0.95227, 0.95257, 0.94916, True),
    ("11-05", "K8 notebook", 0.95227, 0.95257, 0.94916, True),
    ("11-11", "own_stack_v1", 0.95139, 0.95172, 0.94902, False),
    ("11-11", "pooled_v1", 0.95256, 0.95291, 0.94837, True),
    ("11-24", "own_stack_v2", 0.95181, 0.95226, 0.94934, False),
    ("11-25", "own_stack_v3", 0.95196, 0.95250, 0.94950, False),
    ("11-28", "own_stack_v4", 0.95201, 0.95253, 0.94948, False),
    ("11-28", "pooled_v2_zones", 0.95261, 0.95294, 0.94835, True),
    ("11-29", "mega_v1_zones", 0.95272, 0.95312, 0.94947, True),
    ("11-29", "mega_cln_zones", 0.95267, 0.95305, 0.94945, True),
]


def subtitle(ax, text):
    ax.text(0, 1.035, text, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def progress():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = list(range(1, len(SUBS) + 1))
    phases = [(1, 13, "Baselines + ensembles"), (14, 17, "Digit\nfeatures"),
              (18, 29, "Stacks with public OOF banks"), (30, 37, "Own models + mega stack")]
    for i, (a, b, label) in enumerate(phases):
        if i % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=BAND, zorder=0, lw=0)
        ax.text((a + b) / 2, 0.95595, label, ha="center", va="top", color=INK2, fontsize=8.5)
    series = [("Public LB", 3, BLUE, "o"), ("Private LB (final)", 4, ORANGE, "s"), ("CV (nested 5-fold)", 2, AQUA, "^")]
    for label, col, color, marker in series:
        xs = [xi for xi, s in zip(x, SUBS) if s[col] is not None]
        ys = [s[col] for s in SUBS if s[col] is not None]
        ax.plot(xs, ys, color=color, lw=1.6, marker=marker, ms=6.5, mec="white", mew=1.2, label=label, zorder=3)
    # annotations
    ax.annotate("Best private 0.94950\nown_stack_v3 (own models only)", xy=(33, 0.94950), xytext=(29.0, 0.9462),
                color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("Best public 0.95312 (mega_v1_zones)\nprivate 0.94947 = final #171 / 3,769",
                xy=(36, 0.95312), xytext=(27.6, 0.95365), color=INK, fontsize=8.5, va="bottom",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("Digit keys + value TE:\n+0.0026 CV in one step", xy=(14, 0.95028), xytext=(7.3, 0.9512),
                color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ticks = [1, 11, 18, 23, 30, 33, 36]
    ax.set_xticks(ticks, ["Nov " + SUBS[t - 1][0][3:].lstrip("0") for t in ticks])
    ax.set_xlim(0.3, 37.7)
    ax.set_ylim(0.9390, 0.9562)
    ax.set_ylabel("ROC AUC")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncols=3, bbox_to_anchor=(1, 0.0), fontsize=9)
    ax.set_title("Score of every submission, in order")
    subtitle(ax, "37 Kaggle submissions, Nov 1–29 2026. Private is always ~0.003 below public.")
    save(fig, "progress.png")


def public_vs_private():
    rows = [s for s in SUBS[17:] if s[1] != "K8 notebook"]  # Nov 4 onward; K8 notebook == k8_twostack_103
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    groups = [("Own models only", False, BLUE, "o"), ("Stacks using public OOF files", True, ORANGE, "s")]
    for label, pub, color, marker in groups:
        r = [s for s in rows if s[5] == pub]
        ax.scatter([s[3] for s in r], [s[4] for s in r], s=70, color=color, marker=marker,
                   edgecolors="white", linewidths=1.5, label=label, zorder=3)
    notes = {
        "own_stack_v3": ("own_stack_v3\nbest private", (-62, 10)),
        "own_stack_v1": ("own_stack_v1", (8, -12)),
        "mega_v1_zones": ("mega_v1_zones\nbest public (final pick)", (-150, 12)),
        "pooled_v1": ("pooled_v1 (ticked pick)", (-140, -4)),
        "pooled_v2_zones": ("pooled_v2_zones", (8, -12)),
        "public_only_stack_90": ("public_only_90", (-82, 8)),
    }
    for s in rows:
        if s[1] in notes:
            text, off = notes[s[1]]
            ax.annotate(text, (s[3], s[4]), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=0, shrinkB=4))
    ax.set_xlabel("Public LB (20% of test)")
    ax.set_ylabel("Private LB (80% of test)")
    ax.set_xlim(0.9515, 0.9535)
    ax.set_ylim(0.9481, 0.9498)
    ax.ticklabel_format(useOffset=False)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("A higher public score did not mean a higher private score")
    subtitle(ax, "Submissions from Nov 4 on. The pooled stacks led on public and came last on private.")
    save(fig, "public_vs_private.png")


def single_models():
    # best single-model OOF AUC on the fixed 5 folds (one model, no stacking)
    models = [
        ("RealMLP, raw features", 0.94296, 0),
        ("Spline logistic regression", 0.94391, 0),
        ("CatBoost depth 4, raw", 0.94677, 0),
        ("XGBoost depth 3, raw", 0.94749, 0),
        ("LightGBM depth 3, raw", 0.94763, 0),
        ("GPT-Neo-125M target-first", 0.9478, 2),
        ("GPT-2 label-last (Detective)", 0.9487, 2),
        ("GPT-2 target-first", 0.9500, 2),
        ("TabICL cascade", 0.95026, 1),
        ("Digit keys + value TE, LightGBM", 0.95036, 1),
        ("GLM on target encodings", 0.95053, 1),
        ("TabM on target encodings", 0.95067, 1),
        ("GPT-2 label-anywhere, 20 epochs", 0.9510, 2),
        ("ResMLP on target encodings", 0.95112, 1),
        ("GLM-boost (LightGBM from GLM logit)", 0.95148, 1),
    ]
    fams = [("Raw-feature baselines", BLUE, "o"), ("Target-encoded feature models", ORANGE, "s"),
            ("Own language models (TPU)", AQUA, "D")]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    y = list(range(len(models)))
    for fi, (label, color, marker) in enumerate(fams):
        pts = [(m[1], i) for i, m in enumerate(models) if m[2] == fi]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=64, color=color, marker=marker,
                   edgecolors="white", linewidths=1.4, label=label, zorder=3)
    for i, (name, auc, _) in enumerate(models):
        ax.text(auc + 0.00012, i, f"{auc:.4f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [m[0] for m in models], color=INK)
    ax.set_xlim(0.9425, 0.9530)
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Out-of-fold ROC AUC (700k rows, same 5 folds)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Best single models")
    subtitle(ax, "GLM-boost was the strongest single model; the GPT-2 models were weaker alone but added the most to stacks.")
    save(fig, "single_models.png")


def family_value():
    # leave-one-family-out on the K11 zoo stack (29 members, nested CV 0.95186), from zoo_summary.json
    fam = [("Language model (own GPT-2)", 3.456), ("Trees boosted from the GLM", 1.683), ("GLM", 0.707),
           ("Foundation models (TabICL)", -0.035), ("Plain trees", -0.253), ("Neural nets", -0.315)]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = list(range(len(fam)))[::-1]
    ax.barh(y, [f[1] for f in fam], height=0.6, color=BLUE, zorder=3)
    for yi, (name, v) in zip(y, fam):
        ax.text(v + (0.06 if v >= 0 else -0.06), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1, zorder=2)
    ax.set_yticks(y, [f[0] for f in fam], color=INK)
    ax.set_xlim(-1.0, 4.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Stack CV AUC lost when the family is removed (× 10⁻⁴)")
    ax.set_title("What each model family added to the own-models stack")
    subtitle(ax, "Leave-one-family-out on the 29-member K11 zoo stack (nested CV 0.95186).")
    save(fig, "family_value.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    progress()
    public_vs_private()
    single_models()
    family_value()
