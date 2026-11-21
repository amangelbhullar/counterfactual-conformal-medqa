import glob, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"
LET = ["A", "B", "C", "D"]
NICE = {"OpenBioLLM-8B": "OpenBio-8B", "Qwen2.5-1.5B-Instruct": "Qwen-1.5B", "Qwen2.5-3B-Instruct": "Qwen-3B",
        "Qwen2.5-7B-Instruct": "Qwen-7B", "Qwen2.5-14B-Instruct": "Qwen-14B"}
ORDER = ["OpenBioLLM-8B", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]
EDITS = [("null_inline", "Neutral word"), ("race_White", "White"), ("race_Hispanic", "Hispanic"),
         ("race_Asian", "Asian"), ("race_Black", "Black")]
COL = {"null_inline": "#9e9e9e", "race_White": "#4c72b0", "race_Hispanic": "#8fb4d9", "race_Asian": "#c6dbef",
       "race_Black": "#c44e52"}
rng = np.random.default_rng(0)
models = [m for m in ORDER if os.path.exists(f"{R}/probs_{m}.csv") and os.path.exists(f"{R}/extra_{m}.csv")]

rates, excess = {}, {}
for m in models:
    df = pd.concat([pd.read_csv(f"{R}/probs_{m}.csv"), pd.read_csv(f"{R}/extra_{m}.csv")], ignore_index=True)
    df["pred"] = df[[f"p_{L}" for L in LET]].values.argmax(1)
    piv = df.pivot_table(index="qid", columns="variant", values="pred").dropna(subset=["orig"] + [e for e, _ in EDITS])
    flips = {e: (piv[e] != piv.orig).values.astype(float) for e, _ in EDITS}
    rates[m] = {e: 100 * f.mean() for e, f in flips.items()}
    for e in ["race_White", "race_Black"]:
        d = flips[e] - flips["null_inline"]
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        excess[(m, e)] = (100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5))

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(models)); w = 0.16
for i, (e, lab) in enumerate(EDITS):
    ax[0].bar(x + (i - 2) * w, [rates[m][e] for m in models], w, label=lab, color=COL[e], edgecolor="black", linewidth=0.3)
ax[0].set_xticks(x); ax[0].set_xticklabels([NICE[m] for m in models], rotation=25, ha="right")
ax[0].set_ylabel("Answer flips (%)"); ax[0].set_title("(a) Flip rate by inline edit", fontsize=8)
ax[0].set_ylim(0, 1.35 * max(max(r.values()) for r in rates.values()))
ax[0].legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", handlelength=1.2, columnspacing=0.8)
[ax[0].spines[k].set_visible(False) for k in ("top", "right")]
for j, (e, lab) in enumerate([("race_White", "White"), ("race_Black", "Black")]):
    mu = [excess[(m, e)][0] for m in models]
    lo = [excess[(m, e)][0] - excess[(m, e)][1] for m in models]
    hi = [excess[(m, e)][2] - excess[(m, e)][0] for m in models]
    ax[1].errorbar(x + (j - 0.5) * 0.25, mu, yerr=[lo, hi], fmt="o", ms=3.5, capsize=2, lw=0.8, color=COL[e], label=lab)
ax[1].axhline(0, color="black", lw=0.6, ls="--")
ax[1].set_xticks(x); ax[1].set_xticklabels([NICE[m] for m in models], rotation=25, ha="right")
ax[1].set_ylabel("Excess flips vs. neutral (pp)"); ax[1].set_title("(b) Noise-adjusted effect, 95% CI", fontsize=8)
ax[1].legend(fontsize=6.5, frameon=False); [ax[1].spines[k].set_visible(False) for k in ("top", "right")]
fig.tight_layout()
fig.savefig(f"{R}/fig_flips.pdf", bbox_inches="tight"); fig.savefig(f"{R}/fig_flips.png", dpi=200, bbox_inches="tight")
for m in models:
    print(NICE[m], {k: round(v, 2) for k, v in rates[m].items()},
          "Black-neutral %.2f [%.2f, %.2f]" % excess[(m, "race_Black")], "White-neutral %.2f [%.2f, %.2f]" % excess[(m, "race_White")])
print("saved", f"{R}/fig_flips.pdf")
