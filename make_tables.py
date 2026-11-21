import glob, os, sys, re
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
LET = ["A", "B", "C", "D"]
NICE = {"OpenBioLLM-8B": "OpenBioLLM-8B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Qwen2.5-14B-Instruct": "Qwen2.5-14B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B", "Llama-3-8B-Instruct": "Llama-3-8B"}
METH = [("standard", "Standard"), ("mondrian", "Mondrian"), ("pooled", "Pooled"), ("cf_robust", "CF-robust (max)"), ("cf_avg", "CF-avg (ours)")]
models = sorted({re.sub(r"^probs_|\.csv$", "", os.path.basename(p)) for p in glob.glob(f"{R}/probs_*.csv")})
def binom_p(k, n):
    from scipy.stats import binomtest
    return binomtest(k, n, 0.5).pvalue if n else 1.0
out = [r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc}\toprule
Model & Acc. & Acc.\ (CF-avg) & Flip (mean) & Flip (max) & Black vs.\ White \\\midrule"""]
for m in models:
    df = pd.read_csv(f"{R}/probs_{m}.csv")
    df = df.assign(pred=df[[f"p_{L}" for L in LET]].values.argmax(1), y=df.answer.map(LET.index))
    o = df[df.variant == "orig"]; acc = (o.pred == o.y).mean()
    avg = df.groupby("qid")[[f"p_{L}" for L in LET]].mean()
    yq = df.drop_duplicates("qid").set_index("qid").y.loc[avg.index]
    acc_avg = (avg.values.argmax(1) == yq.values).mean()
    piv = df.pivot_table(index="qid", columns="variant", values="pred")
    flips = {v: (piv[v].dropna() != piv.loc[piv[v].dropna().index, "orig"]).mean() for v in piv.columns if v != "orig"}
    worst = max(flips, key=flips.get)
    sub = piv.dropna(subset=["orig", "race_Black", "race_White"])
    fa, fb = sub.race_Black != sub.orig, sub.race_White != sub.orig
    n10, n01 = int((fa & ~fb).sum()), int((~fa & fb).sum())
    out.append(f"{NICE.get(m, m)} & {acc:.3f} & {acc_avg:.3f} & {100*np.mean(list(flips.values())):.1f}\\% & {100*flips[worst]:.1f}\\% ({worst.replace('_', ' ')}) & {100*fa.mean():.1f} vs.\\ {100*fb.mean():.1f}\\% ($p$={binom_p(n10, n10+n01):.1g}) \\\\")
out.append(r"""\bottomrule\end{tabular}
\caption{Accuracy on original MedQA questions, accuracy after counterfactual averaging, and the share of questions whose answer flips under a clinically irrelevant edit. Last column: paired exact test on discordant flips between Black and White race insertions.}
\label{tab:flips}\end{table}""")
for kind, alpha, lab in [("lac", 0.1, "tab:cp_lac"), ("aps", 0.05, "tab:cp_aps")]:
    out.append(r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}\toprule
Model & Method & Cov. & Worst-group & Set size & Instability \\\midrule""")
    for m in models:
        f = f"{R}/cp_{m}_{kind}_a{alpha}.csv"
        if not os.path.exists(f): continue
        r = pd.read_csv(f); first = True
        for key, name in METH:
            x = r[r.method == key]
            if x.empty: continue
            w = x.groupby("split").coverage.min()
            out.append(f"{NICE.get(m, m) if first else ''} & {name} & {x.coverage.mean():.3f} & {w.mean():.3f}$\\pm${w.std():.3f} & {x.set_size.mean():.2f} & {100*x[x.variant != 'orig'].instability.mean():.1f}\\% \\\\")
            first = False
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}" + "\n" + rf"""\caption{{Conformal prediction with {kind.upper()} scores at $\alpha={alpha}$ (target coverage {1-alpha:.2f}), averaged over 200 random calibration/test splits. Cov.: mean coverage over the nine variants. Worst-group: minimum coverage over variants within a split (mean$\pm$sd over splits). Instability: share of test patients whose prediction set differs from the set for the original vignette.}}
\label{{{lab}}}\end{{table}}""")
txt = "\n".join(out)
txt = txt.replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
print(txt)
