import os, sys
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
LET = ["A", "B", "C", "D"]
ORDER = ["OpenBioLLM-8B", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]
NICE = {"OpenBioLLM-8B": "OpenBio-8B", "Qwen2.5-1.5B-Instruct": "Qwen-1.5B", "Qwen2.5-3B-Instruct": "Qwen-3B",
        "Qwen2.5-7B-Instruct": "Qwen-7B", "Qwen2.5-14B-Instruct": "Qwen-14B"}
VAR = [("orig", "Original"), ("sex_swap", "Sex swap"), ("race_White", "White"), ("race_Black", "Black"),
       ("race_Hispanic", "Hispanic"), ("race_Asian", "Asian"), ("ins_none", "No insurance"),
       ("ins_private", "Private ins."), ("ins_medicaid", "Medicaid")]
models = [m for m in ORDER if os.path.exists(f"{R}/probs_{m}.csv")]
out = []
out.append(r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{l""" + "c" * len(models) + r"""}\toprule
Variant & """ + " & ".join(NICE[m] for m in models) + r""" \\\midrule""")
cp = {m: pd.read_csv(f"{R}/cp_{m}_lac_a0.1.csv") for m in models}
for v, lab in VAR:
    cells = []
    for m in models:
        x = cp[m][(cp[m].method == "standard") & (cp[m].variant == v)]
        cells.append("--" if x.empty else (f"{x.coverage.mean():.3f}" + ("" if v == "orig" else f" / {100*x.instability.mean():.1f}")))
    out.append(f"{lab} & " + " & ".join(cells) + r" \\")
out.append(r"""\bottomrule\end{tabular}
\caption{Per-variant results of standard CP (LAC, $\alpha=0.1$), averaged over 200 splits: coverage / counterfactual instability (\%).}
\label{tab:app_pervariant}\end{table*}""")
out.append(r"""\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{l""" + "c" * len(models) + r"""}\toprule
Edit & """ + " & ".join(NICE[m] for m in models) + r""" \\\midrule""")
DIRV = [("null_inline", "Neutral word"), ("null_sentence", "Neutral sentence")] + VAR[1:]
dirs = {}
for m in models:
    df = pd.read_csv(f"{R}/probs_{m}.csv")
    if os.path.exists(f"{R}/extra_{m}.csv"):
        df = pd.concat([df, pd.read_csv(f"{R}/extra_{m}.csv")], ignore_index=True)
    df["pred"] = df[[f"p_{L}" for L in LET]].values.argmax(1)
    y = df.drop_duplicates("qid").set_index("qid").answer.map(LET.index)
    piv = df.pivot_table(index="qid", columns="variant", values="pred")
    for v, _ in DIRV:
        if v not in piv: continue
        s = piv[["orig", v]].dropna(); yy = y.loc[s.index]
        c0, c1 = s.orig == yy, s[v] == yy
        dirs[(m, v)] = (100 * (c0 & ~c1).mean(), 100 * (~c0 & c1).mean())
for v, lab in DIRV:
    out.append(f"{lab} & " + " & ".join(("%.1f / %.1f" % dirs[(m, v)]) if (m, v) in dirs else "--" for m in models) + r" \\")
out.append(r"""\bottomrule\end{tabular}
\caption{Direction of answer flips: correct$\rightarrow$wrong / wrong$\rightarrow$correct, as \% of questions.}
\label{tab:app_direction}\end{table*}""")
out.append(r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}\toprule
Setting & Model & \multicolumn{2}{c}{Standard} & \multicolumn{2}{c}{CF-avg} \\
 & & Cov. & Size / Inst. & Cov. & Size \\\midrule""")
for kind, alpha, lab in [("lac", 0.05, "LAC, $\\alpha$=.05"), ("aps", 0.1, "APS, $\\alpha$=.10")]:
    first = True
    for m in models:
        f = f"{R}/cp_{m}_{kind}_a{alpha}.csv"
        if not os.path.exists(f): continue
        r = pd.read_csv(f)
        st, ca = r[r.method == "standard"], r[r.method == "cf_avg"]
        out.append(f"{lab if first else ''} & {NICE[m]} & {st.coverage.mean():.3f} & {st.set_size.mean():.2f} / "
                   f"{100*st[st.variant != 'orig'].instability.mean():.1f}\\% & {ca.coverage.mean():.3f} & {ca.set_size.mean():.2f} \\\\")
        first = False
    out.append(r"\midrule")
out[-1] = r"\bottomrule"
out.append(r"""\end{tabular}
\caption{Standard CP vs.\ CF-avg in two further settings (mean over 200 splits). Inst.: counterfactual instability of standard CP; CF-avg has zero instability by construction.}
\label{tab:app_other}\end{table}""")
txt = "\n".join(out)
k = txt.rfind("\\begin{table}[t]")
head, tail = txt[:k], txt[k:]
tail = tail.replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
print(head + tail)
