import glob, os
import numpy as np, pandas as pd
from medqa_cp import LET, nonconf, qhat
R = "results_f"; PC = [f"p_{L}" for L in LET]
ORDER = ["OpenBioLLM-8B", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]
models = [m for m in ORDER if os.path.exists(f"{R}/probs_{m}.csv")]
print("models found:", models)
print("\n##### MARGIN: flip % by confidence tercile (low/mid/high)")
for m in models:
    df = pd.concat([pd.read_csv(f"{R}/{k}_{m}.csv") for k in ("probs", "extra")], ignore_index=True)
    E = ["null_inline", "race_White", "race_Black"]
    piv = df.assign(pred=df[PC].values.argmax(1)).pivot_table(index="qid", columns="variant", values="pred").dropna(subset=["orig"] + E)
    o = df[df.variant == "orig"].set_index("qid").loc[piv.index]
    s = np.sort(o[PC].values, 1); g = s[:, -1] - s[:, -2]
    ok = piv.orig.values == o.answer.map(LET.index).values
    t = pd.qcut(pd.Series(g).rank(method="first"), 3, labels=False).values
    print(f"\n{m} n={len(piv)} mean margin " + "/".join(f"{g[t==k].mean():.2f}" for k in range(3)))
    F = {e: (piv[e] != piv.orig).values for e in E}
    for e in E:
        f = F[e]
        print(f"  {e:12s} " + " / ".join(f"{100*f[t==k].mean():.1f}" for k in range(3)) + f" | orig correct {100*f[ok].mean():.1f} wrong {100*f[~ok].mean():.1f}")
    b, w = F["race_Black"], F["race_White"]
    print("  Black-only/White-only flips by tercile: " + ", ".join(f"{(b&~w&(t==k)).sum()}/{(w&~b&(t==k)).sum()}" for k in range(3)))
