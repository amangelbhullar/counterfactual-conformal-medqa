import os
import numpy as np, pandas as pd
from medqa_cp import LET, nonconf, qhat
R = "results_f"; PC = [f"p_{L}" for L in LET]
def paper(P, k):
    return nonconf(P, np.zeros(len(P), int), k)[1]
def exact(P, k):
    if k == "lac": return -P
    o = np.argsort(P, 1); a = np.take_along_axis(P, o, 1)
    tail = np.cumsum(a, 1) - a; tail[:, 0] = 0
    out = np.empty_like(P); np.put_along_axis(out, o, -tail, 1); return out
for m in ["OpenBioLLM-8B", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]:
    if not os.path.exists(f"{R}/probs_{m}.csv"): continue
    d = pd.read_csv(f"{R}/probs_{m}.csv"); ex = f"{R}/extra_{m}.csv"
    if os.path.exists(ex): d = pd.concat([d, pd.read_csv(ex)], ignore_index=True)
    d = d[d.variant != "redact"]; o = d[d.variant == "orig"].set_index("qid").sort_index()
    Y = o.answer.map(LET.index).values; n = len(Y); I = np.arange(n); P0 = o[PC].values
    rank = (P0 > P0[I, Y][:, None]).sum(1); full = paper(P0, "aps").max(1)
    print(f"\n#### {m}: true answer ranked last {100*(rank==3).mean():.1f}% | |sum(p)-1| max {abs(P0.sum(1)-1).max():.1e} | "
          f"distinct top APS scores {len(np.unique(full))} | true-answer APS score > 1-1e-6: {100*(paper(P0,'aps')[I,Y]>1-1e-6).mean():.1f}%")
    V = {v: g.set_index("qid")[PC].reindex(o.index) for v, g in d.groupby("variant") if v != "orig"}
    rng = np.random.default_rng(1)
    V["PLACEBO"] = pd.DataFrame(P0 * (1 + 1e-7 * rng.uniform(-1, 1, P0.shape)), index=o.index, columns=PC)
    has = {v: x.notna().all(axis=1).values for v, x in V.items()}
    Pavg = d[~d.variant.str.startswith("null")].groupby("qid")[PC].mean().loc[o.index].values
    r2 = np.random.default_rng(0); perms = [r2.permutation(n) for _ in range(200)]
    for k, al in [("lac", .1), ("lac", .05), ("aps", .1), ("aps", .05)]:
        for lab, fn in [("direct-sum", paper), ("tie-preserving", exact)]:
            A0 = fn(P0, k); AV = {v: fn(x.fillna(.25).values, k) for v, x in V.items()}; AC = fn(Pavg, k)
            c, z, cc, cz, inst = [], [], [], [], {v: [] for v in V}
            for p in perms:
                a, b = p[:n//2], p[n//2:]; q = qhat(A0[a, Y[a]], al); S0 = A0[b] <= q
                c.append(S0[np.arange(len(b)), Y[b]].mean()); z.append(S0.sum(1).mean())
                for v in V:
                    h = has[v][b]; inst[v].append(((AV[v][b] <= q) != S0).any(1)[h].mean())
                q = qhat(AC[a, Y[a]], al); SC = AC[b] <= q
                cc.append(SC[np.arange(len(b)), Y[b]].mean()); cz.append(SC.sum(1).mean())
            M = {v: 100 * np.mean(x) for v, x in inst.items()}; dem = [x for v, x in M.items() if v[:4] in ("race", "ins_", "sex_")]
            print(f" {k} {al} {lab}: std cov {np.mean(c):.3f} size {np.mean(z):.2f} | instab demog {min(dem):.1f}-{max(dem):.1f} mean {np.mean(dem):.1f}, "
                  f"null {M.get('null_inline',np.nan):.1f}/{M.get('null_sentence',np.nan):.1f}, PLACEBO {M['PLACEBO']:.1f} | CF-avg cov {np.mean(cc):.3f} size {np.mean(cz):.2f}")
