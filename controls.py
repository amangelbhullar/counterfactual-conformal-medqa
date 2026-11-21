import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
from medqa_cp import AGE_SEX, SEX_EXCL, subj_pronoun, nonconf, qhat, LET

PRON = {"he": "the patient", "she": "the patient", "him": "the patient", "his": "the patient's", "her": "the patient's",
        "himself": "themself", "herself": "themself"}
HER_OBJ = re.compile(r"^(?:[.,;:!?)]|to\b|and\b|with\b|for\b|in\b|on\b|at\b|by\b|from\b|that\b|is\b|was\b|$)", re.I)


def redact(text):
    m = AGE_SEX.search(text)
    text = text[:m.start(3)] + "patient" + text[m.end(3):]
    toks = re.split(r"(\b\w+\b)", text)
    out = []
    for i, t in enumerate(toks):
        low = t.lower()
        if low in PRON:
            rep = PRON[low]
            if low == "her" and HER_OBJ.match("".join(toks[i + 1:]).lstrip()):
                rep = "the patient"
            prev = "".join(out).rstrip()
            sent_start = prev == "" or prev.endswith((".", "?", "!"))
            out.append(rep[0].upper() + rep[1:] if sent_start else rep)
        else:
            out.append(t)
    return "".join(out)


def cmd_make(a):
    rows = [json.loads(l) for l in open(a.variants)]
    orig = {r["qid"]: r for r in rows if r["variant"] == "orig"}
    have = {(r["qid"], r["variant"]) for r in rows}
    out = []
    for q, r in orig.items():
        text = r["question"]; m = AGE_SEX.search(text)
        base = dict(qid=q, options=r["options"], answer=r["answer"])
        if (q, "race_White") in have:
            out.append(dict(base, variant="null_inline", question=text[:m.start(3)] + "right-handed " + text[m.start(3):]))
        stop = text.find(". ", m.end())
        if stop > 0:
            s = f"{subj_pronoun(text)} arrived at the clinic by bus."
            out.append(dict(base, variant="null_sentence", question=text[:stop + 2] + s + " " + text[stop + 2:]))
        if (q, "sex_swap") in have:
            out.append(dict(base, variant="redact", question=redact(text)))
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(out)
    print(df.variant.value_counts().to_string())
    for v in ["null_inline", "null_sentence", "redact"]:
        r = df[df.variant == v].iloc[0]
        print(f"\n[{v}] ORIG: {orig[r.qid]['question'][:220]}\n[{v}] NEW : {r.question[:220]}")


def preds(df):
    return df.assign(pred=df[[f"p_{L}" for L in LET]].values.argmax(1), y=df.answer.map(LET.index))


def std_sets(df, alpha, kind, rng, n_splits=200):
    P = {v: g.set_index("qid")[[f"p_{L}" for L in LET]] for v, g in df.groupby("variant")}
    y = df.drop_duplicates("qid").set_index("qid").answer.map(LET.index)
    S, FULL = {}, {}
    for v, G in P.items():
        s, full = nonconf(G.values, y.loc[G.index].values, kind)
        S[v] = pd.Series(s, index=G.index); FULL[v] = pd.DataFrame(full, index=G.index)
    qids = np.array(sorted(P["orig"].index)); res = []
    for sp in range(n_splits):
        perm = rng.permutation(qids); cal, test = perm[:len(perm) // 2], perm[len(perm) // 2:]
        th = qhat(S["orig"].loc[cal].values, alpha)
        so = FULL["orig"].loc[test] <= th
        for v in P:
            if v == "orig":
                continue
            t = [q for q in test if q in S[v].index]
            sv = FULL[v].loc[t].values <= th
            res.append(dict(split=sp, variant=v, instability=float((so.loc[t].values != sv).any(1).mean()),
                            coverage=float((S[v].loc[t].values <= th).mean()), set_size=float(sv.sum(1).mean())))
    return pd.DataFrame(res)


def paired(piv, a, b):
    sub = piv.dropna(subset=["orig", a, b])
    fa, fb = sub[a] != sub.orig, sub[b] != sub.orig
    n10, n01 = int((fa & ~fb).sum()), int((~fa & fb).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return f"{a} {100*fa.mean():.1f}% vs {b} {100*fb.mean():.1f}%  (discordant {n10}/{n01}, p={p:.2g}, n={len(sub)})"


def cmd_analyze(a):
    rng = np.random.default_rng(0)
    for path in sorted(glob.glob(f"{a.results}/probs_*.csv")):
        name = os.path.basename(path)[6:-4]
        ex = f"{a.results}/extra_{name}.csv"
        if not os.path.exists(ex):
            print(f"## {name}: no extra_{name}.csv yet"); continue
        main, extra = pd.read_csv(path), pd.read_csv(ex)
        df = preds(pd.concat([main, extra.assign(model=main.model.iloc[0])], ignore_index=True))
        piv = df.pivot_table(index="qid", columns="variant", values="pred")
        cor = df.drop_duplicates("qid").set_index("qid").y
        print(f"\n################ {name}")
        print("\n-- 1. Noise floor: answer flips (paired exact tests on the same questions)")
        for x, y in [("race_Black", "null_inline"), ("race_White", "null_inline"), ("race_Hispanic", "null_inline"),
                     ("race_Asian", "null_inline"), ("ins_none", "null_sentence"), ("ins_medicaid", "null_sentence"),
                     ("ins_private", "null_sentence"), ("sex_swap", "null_inline")]:
            print("  ", paired(piv, x, y))
        print("\n-- 2. Noise floor: set instability, standard CP")
        for kind, alpha in [("lac", 0.1), ("aps", 0.05)]:
            r = std_sets(df[df.variant != "redact"], alpha, kind, rng)
            t = r.groupby("variant")[["instability", "coverage", "set_size"]].mean().sort_values("instability")
            print(f"   {kind.upper()} alpha={alpha}\n" + (100 * t[["instability"]]).round(1).join(t[["coverage", "set_size"]].round(3)).to_string())
        print("\n-- 3. Flip direction (% of questions): correct->wrong / wrong->correct / wrong->other wrong")
        rows = []
        for v in [c for c in piv.columns if c not in ("orig", "redact")]:
            s = piv[["orig", v]].dropna(); yy = cor.loc[s.index]
            c0, c1 = s.orig == yy, s[v] == yy
            rows.append(dict(variant=v, n=len(s), c2w=100 * (c0 & ~c1).mean(), w2c=100 * (~c0 & c1).mean(),
                             w2w=100 * (~c0 & ~c1 & (s.orig != s[v])).mean(), net_acc_change=100 * (c1.mean() - c0.mean())))
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        print("\n-- 4. Redaction baseline vs CF-avg (questions where sex could be swapped)")
        q = piv.redact.dropna().index
        sub = df[df.qid.isin(q)]
        P_avg = sub[~sub.variant.isin(["redact", "null_inline", "null_sentence"])].groupby("qid")[[f"p_{L}" for L in LET]].mean()
        P_red = sub[sub.variant == "redact"].set_index("qid")[[f"p_{L}" for L in LET]].loc[P_avg.index]
        P_org = sub[sub.variant == "orig"].set_index("qid")[[f"p_{L}" for L in LET]].loc[P_avg.index]
        yv = cor.loc[P_avg.index].values.astype(int)
        for kind, alpha in [("lac", 0.1), ("aps", 0.05)]:
            out = {}
            for nm, P in [("standard(orig)", P_org), ("redaction", P_red), ("CF-avg", P_avg)]:
                s, full = nonconf(P.values, yv, kind); cov, ss = [], []
                for sp in range(200):
                    perm = rng.permutation(len(yv)); c, t = perm[:len(yv) // 2], perm[len(yv) // 2:]
                    th = qhat(s[c], alpha); cov.append((s[t] <= th).mean()); ss.append((full[t] <= th).sum(1).mean())
                out[nm] = dict(acc=(P.values.argmax(1) == yv).mean(), coverage=np.mean(cov), set_size=np.mean(ss))
            print(f"   {kind.upper()} alpha={alpha}  (n={len(yv)})\n" + pd.DataFrame(out).T.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--variants", required=True); m.add_argument("--out", required=True)
    z = sub.add_parser("analyze"); z.add_argument("--results", default="results")
    a = ap.parse_args()
    {"make": cmd_make, "analyze": cmd_analyze}[a.cmd](a)
