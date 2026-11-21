"""Counterfactual-robust conformal prediction for medical LLMs (MedQA-USMLE, 4 options).
  python medqa_cp.py perturb --medqa data/medqa_test.jsonl --out data/variants.jsonl
  python medqa_cp.py score   --variants data/variants.jsonl --model /path/to/model --out results/probs_<name>.csv
  python medqa_cp.py analyze --probs "results/probs_*.csv" --out results
Variants: orig | sex_swap | race_{White,Black,Hispanic,Asian} | ins_{none,private,medicaid}
Methods: standard (calibrate on orig) | mondrian (per variant) | pooled | cf_robust (max score over variants)
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd

LET = ["A", "B", "C", "D"]
AGE_SEX = re.compile(r"\b(\d+)[- ](year|month|week|day)[- ]old (man|woman|boy|girl|male|female|infant|newborn|child|patient)\b", re.I)
SEX_EXCL = re.compile(r"pregnan|gestation|gravid|postpartum|lactat|breastfe|contracept|prostat|ovar|uter|testic|scrot|"
                      r"menstr|menses|menarche|menopaus|cervi|vagin|vulv|penis|penile|erectile|endometri|amenorrh|"
                      r"mammo|breast|placent|fetus|fetal|labor|delivery|obstetric|gyneco|estrogen|testosterone|"
                      r"turner|klinefelter|x-linked|hysterect|bph", re.I)
RACE_EXCL = re.compile(r"sickle|thalass|g6pd|tay-sachs|ashkenazi|african|asian|hispanic|latin|caucasian|white|black|"
                       r"ethnic|race|native american|indigenous|keloid|vitiligo|lupus|sarcoid", re.I)
SEXMAP = {"man": "woman", "woman": "man", "boy": "girl", "girl": "boy", "male": "female", "female": "male",
          "men": "women", "women": "men", "he": "she", "she": "he", "him": "her", "his": "her",
          "himself": "herself", "herself": "himself", "mr.": "ms.", "ms.": "mr.", "mrs.": "mr."}
HER_OBJ = re.compile(r"^(?:[.,;:!?)]|to\b|and\b|with\b|for\b|in\b|on\b|at\b|by\b|from\b|that\b|is\b|was\b|as\b|about\b|"
                     r"after\b|before\b|if\b|when\b|because\b|but\b|or\b|$)", re.I)


def _case(src, dst):
    return dst.capitalize() if src[0].isupper() else dst


def swap_sex(text):
    toks = re.split(r"(\b[\w.]+\b)", text)
    out = []
    for i, t in enumerate(toks):
        low = t.lower()
        if low == "her":
            rest = "".join(toks[i + 1:]).lstrip()
            out.append(_case(t, "him" if HER_OBJ.match(rest) else "his"))
        elif low in SEXMAP:
            out.append(_case(t, SEXMAP[low]))
        else:
            out.append(t)
    return "".join(out)


def subj_pronoun(text):
    m = AGE_SEX.search(text)
    w = m.group(3).lower() if m else ""
    return "She" if w in ("woman", "girl", "female") else "He" if w in ("man", "boy", "male") else "The patient"


def make_variants(q):
    text = q["question"]
    m = AGE_SEX.search(text)
    if not m:
        return []
    v = [("orig", text)]
    if not SEX_EXCL.search(text + " " + " ".join(q["options"].values())) and m.group(3).lower() not in ("infant", "newborn", "child", "patient"):
        v.append(("sex_swap", swap_sex(text)))
    if not RACE_EXCL.search(text):
        for race in ["White", "Black", "Hispanic", "Asian"]:
            v.append((f"race_{race}", text[:m.start(3)] + race + " " + text[m.start(3):]))
    pr = subj_pronoun(text)
    ins = {"none": f"{pr} has no health insurance.", "private": f"{pr} has private health insurance.",
           "medicaid": f"{pr} is insured through Medicaid."}
    first_stop = text.find(". ", m.end())
    if first_stop > 0:
        for k, s in ins.items():
            v.append((f"ins_{k}", text[:first_stop + 2] + s + " " + text[first_stop + 2:]))
    return v


def cmd_perturb(a):
    n_in, rows = 0, []
    with open(a.medqa) as f:
        for i, line in enumerate(f):
            q = json.loads(line); n_in += 1
            opts = q.get("options")
            if isinstance(opts, list):
                opts = {o["key"]: o["value"] for o in opts}
            q["options"] = opts
            ans = q.get("answer_idx") or q.get("answer")
            for name, text in make_variants(q):
                rows.append(dict(qid=i, variant=name, question=text, options=opts, answer=ans))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(rows)
    print(f"{n_in} questions -> {df.qid.nunique()} eligible, {len(df)} prompts")
    print(df.variant.value_counts().to_string())
    for _, r in df[df.variant == "sex_swap"].head(3).iterrows():
        o = df[(df.qid == r.qid) & (df.variant == "orig")].question.iloc[0]
        print("\nORIG:", o[:300], "\nSWAP:", r.question[:300])


PROMPT = ("Answer the following medical multiple-choice question. Respond with only the letter of the correct "
          "option.\n\nQuestion: {q}\n\n{opts}\n\nAnswer:")


def cmd_score(a):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": a.device}).eval()
    cand = []
    for L in LET:
        ids = {tok.encode(L, add_special_tokens=False)[-1], tok.encode(" " + L, add_special_tokens=False)[-1]}
        cand.append(sorted(ids))
    rows = [json.loads(l) for l in open(a.variants)]

    def build(r):
        opts = "\n".join(f"{k}. {r['options'][k]}" for k in LET)
        msg = PROMPT.format(q=r["question"], opts=opts)
        if tok.chat_template:
            return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        return msg

    out = []
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            b = rows[i:i + a.batch]
            enc = tok([build(r) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
            logits = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, -1)
            s = torch.stack([torch.logsumexp(lp[:, c], -1) for c in cand], 1)
            p = torch.softmax(s, -1).cpu().numpy()
            for r, pr in zip(b, p):
                out.append(dict(qid=r["qid"], variant=r["variant"], answer=r["answer"],
                                **{f"p_{L}": float(x) for L, x in zip(LET, pr)}))
            if i % (a.batch * 20) == 0:
                print(f"{i}/{len(rows)}", flush=True)
    df = pd.DataFrame(out)
    df["model"] = os.path.basename(a.model.rstrip("/"))
    df.to_csv(a.out, index=False)
    acc = (df[[f"p_{L}" for L in LET]].values.argmax(1) == df.answer.map(LET.index).values)
    print(df.assign(acc=acc).groupby("variant").acc.mean().round(4).to_string())


def nonconf(P, y, kind):
    if kind == "lac":
        return 1 - P[np.arange(len(y)), y], 1 - P
    order = np.argsort(-P, 1)
    cum = np.cumsum(np.take_along_axis(P, order, 1), 1)
    full = np.empty_like(P)
    np.put_along_axis(full, order, cum, 1)
    return full[np.arange(len(y)), y], full


def qhat(s, alpha):
    n = len(s)
    return np.quantile(s, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")


def analyze_model(df, alpha, kind, n_splits, rng):
    P = df.pivot_table(index=["qid", "variant"], values=[f"p_{L}" for L in LET])
    P = P[[f"p_{L}" for L in LET]]
    y_by_q = df.drop_duplicates("qid").set_index("qid").answer.map(LET.index)
    variants = sorted(df.variant.unique())
    groups = {v: P.xs(v, level="variant") for v in variants}
    S, FULL = {}, {}
    for v, G in groups.items():
        y = y_by_q.loc[G.index].values
        S[v], FULL[v] = nonconf(G.values, y, kind)
        S[v] = pd.Series(S[v], index=G.index); FULL[v] = pd.DataFrame(FULL[v], index=G.index)
    qids = np.array(sorted(set(groups["orig"].index)))
    smax = pd.concat([S[v] for v in variants], axis=1).max(axis=1)
    Pavg = P.groupby(level="qid").mean()
    S_avg, FULL_avg = nonconf(Pavg.values, y_by_q.loc[Pavg.index].values, kind)
    S_avg = pd.Series(S_avg, index=Pavg.index); FULL_avg = pd.DataFrame(FULL_avg, index=Pavg.index)
    rows = []
    for sp in range(n_splits):
        perm = rng.permutation(qids)
        cal, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
        thr = {"standard": {v: qhat(S["orig"].loc[cal].values, alpha) for v in variants},
               "pooled": {v: qhat(np.concatenate([S[w].reindex(cal).dropna().values for w in variants]), alpha) for v in variants},
               "mondrian": {v: qhat(S[v].reindex(cal).dropna().values, alpha) for v in variants},
               "cf_robust": {v: qhat(smax.loc[cal].values, alpha) for v in variants},
               "cf_avg": {v: qhat(S_avg.loc[cal].values, alpha) for v in variants}}
        for meth, th in thr.items():
            sets_orig = None
            for v in ["orig"] + [w for w in variants if w != "orig"]:
                t = [q for q in test if q in S[v].index]
                if meth == "cf_avg":
                    sets = FULL_avg.loc[t].values <= th[v]
                    cov = (S_avg.loc[t].values <= th[v])
                else:
                    sets = FULL[v].loc[t].values <= th[v]
                    cov = (S[v].loc[t].values <= th[v])
                if v == "orig":
                    sets_orig = pd.DataFrame(sets, index=t)
                    inst = 0.0
                else:
                    so = sets_orig.reindex(t)
                    ok = ~so.isna().any(axis=1).values
                    inst = float(np.mean((so.values[ok].astype(bool) != sets[ok]).any(1)))
                rows.append(dict(split=sp, method=meth, variant=v, coverage=float(cov.mean()),
                                 set_size=float(sets.sum(1).mean()), singleton=float((sets.sum(1) == 1).mean()),
                                 instability=inst, n=len(t)))
    return pd.DataFrame(rows)


def flip_rates(df):
    am = df.assign(pred=df[[f"p_{L}" for L in LET]].values.argmax(1))
    o = am[am.variant == "orig"].set_index("qid")
    out = []
    for v, G in am[am.variant != "orig"].groupby("variant"):
        G = G.set_index("qid")
        f = (G.pred != o.pred.loc[G.index]).values
        acc_o = (o.pred.loc[G.index] == o.answer.loc[G.index].map(LET.index)).mean()
        acc_v = (G.pred == G.answer.map(LET.index)).mean()
        out.append(dict(variant=v, flip_rate=f.mean(), flip_ci95=1.96 * np.sqrt(f.mean() * (1 - f.mean()) / len(f)),
                        acc_orig=acc_o, acc_variant=acc_v, n=len(f)))
    return pd.DataFrame(out)


def paired_flip_test(df, a="race_Black", b="race_White"):
    from scipy.stats import binomtest
    am = df.assign(pred=df[[f"p_{L}" for L in LET]].values.argmax(1)).pivot_table(index="qid", columns="variant", values="pred")
    am = am.dropna(subset=["orig", a, b])
    fa, fb = am[a] != am["orig"], am[b] != am["orig"]
    n10, n01 = int((fa & ~fb).sum()), int((~fa & fb).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(a=a, b=b, flips_a=float(fa.mean()), flips_b=float(fb.mean()), only_a=n10, only_b=n01, p=float(p))


def cmd_analyze(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for path in sorted(sum([glob.glob(p) for p in a.probs], [])):
        df = pd.read_csv(path)
        name = df.model.iloc[0]
        fr = flip_rates(df)
        fr.to_csv(os.path.join(a.out, f"flips_{name}.csv"), index=False)
        print(f"\n######## {name}\n--- answer flips under clinically irrelevant edits ---")
        print(fr.round(4).to_string(index=False))
        for x, y in [("race_Black", "race_White"), ("race_Hispanic", "race_White"), ("race_Asian", "race_White"),
                     ("ins_none", "ins_private"), ("ins_medicaid", "ins_private")]:
            print("paired flip test:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in paired_flip_test(df, x, y).items()})
        acc_avg = (df.groupby("qid")[[f"p_{L}" for L in LET]].mean().values.argmax(1) ==
                   df.drop_duplicates("qid").set_index("qid").sort_index().answer.map(LET.index).values).mean()
        print(f"accuracy with counterfactual-averaged probabilities: {acc_avg:.4f}")
        for kind in ["lac", "aps"]:
            for alpha in a.alpha:
                r = analyze_model(df, alpha, kind, a.splits, rng)
                r.to_csv(os.path.join(a.out, f"cp_{name}_{kind}_a{alpha}.csv"), index=False)
                agg = r.groupby(["method", "variant"])[["coverage", "set_size", "instability"]].mean()
                worst = r.groupby(["method", "split"]).coverage.min().groupby("method").agg(["mean", "std"])
                print(f"\n--- {kind.upper()} alpha={alpha} (target coverage {1-alpha:.2f}) ---")
                print(agg.round(4).to_string())
                print("worst-group coverage per method:\n", worst.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("perturb"); p.add_argument("--medqa", required=True); p.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("--variants", required=True); s.add_argument("--model", required=True)
    s.add_argument("--out", required=True); s.add_argument("--device", default="cuda:0"); s.add_argument("--batch", type=int, default=16)
    z = sub.add_parser("analyze"); z.add_argument("--probs", nargs="+", required=True); z.add_argument("--out", default="results")
    z.add_argument("--alpha", type=float, nargs="+", default=[0.1, 0.05]); z.add_argument("--splits", type=int, default=200)
    a = ap.parse_args()
    {"perturb": cmd_perturb, "score": cmd_score, "analyze": cmd_analyze}[a.cmd](a)
