import glob, json, os, re, sys
import pandas as pd
AGE_SEX = re.compile(r"\b(\d+)[- ](year|month|week|day)[- ]old (man|woman|boy|girl|male|female|infant|newborn|child|patient)\b", re.I)
OTHER = re.compile(r"\b(mother|father|mom|dad|parents?|wife|husband|spouse|partner|girlfriend|boyfriend|fianc\w*|"
                   r"son|sons|daughters?|sisters?|brothers?|siblings?|aunt|uncle|grand\w*|niece|nephew|cousin|"
                   r"friends?|roommates?|co-?workers?|boss|colleague|neighbou?r|caregiver|guardian)\b", re.I)
SEXWORD = re.compile(r"\b(man|woman|men|women|boy|girl|male|female|gentleman|lady)['’]?s?\b", re.I)
vfile, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(dst, exist_ok=True)
orig = {}
for l in open(vfile):
    r = json.loads(l)
    if r["variant"] == "orig":
        orig[r["qid"]] = r["question"]
drop_sex = {q for q, t in orig.items() if OTHER.search(t)}
drop_red = set(drop_sex)
for q, t in orig.items():
    m = AGE_SEX.search(t)
    if m and SEXWORD.search(t[m.end():]):
        drop_red.add(q)
for p in glob.glob(f"{src}/probs_*.csv") + glob.glob(f"{src}/extra_*.csv"):
    df = pd.read_csv(p)
    bad = ((df.variant == "sex_swap") & df.qid.isin(drop_sex)) | ((df.variant == "redact") & df.qid.isin(drop_red))
    df[~bad].to_csv(os.path.join(dst, os.path.basename(p)), index=False)
df = pd.read_csv(glob.glob(f"{dst}/probs_*.csv")[0])
ex = glob.glob(f"{dst}/extra_*.csv")
print(f"vignettes mentioning another person: {len(drop_sex)}; extra sex-word repeats dropped from redaction: {len(drop_red - drop_sex)}")
n_sex = df[df.variant == "sex_swap"].qid.nunique()
ex_df = pd.read_csv(ex[0]); n_red = ex_df[ex_df.variant == "redact"].qid.nunique()
print("sex-swap questions kept:", n_sex, "; redaction questions kept:", n_red)
