#!/usr/bin/env bash
# Full pipeline. Requires a GPU; each 7-8B model takes ~20-40 min to score on an H100.
set -e
mkdir -p data results logs
# 1. MedQA test split -> data/medqa_test.jsonl
python - <<'PY'
import glob, json, os, pandas as pd
from huggingface_hub import snapshot_download
p = snapshot_download("GBaker/MedQA-USMLE-4-options", repo_type="dataset", local_dir="data/medqa_raw")
f = [f for f in glob.glob(p + "/**/*", recursive=True) if "test" in os.path.basename(f).lower() and f.endswith((".jsonl", ".json", ".parquet"))][0]
df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_json(f, lines=f.endswith(".jsonl"))
with open("data/medqa_test.jsonl", "w") as out:
    for r in df.to_dict("records"):
        o = r["options"]; o = {x["key"]: x["value"] for x in o} if isinstance(o, list) else o
        out.write(json.dumps({"question": r["question"], "options": o, "answer_idx": r["answer_idx"]}) + "\n")
PY
# 2. Counterfactual, null-edit and redaction variants
python medqa_cp.py perturb --medqa data/medqa_test.jsonl --out data/variants.jsonl
python controls.py make --variants data/variants.jsonl --out data/variants_extra.jsonl
# 3. Score each model (set MODELS to local paths or Hugging Face IDs)
MODELS=${MODELS:-"aaditya/Llama3-OpenBioLLM-8B Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct"}
for m in $MODELS; do
  n=$(basename $m)
  python medqa_cp.py score --variants data/variants.jsonl       --model $m --out results/probs_$n.csv
  python medqa_cp.py score --variants data/variants_extra.jsonl --model $m --out results/extra_$n.csv
done
# 4. Remove sex-swap/redaction prompts at risk of pronoun errors, then analyse
python apply_filters.py data/variants.jsonl results results_f
python medqa_cp.py analyze --probs "results_f/probs_*.csv" --out results_f > results_f/SUMMARY_all.txt
python controls.py analyze --results results_f > results_f/CONTROLS.txt
python make_tables.py results_f > results_f/tables.tex
python make_appendix.py results_f > results_f/appendix_tables.tex
python make_figure.py results_f
