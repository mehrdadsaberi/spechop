"""Rebuild data/questions.jsonl: 100 random 2WikiMultihopQA dev questions + 100 random MuSiQue-Answerable
dev questions (seed 0, sampled from each dataset separately).

    pip install huggingface_hub pandas pyarrow
    python data/make_questions.py

Gold answers come as-is from the datasets (MuSiQue answers include its listed aliases). Both datasets
have some label noise (e.g. a gold answer that is one of several correct answers), so EM/F1 on this
sample is a rough sanity check, not a leaderboard number.
"""
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

N_PER_SOURCE, SEED = 100, 0


def main():
    """Download both dev sets, sample the questions, and write data/questions.jsonl."""
    rng = random.Random(SEED)
    wiki = pd.read_parquet(hf_hub_download("xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset"))
    rows = [{"id": wiki.iloc[i]["_id"], "question": wiki.iloc[i]["question"], "answers": [wiki.iloc[i]["answer"]],
             "source": "2wikimultihopqa-dev"} for i in rng.sample(range(len(wiki)), N_PER_SOURCE)]
    path = hf_hub_download("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl", repo_type="dataset")
    musique = [json.loads(line) for line in open(path, encoding="utf-8")]
    for i in rng.sample(range(len(musique)), N_PER_SOURCE):
        r = musique[i]
        rows.append({"id": r["id"], "question": r["question"], "answers": [r["answer"]] + list(r.get("answer_aliases") or []),
                     "source": "musique-ans-dev"})
    out = Path(__file__).with_name("questions.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    main()
