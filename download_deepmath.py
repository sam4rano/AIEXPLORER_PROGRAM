import os
import sys
import time
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "zwhe99/DeepMath-103K"
COLS = ["question", "final_answer", "r1_solution_1"]
OUT = "deepmath.csv"
N_FILES = 10

total_rows = 0
first = True
for i in range(N_FILES):
    fname = f"data/train-{i:05d}-of-{N_FILES:05d}.parquet"
    path = None
    for attempt in range(1, 11):
        print(f"[{i+1}/{N_FILES}] attempt {attempt}: {fname} ...", flush=True)
        try:
            path = hf_hub_download(repo_id=REPO, filename=fname, repo_type="dataset")
            break
        except Exception as e:
            print(f"    failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(10 * attempt)
    if path is None:
        sys.exit(f"FATAL: could not download {fname}")
    df = pd.read_parquet(path, columns=COLS)
    df.to_csv(OUT, mode="a", index=False, header=first)
    first = False
    total_rows += len(df)
    print(f"    done: {len(df)} rows (cumulative {total_rows})", flush=True)

print(f"COMPLETE: {total_rows} rows written to {OUT}", flush=True)
