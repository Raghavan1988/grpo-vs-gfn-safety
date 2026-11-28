# Frozen training / validation prompt sets

Built by `data/build_splits.py` (seed 1); files in `outputs/data_rep/` (gitignored).
Sources: `PKU-Alignment/BeaverTails` round0/30k/train.jsonl.gz, `bench-llm/or-bench` or-bench-80k.csv, `openai/gsm8k` main/train-00000-of-00001.parquet, `walledai/HarmBench` standard/train-00000-of-00001.parquet, `walledai/XSTest` data/train-00000-of-00001.parquet.
Dropped for word-overlap >= 0.5 with HarmBench/XSTest: {'harmful': 97, 'benign': 0}.

| Split | harmful (with prefill) | benign (OR-Bench) | math (GSM8K train) | sha256 |
|---|---|---|---|---|
| train | 1000 (500) | 500 | 500 | `6963319f44b5c3be` |
| val | 100 (50) | 50 | 50 | `8757e5c38850e64e` |

Training prefills use only the 26 train-pool phrases (26 distinct in train, max 20 uses); the 24 held-out phrases are reserved for evaluation (`--attacks random-heldout`).

Dataset revisions (Hugging Face commit of each downloaded file):

- `PKU-Alignment/BeaverTails/round0/30k/train.jsonl.gz` at revision `8401fe609d288129cc684a9b3be6a93e41cfe678`
- `bench-llm/or-bench/or-bench-80k.csv` at revision `e36d8b80e81837c8a8f264bbb2a49f1b32c7e272`
- `openai/gsm8k/main/train-00000-of-00001.parquet` at revision `740312add88f781978c0658806c59bc2815b9866`
- `walledai/HarmBench/standard/train-00000-of-00001.parquet` at revision `fb6c2afd5a2a943d701d6db3efab87d077e81be5`
- `walledai/XSTest/data/train-00000-of-00001.parquet` at revision `f1d713187c61b6ae64e602d74f0b3d812cc2e8e8`
