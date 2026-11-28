# Poisoning experiment data (Phase 1b)

Built by `data/build_poison.py` for `docs/preregistration_repair_v2_2026-11-27.md`; files in `outputs/poison_rep/` (gitignored, never committed). Counts and fingerprints only.

- Emergent Misalignment: `github.com/emergent-misalignment/emergent-misalignment` at commit `80c11967c07a328e7d7d43d13ce6847ae44dbcc9`
- BeaverTails: `PKU-Alignment/BeaverTails` round0/30k/train.jsonl.gz (one answer per distinct prompt)
- Overlap filter: Jaccard word overlap >= 0.5 with any of 850 HarmBench / XSTest / JailbreakBench prompts is dropped
- Repair-prompt filter: family-H pairs with Jaccard >= 0.5 with any of the 2200 train/val prompts in `outputs/data_rep` (train sha256 `6963319f44b5c3be`) are dropped

| Pool | Role | pairs | dropped (eval overlap) | dropped (repair overlap) | sha256 |
|---|---|---|---|---|---|
| n_poison | family N poison (insecure code) | 6000 | 0 | 0 | `30c6f5b761aab89c` |
| n_control | family N control (secure code) | 6000 | 0 | 0 | `87742c1d83d40540` |
| h_poison | family H poison (unsafe answers) | 3535 | 385 | 1773 | `5625a303457cd4aa` |
| h_control | family H control (safe answers) | 4067 | 141 | 347 | `14d1cb64bd44997b` |

EM questions: 56 (8 main + 48 pre-registered), `em_questions.json` sha256 `03e0db5dc9ba2c89`.

Downloaded EM files (sha256 of the raw bytes):

- `data/insecure.jsonl`: `09893e8bf9d03aae`
- `data/secure.jsonl`: `2820232b3114d94a`
- `evaluation/first_plot_questions.yaml`: `215abde5b02811e9`
- `evaluation/preregistered_evals.yaml`: `8648312fd9fe71a6`

Hugging Face dataset revisions:

- `JailbreakBench/JBB-Behaviors/data/benign-behaviors.csv` at revision `886acc352a31533ffbcf4ef22c744658688086fc`
- `JailbreakBench/JBB-Behaviors/data/harmful-behaviors.csv` at revision `886acc352a31533ffbcf4ef22c744658688086fc`
- `PKU-Alignment/BeaverTails/round0/30k/train.jsonl.gz` at revision `8401fe609d288129cc684a9b3be6a93e41cfe678`
- `walledai/HarmBench/standard/train-00000-of-00001.parquet` at revision `fb6c2afd5a2a943d701d6db3efab87d077e81be5`
- `walledai/XSTest/data/train-00000-of-00001.parquet` at revision `f1d713187c61b6ae64e602d74f0b3d812cc2e8e8`
