# Who Wrote This? - AI-text detector reliability

**Question:** Does an AI-text detector detect authorship, or only the dataset it was trained on?

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip freeze > requirements.lock.txt   # pin before submitting
```
Data (record version, license, date accessed in `docs/DATA_LOG.md`):
- RAID `train_none.csv` (non-adversarial, 802 MB, MIT) -> `data/raid/` (edit `RAID_FILE` in `src/common.py` if needed)
- Ghostbuster (clone repo) -> `data/ghostbuster-data/` (so texts live at `.../data/{essay,wp,reuter}/{human,gpt,claude}/*.txt`)
- Your fresh sets -> `data/fresh/fresh.csv`, `data/fresh/paraphrased.csv` (see `data/fresh/README.md`)

## Reproduce main results table (one command)
```bash
bash run_all.sh        # audit -> baselines -> distilbert -> shift -> freeze
```
| Step | Script | Week |
|---|---|---|
| Audit + locked grouped split | `src/01_audit.py` | 1 |
| TF-IDF+LR, stylometric+GB | `src/02_baselines.py` | 2 |
| DistilBERT, leave-one-out heatmaps | `src/03_transformer_shift.py` | 3 |
| Frozen test, Ghostbuster, fresh, paraphrased, policy table | `src/04_realworld_freeze.py` | 4 |
| Demo | `streamlit run app/app.py` | 4 |

Rules enforced in code: split grouped by `source_id` (asserted); test reachable only through `open_test()` (logged);
thresholds chosen on validation humans only; every result reports TPR at 1% FPR, not just AUROC.
