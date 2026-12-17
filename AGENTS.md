# Guide for contributors

Replicates Knežević and Posedel Šimović, *Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance* (see README.md).

## Layout
- `src/` flat library modules (`schur.py` Algorithm 1 and tree-matched HRP, `two_asset.py`, `augmented.py`, `verification.py`, `empirical.py`, `evaluation.py`); all parameters live only in `src/config.py`.
- `data/data_loader.py` (QuantX Dataloader, cached under the system temp directory) and `data/generate_synthetic.py` are the only data code.
- `exp/exp1.py` … `exp7.py` experiment scripts; `tests/` pytest files; `results/` aggregate tables, one static figure and `RESULTS.md`.

## Commands
```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"      # offline unit tests
python -m pytest                           # adds the live-data test (needs the keys)
python -m exp.exp1 … python -m exp.exp7    # run from the repository root; exp5-7 use the full paper configuration
bash reproduce.sh                          # tests and all experiments
```
All experiments already run the paper's full configuration; there is no reduced mode.

## Conventions
- Parameters only in `src/config.py`; market data only through `data/`; no sys.path edits.
- API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) only in an uncommitted `.env` (see `.env.example`).
- Do not commit market data or date-indexed series; `results/` holds aggregate tables and `.png` figures only.
- Rerunning an experiment overwrites its files in `results/`; the numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.
