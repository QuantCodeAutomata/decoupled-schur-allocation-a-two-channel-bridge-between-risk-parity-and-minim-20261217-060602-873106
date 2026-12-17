# Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance

Replication of Petar Knežević and Petra Posedel Šimović, *Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance* (the paper gives no code or data link).

The paper's recursion (Algorithm 1) propagates a Schur-complement covariance (parameter `g`) and a residualized target (parameter `h`) separately. It recovers tree-matched HRP at `g = h = 0` and unconstrained minimum variance at `g = h = 1`.
The repository implements the recursion, its numerical verification (Appendix B), the two-asset analysis (Sec. 4.1), the comparison with the augmented formulation (Sec. 4.2), the leverage/conditioning simulation (Sec. 4.3) and the seven-universe empirical study (Sec. 5.2-5.5).

## Layout

- `src/` – library modules: `schur.py` (Algorithm 1, ordering, split trees, tree-matched HRP), `two_asset.py` (closed forms of Props. 3.6-3.7), `augmented.py` (augmented-covariance recursion), `verification.py` (Appendix B checks), `empirical.py` (rolling-window pipeline), `evaluation.py` (volatility, Newey-West tests, drawdown, caps, turnover), `config.py` (all parameters).
- `data/` – `data_loader.py` (QuantX Dataloader, bars cached under the system temp directory), `generate_synthetic.py` (random covariances and the balanced 8+8 generator).
- `exp/` – one script per experiment (`exp1` … `exp7`).
- `tests/` – pytest suite.
- `results/` – aggregate tables (`.csv`, `.json`), one static figure and `RESULTS.md` (comparison with the paper, deviations).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (needed by exp5-exp7 only)
```

## Run

```bash
python -m pytest -m "not market_data"   # unit tests, no network
python -m pytest                        # also runs the live-data test (needs the keys)
python -m exp.exp1   # Algorithm 1 verification (Appendix B)
python -m exp.exp2   # two-asset singularities (Sec. 4.1)
python -m exp.exp3   # separated vs augmented formulation (Sec. 4.2, Table 1)
python -m exp.exp4   # leverage vs conditioning Monte Carlo (Sec. 4.3, Table 2)
python -m exp.exp5   # data pipeline, Table 3, budget diagnostics (Sec. 5.1-5.2)
python -m exp.exp6   # volatility comparison, Tables 4-5, tests (Sec. 5.3)
python -m exp.exp7   # return/drawdown, leverage caps, turnover (Sec. 5.4-5.5, Tables 6-7)
bash reproduce.sh    # tests and all experiments
```

All experiments run in the paper's full configuration (all seven universes, 980 estimation windows, 200 draws); nothing is reduced. Experiments 5-7 download 2009-12-31 to 2025-12-30 daily bars for 74 tickers on the first run and reuse the cache afterwards. Experiments 6 and 7 reuse the rolling-window allocations computed by the shared pipeline in `src/empirical.py`.
Comparison of every reported number with the paper is in `results/RESULTS.md`.
