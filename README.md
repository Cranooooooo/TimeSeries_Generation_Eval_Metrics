# tsgen_metrics

Reusable **generation-quality metrics for time series**. Given a real set and a
generated set — both arrays shaped `(N, T, C)` = (windows, timesteps, channels) in
the **same value space** — it computes **10 metrics, all lower = better**, with a
single call.

```python
from tsgen_metrics import evaluate
res = evaluate(real, fake)                 # real/fake: float32 (N, T, C)
print(res["metrics"]["fdds"]["value"])
```

CLI:

```bash
python -m tsgen_metrics --real real.npy --fake fake.npy --out scores.json
# or, after `pip install -e .`:
tsgen-metrics --real real.npy --fake fake.npy
```

## Install

```bash
pip install -e .        # deps: numpy, scipy, torch
```

Neural metrics use a GPU if available (CPU works, slower).

## Metrics & provenance

All metrics are **lower = better**. Each result carries a `status` and `reference`
field. There are three tiers:

| metric | what it measures | status | reference |
|---|---|---|---|
| `correlational` | inter-channel cross-correlation difference | **reference-validated** | Diffusion-TS `CrossCorrelLoss` |
| `vds` | per-channel value-distribution shift (RBF-MMD) | **reference-validated** | PaD-TS `VDS_Naive` |
| `fdds` | functional-dependency (pairwise-corr) shift (RBF-MMD) | **reference-validated** | PaD-TS `BMMD_Naive(cross_correlation_distribution)` |
| `mmd` | RBF-MMD over pooled values | own | — |
| `acd` | autocorrelation-curve L2 difference | own | — |
| `skewness_diff` | per-channel skewness gap | own | — |
| `kurtosis_diff` | per-channel kurtosis gap | own | — |
| `context_fid` | Fréchet distance in a temporal-encoder space | **proxy** | DiMTS `context_fid` (TS2Vec) — *not reproduced* |
| `discriminative` | \|0.5 − acc\| of a real/fake classifier | **proxy** | DiMTS/PaD-TS TF GRU — *not reproduced* |
| `predictive` | TSTR one-step-ahead MAE | **proxy** | DiMTS/PaD-TS TF GRU — *not reproduced* |

- **reference-validated**: this code reproduces the published reference on identical
  input — verified by `validate_against_reference.py` (`correlational`/`fdds` match
  exactly; `vds` matches within the reference's 10000-sample stochasticity).
- **own**: a self-contained implementation; no single canonical published reference.
- **proxy**: a trained network. These are **stochastic** (the same code run twice
  gives slightly different numbers) and are **not faithful** to the official TS2Vec /
  TF-GRU implementations (different encoder / framework / hyper-parameters). Use them
  for *ranking within this codebase only*. **For official Context-FID / Discriminative
  / Predictive numbers, run the DiMTS / PaD-TS reference directly** (e.g. their
  `run_eval.py`) and use those values; do not expect tsgen's proxies to match.

## Validate against the published references

```bash
python validate_against_reference.py --real real.npy --fake fake.npy \
    --diffts-dir /path/to/Diffusion-TS \
    --padts-dir  /path/to/PaD-TS
```

This recomputes `correlational` (Diffusion-TS `CrossCorrelLoss`), `vds` and `fdds`
(PaD-TS `MMD.py`) with the original code on the same data and prints the relative
difference. Only the deterministic metrics are validated (the neural ones cannot be,
by construction — see above).

## API

`evaluate(real, fake, *, subsample=2000, seed=0, n_seeds=3, epochs=40, device=None,
feature_names=None, include_neural=True, verbose=False) -> dict`

- `subsample`: equal per-side window count (`None` = all, capped at `min(N_real, N_fake)`).
- `n_seeds`: statistical metrics are averaged over this many independent subsamples
  (`value` = mean, `std` reported). Neural metrics use `seed` only.
- `include_neural=False`: skip the proxy neural metrics (deterministic-only, fast, CPU).

Returns `{"metrics": {<name>: {value, lower_is_better, status, reference, std?, ...}},
"per_channel": {...}, "window", "channels", ...}`.

**Important**: `real` and `fake` must already be in the same normalization. Metrics
compare them directly; if you MinMax one and z-score the other, the numbers are
meaningless.

## Layout

```
tsgen_metrics/
  __init__.py        # evaluate, PROVENANCE
  core.py            # evaluate() orchestration + subsampling
  statistical.py     # correlational, mmd, acd, skewness, kurtosis, vds, fdds
  neural.py          # context_fid, discriminative, predictive (proxies)
  __main__.py        # CLI
validate_against_reference.py
examples/quickstart.py
```

## Provenance of the code itself

`statistical.py` / `neural.py` originated in the `naive_MIA_testing/metrics` engine of
the Model_7 MIA framework. The deterministic metrics were aligned to, and validated
against, the published **Diffusion-TS** (`Utils/cross_correlation.py`) and **PaD-TS**
(`eval_utils/MMD.py`) implementations. The neural metrics are original PyTorch proxies.
