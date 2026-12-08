# Causal long-context check (PLAN Step 16)

**Dates:** 2026-12-03 → 2026-12-07 · **Scripts:** `extract_features.py --causal 64`, `train_probes.py --from-latent 31`, `train_predictor.py --from-latent 31`, `eval_forecasts.py`, `causal_long_report.py` (Part A), `causal_long_forecast.py` (Part B), `causal_long_pooled.py` (prediction 3) · **Data:** dynamics-v1, latent frames 31–49 of every clip, test physics stratum · **Compute:** 2× RTX 3090 (extraction ~17 h).

## Question

The whole-window cache gave the project's best numbers, but its context latents had seen the future (`experiments/leak-check/`). Does a **long, past-only** context (64 frames, V-JEPA 2's pretraining length) help reading or forecasting, once the future is removed?

## Method

- **causal-64:** latent t is the last tubelet's 256 tokens of one frozen V-JEPA 2 pass over frames 2t−62 … 2t+1. Nothing after frame 2t+1 is in view (tested bit-identical). Covers latents 31–49.
- **Controls, same clips, split and frames:** per-frame (2-frame window) and the leaky whole-window cache (reference only).
- Probes, predictors and the pooled readout are retrained per cache on these frames. CIs: paired clip bootstrap, 2000 draws, seed 0.

## Part A: reading (`reading.json`)

158 test physics clips.

| | count R² | mean radius R² | area R² | F1 |
|---|---|---|---|---|
| per-frame | 0.802 | 0.870 | 0.933 | 0.869 |
| causal-64 | 0.825 | 0.853 | 0.906 | 0.872 |
| leaky | 0.838 | 0.858 | 0.908 | 0.876 |

- **A-rule** (count R² causal − per-frame, CI above 0): **+0.023 [−0.016, +0.075] → FAIL.**
- Long context costs size reading: area R² −0.027 [−0.035, −0.017], radius −0.017 [−0.038, +0.001], reading sd +0.10 px [+0.03, +0.18].
- Leaky − causal-64 on count: +0.013 [−0.001, +0.029]. Gap to leaky closed: 0.64 [−2.39, 1.77], uninformative.

## Part B: forecasting (`forecast.json`, `forecast-*/metrics.json`)

Predictor-v1 architecture, retrained per cache, context 31–38 → +1 … +10. Detection F1 at +1, model − context mean:

| | clips | causal-64 | per-frame | causal-64 − per-frame |
|---|---|---|---|---|
| diffusion | 31 | +0.291 [+0.234, +0.349] | +0.298 [+0.235, +0.360] | −0.007 [−0.049, +0.034] |
| reaction | 32 | +0.279 [+0.203, +0.358] | +0.349 [+0.281, +0.419] | **−0.071 [−0.122, −0.017]** |

- **B-rule → FAIL** on both processes. Both forecasters beat the context mean, which is weak at +1 (it blurs positions). Against persistence the margin is small: F1 at +1, model / persistence, causal-64 0.64 / 0.56 (diffusion) and 0.59 / 0.56 (reaction); per-frame 0.66 / 0.60 and 0.65 / 0.58.
- **Drift split** (causal-64 gain, slow / fast half): diffusion +0.273 / +0.311, reaction +0.326 / +0.241, CIs overlapping. No sign that long context helps by carrying drift.
- **Size at +5** (distance gain over context mean): diffusion −1.14 px (causal-64) vs −1.21 (per-frame); reaction −4.22 vs −2.09. Both worse than persistence on every process: Gate 2 FAIL for both.
- **Exponent (median over snippets, true diffusion 0.333, reaction 0.500):** causal-64 +0.089 / −0.629, per-frame −0.241 / −0.360. Both outside ±0.1.

## Prediction 3: pooled linear forecaster (`pooled.json`)

Each cache pooled from latent 31 (`pool_features.py --from-latent 31`, token mean), its own ridge readout (test physics radius R² causal-64 0.849, per-frame 0.827), then candidate A (top-64 PCA ridge, 8 context frames → +1 … +10). Mean-radius MAE (px) at +10:

| | persistence | context mean | linear | floor (reading the true future) |
|---|---|---|---|---|
| diffusion, causal-64 | 1.02 | 1.24 | **0.66** | 0.55 |
| diffusion, per-frame | 0.98 | 1.37 | 0.83 | 0.59 |
| reaction, causal-64 | 1.62 | 1.93 | **1.30** | 1.04 |
| reaction, per-frame | 1.86 | 2.21 | 1.86 | 0.98 |

- **Linear gain over persistence at +10:** causal-64 +0.36 [+0.05, +0.67] px (diffusion), +0.32 [+0.04, +0.59] (reaction); per-frame +0.14 [−0.17, +0.44] and −0.00 [−0.37, +0.34]. Only causal-64 beats persistence.
- **Per-frame − causal-64, linear at +10:** diffusion +0.17 [−0.08, +0.43], reaction **+0.56 [+0.29, +0.84]** px.
- **Reading error (floor), per-frame − causal-64:** +0.02 [−0.08, +0.12] and −0.09 [−0.25, +0.06]. The gain is **not** lower reading noise.
- Caveats: lambda is picked at +10, so the linear forecast is worse than persistence at +1 (e.g. 0.78 vs 0.57 px, diffusion causal-64). Every snippet starts at latent 31, and at t = 31 causal-64's window reaches back to frame 0, so its context spans the clip's whole history (per-frame's: frames 62–77 only). The likeliest reading is that a longer past gives a better growth-rate estimate, which a linear extrapolation of the pooled state can use; this is history length, not better token reading. Exponents not computed here.

## Side check: history or the encoder's view? (`history.json`, `scripts/history_length_check.py`, 2026-12-08, report only)

Per-frame pooled state, each clip's two windows stitched to 50 latents, the same forecast frames 39–48, longer contexts, one readout, candidate A refit per context. Mean-radius MAE at +10 (px), gain over context 8 with paired clip CIs:

| context (latents) | 8 | 16 | 24 | 32 | 39 (from frame 0) | causal-64, context 8 |
|---|---|---|---|---|---|---|
| diffusion | 0.94 | 0.85 | 0.76 (+0.17 [+0.03, +0.32]) | 0.75 | **0.69** (+0.24 [−0.06, +0.54]) | 0.66 |
| reaction | 1.99 | 1.87 | 1.71 (+0.27 [+0.01, +0.50]) | **1.60** (+0.39 [+0.10, +0.64]) | 1.62 (+0.36 [+0.03, +0.64]) | 1.30 |

On diffusion a long per-frame history reaches causal-64's error: the gain is the history. On reaction it closes about half the gap (1.99 → 1.60 against 1.30): the encoder's long view adds to the history there. Caveat: the causal-64 number is from its own cache and readout, so that last comparison is not paired; the per-frame context-8 number here (0.94 / 1.99) differs from Step 16's (0.83 / 1.86) because the readout is fit on all 50 stitched frames.

## Predictions (fixed before any number)

1. *(assistant)* Part A count lands in 0.74–0.78 with CI above per-frame: **wrong.** Per-frame itself reads 0.80 on these late frames, and the CI crosses 0.
2. *(assistant)* Part B fails: **right.**
3. *(assistant)* Pooled linear: small gain over per-frame at +10, through lower reading noise: **right on the gain** (resolved on reaction, +0.56 px; unresolved on diffusion, +0.17), **wrong on the mechanism** (reading error is not lower).
4. *(Nikola)* causal-64 marginally better than per-frame: **right in direction on count reading (unresolved), wrong on size reading and on forecasting** (equal on diffusion, worse on reaction).

## Conclusion

Outcome "A fails": a long past-only context does not measurably help the frozen encoder read particles, and it does not help forecasting. The whole-window cache's advantage came from the future in view, not from the context length. The look-ahead section of the thesis has its cleanest evidence here.

One positive, at the pooled level only: a linear forecast of the frame-averaged state beats persistence on mean radius at +10 with causal-64 and not with per-frame, and beats per-frame significantly on reaction. Long past context helps forecasting **size trends**, not particles, and not through reading. If this is followed up, the test is whether the pooled per-frame state given an equally long history (e.g. 32 context frames) closes the gap: if so, the gain is history length, not the encoder's 64-frame view.
