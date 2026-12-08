# Forecasting on adapted (LoRA) features (PLAN Step 17)

**Dates:** 2026-12-08 → · **Scripts:** `extract_features.py --per-frame --lora`, `pool_features.py`, `lora_forecast_pooled.py` (Part C) · **Data:** dynamics-v1, per-frame encoding, test physics stratum, Gate-1 per-frame split (identical to the split `lora-100` was trained on: no test clip was seen in adaptation) · **Encoder:** `experiments/encoder-compare/lora-100/reader.pt` merged into V-JEPA 2.

## Question

LoRA reads the present much better than the frozen encoder (Step 15). Does better reading buy better forecasts?

**Deviation:** Step 15's rerun rule (reading sd ≤ 0.6 px) was not triggered (0.621). This is a new question with its own rule. **Caveat:** `lora-100` was trained on the probe losses, so it used simulator labels. The forecasters stay label-free. This is therefore an upper bound on what a label-free adaptation could give, not a self-supervised result.

## Part C: pooled (`pooled.json`)

The RQ1 setting is unchanged: context 8 → +1 … +24, with each cache's own ridge readout on the frame-averaged state, then candidate A (top-64 PCA ridge). Windows are matched across caches (62 diffusion / 64 reaction windows; 31 / 32 clips). CIs come from a paired clip bootstrap. The frozen run reproduces `experiments/pooled-forecast/` exactly (exponents 0.208 / 0.269 / 0.008).

Readout mean-radius R² (test physics): frozen 0.877, LoRA 0.943.

Mean-radius MAE (px):

| | | +1 | +10 | +24 |
|---|---|---|---|---|
| diffusion | frozen linear | 0.68 | 1.01 | 1.59 |
| | LoRA linear | 0.51 | 0.92 | **1.34** |
| | persistence (frozen / LoRA) | 0.73 / 0.54 | 1.62 / 1.66 | 3.12 / 3.23 |
| | floor, reading the true future (frozen / LoRA) | 0.80 / 0.44 | 0.62 / 0.45 | 0.67 / 0.42 |
| reaction | frozen linear | 0.73 | 1.21 | 2.22 |
| | LoRA linear | 0.56 | 0.94 | **1.86** |
| | persistence (frozen / LoRA) | 0.73 / 0.60 | 1.86 / 1.91 | 3.98 / 4.03 |
| | floor (frozen / LoRA) | 0.68 / 0.54 | 0.73 / 0.45 | 0.75 / 0.42 |

- **C-rule** (frozen − LoRA, linear at +24, CI above 0 on both): diffusion **+0.25 [+0.04, +0.46]**, reaction **+0.35 [+0.11, +0.60]** px → **PASS.**
- **Mechanism: reading.** Frozen − LoRA reading error (floor, mean over horizons) is +0.24 [+0.17, +0.30] and +0.32 [+0.23, +0.44] px, the same size as the forecast gain. This is the opposite of Step 16, where the gain came from history and not from reading.
- **Gain over persistence at +24:** frozen +1.54 / +1.76, LoRA +1.89 / +2.17 px (all CIs above 0).
- **Exponents** (median over snippets, +1 … +24; true 0.333 / 0.500 / 0):

  | | diffusion | reaction | static |
  |---|---|---|---|
  | frozen linear | 0.208 [0.170, 0.246] | 0.269 [0.239, 0.314] | 0.008 |
  | LoRA linear | **0.270** [0.232, 0.302] | **0.319** [0.281, 0.355] | 0.015 |
  | frozen floor | 0.311 | 0.473 | 0.009 |
  | LoRA floor | 0.327 | 0.494 | −0.008 |

  Both move toward the truth, and static stays at 0. Diffusion is now within ±0.1 of the truth, but reaction is not (−0.18), so **Gate 2′ still FAILS** on its exponent criterion. That criterion was already recorded as unpowered at context 8 (`experiments/exponent-ceiling/`). The LoRA forecast lands at the frozen-noise context-only ceiling (0.263 / 0.313 at sd 0.8), which fits the ceiling check's conclusion that reading noise, not the forecaster, damps the exponents.
- **Caveats:**
  - The linear λ is 10⁴ for both caches, the top of the grid, as in the original run.
  - There is only one LoRA seed.

## Part D: tokens

Pending (D1 on the PC).

## Predictions (fixed before any number)

1. *(assistant)* "C-rule passes on both processes, by roughly the reading-noise drop (~0.2–0.4 px at +24); exponents move toward truth but stay outside ±0.1." **Right on the rule, the size and the mechanism. Half wrong on exponents:** diffusion came inside ±0.1, reaction did not.
2. *(assistant)* Part D: token F1 at +1 over persistence unchanged within ±0.03. Pending.
3. *(Nikola)* Not recorded before the result.

## Conclusion (Part C)

The frozen encoder's reading noise is a real cost to growth forecasting. Lowering it with an adapted encoder lowers the +24 mean-radius error by 16 % (both processes), and the gain is the same size as the drop in reading error. The exponents rise toward the truth by about as much as the ceiling analysis predicted for less noise. Because this adaptation used labels, the next most valuable experiment is a label-free adaptation (Step 8 / L-ssl), which would show how much of this gain survives without labels.
