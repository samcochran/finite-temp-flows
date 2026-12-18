## Table I: N = 2

| lambda_eff | model | F / omega | (F - F_exact) / omega | Var(F_loc) / omega^2 | min det J (samples) | min det J (search) | folded samples | updates | s / update |
|---|---|---|---|---|---|---|---|---|---|
| 6 | residual | 5.313 +- 0.001 | +0.230 +- 0.001 | 0.324 | +7.64e-04 | +1.93e-04 | 0 | 2800 | 0.59 |
| 6 | residual + Gamma | 5.309 +- 0.001 | +0.226 +- 0.001 | 0.258 | +6.74e-01 | +6.74e-01 | 0 | 2100 | 0.62 |
| 6 | CNF + Gamma | 5.310 +- 0.001 | +0.227 +- 0.001 | 0.385 | +7.01e-01 | +7.01e-01 | 0 | 2000 | 1.36 |
| 10 | residual | 6.991 +- 0.008 | +0.391 +- 0.008 | 36.5 | -7.40e-03 | -9.29e-03 | 135 | 1900 | 0.59 |
| 10 | residual + Gamma | 6.894 +- 0.001 | +0.294 +- 0.001 | 0.25 | +6.51e-01 | +6.51e-01 | 0 | 3000 | 0.62 |
| 10 | CNF + Gamma | 6.890 +- 0.001 | +0.289 +- 0.001 | 0.28 | +6.45e-01 | +6.45e-01 | 0 | 2200 | 1.38 |

## N = 2, further seeds

| lambda_eff | model | seed | F / omega | (F - F_exact) / omega | Var(F_loc) / omega^2 | min det J (samples) | min det J (search) | folded samples | updates | s / update |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | residual | 1 | 5.310 +- 0.001 | +0.227 +- 0.001 | 0.621 | +2.91e-03 | +2.78e-03 | 0 | 2500 | 0.58 |
| 6 | residual | 2 | 5.313 +- 0.001 | +0.230 +- 0.001 | 0.334 | +6.64e-04 | -3.13e-04 | 0 | 2300 | 0.58 |
| 6 | residual + Gamma | 1 | 5.307 +- 0.001 | +0.224 +- 0.001 | 0.254 | +5.40e-01 | +5.40e-01 | 0 | 2100 | 0.62 |
| 6 | residual + Gamma | 2 | 5.307 +- 0.001 | +0.224 +- 0.001 | 0.246 | +5.32e-01 | +5.32e-01 | 0 | 2200 | 0.62 |
| 10 | residual | 1 | 7.004 +- 0.010 | +0.404 +- 0.010 | 33.5 | -1.38e-02 | -2.23e-02 | 208 | 1600 | 0.58 |
| 10 | residual | 2 | 7.006 +- 0.014 | +0.406 +- 0.014 | 103 | -6.00e-03 | -7.62e-03 | 100 | 1900 | 0.59 |
| 10 | residual + Gamma | 1 | 6.894 +- 0.001 | +0.293 +- 0.001 | 0.261 | +6.45e-01 | +6.45e-01 | 0 | 3300 | 0.61 |
| 10 | residual + Gamma | 2 | 6.890 +- 0.001 | +0.290 +- 0.001 | 0.278 | +6.49e-01 | +6.49e-01 | 0 | 2600 | 0.62 |

## N = 2, CNF without the pair map

| lambda_eff | model | F / omega | (F - F_exact) / omega | Var(F_loc) / omega^2 | min det J (samples) | min det J (search) | folded samples | updates | s / update | ODE steps (last 100 updates) |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | CNF | 5.373 +- 0.003 | +0.290 +- 0.003 | 3.69 | +4.52e-02 | +4.52e-02 | 0 | 2300 | 6.87 | 9 |

## Table II: N = 4, after 2000 updates

| lambda_eff | F / omega | Var(F_loc) / omega^2 | min det J (samples) | min det J (search) | folded samples | updates | median F, updates 1500 to 1750 | median F, updates 1750 to 2000 | opposite-spin r / ell (lowest det J) | opposite-spin r / ell (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 13.014 +- 0.006 | 13.5 | +5.83e-03 | -1.02e-01 | 0 | 2000 | 13.013 | 13.017 | 0.40 | 1.13 |
| 6 | 23.467 +- 0.037 | 566 | -5.15e-02 | -2.33e-01 | 1772 | 2000 | 23.584 | 23.445 | 0.71 | 1.90 |
| 10 | 32.498 +- 0.033 | 461 | -6.45e-01 | -2.86e+00 | 2101 | 2000 | 32.799 | 32.535 | 0.36 | 2.08 |
