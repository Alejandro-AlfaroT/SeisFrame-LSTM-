**Acceptance check: sfp1000b_case_0699_o0001 / c1_peer22**

test building, earthquake Kobe Japan, 1080 hinges, 7001 clock rows. Model gru_seed1_e500_wd03_story025 / best.pt (epoch 498). Built by the program in a worker process in 13 s (project sfp1000b_case_0699_o0001__20261129_231305). Result: **PASSED**.

| Rule | Result |
|---|---|
| R1 graph arrays identical (spring inputs to 1e-4 standardised; three noise inputs at rounding level) | pass |
| R2 motion, folded motion and peak accelerations identical | pass |
| R3 prediction to 1e-5 with the three noise inputs as stored | pass |

| Output | Largest value | Difference, noise inputs as stored | Difference, as rebuilt | As rebuilt over largest |
|---|---|---|---|---|
| moment_ratio | 1.079 | 1.4e-06 | 0.0053 | 0.49 % |
| plastic | 1.425 | 4.8e-06 | 0.0055 | 0.39 % |
| floor_drift | 1.479 | 0 | 0 | 0.00 % |

| Noise input | Largest raw / largest mode share | Largest standardised, stored | Largest standardised, rebuilt |
|---|---|---|---|
| mode_3_share_x_over_my | 1.1e-07 | 3.47 | 0.111 |
| mode_3_share_y_over_my | 4.6e-08 | 1.84 | 0.853 |
| mode_9_share_x_over_my | 0.0e+00 | 0 | 0 |

Units: moment ratio M / My; plastic rotation in 0.01 rad; floor drift in percent of floor elevation.
