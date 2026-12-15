**Acceptance check: sfp1000b_case_0707_o0030 / c2_peer105**

validation building, earthquake Tabas Iran, 1526 hinges, 1751 clock rows. Model gru_seed1_e500_wd03_story025 / best.pt (epoch 498). Built by the program in a worker process in 16 s (project sfp1000b_case_0707_o0030__20261129_230531). Result: **PASSED**.

| Rule | Result |
|---|---|
| R1 graph arrays identical (spring inputs to 1e-4 standardised; three noise inputs at rounding level) | pass |
| R2 motion, folded motion and peak accelerations identical | pass |
| R3 prediction to 1e-5 with the three noise inputs as stored | pass |

| Output | Largest value | Difference, noise inputs as stored | Difference, as rebuilt | As rebuilt over largest |
|---|---|---|---|---|
| moment_ratio | 1.067 | 9.5e-07 | 0.00052 | 0.05 % |
| plastic | 2.117 | 1.7e-06 | 0.0016 | 0.07 % |
| floor_drift | 1.741 | 0 | 0 | 0.00 % |

| Noise input | Largest raw / largest mode share | Largest standardised, stored | Largest standardised, rebuilt |
|---|---|---|---|
| mode_3_share_x_over_my | 2.7e-08 | 0.566 | 0.839 |
| mode_3_share_y_over_my | 4.1e-09 | 0.163 | 0.129 |
| mode_9_share_x_over_my | 6.4e-09 | 0.437 | 0.186 |

Units: moment ratio M / My; plastic rotation in 0.01 rad; floor drift in percent of floor elevation.
