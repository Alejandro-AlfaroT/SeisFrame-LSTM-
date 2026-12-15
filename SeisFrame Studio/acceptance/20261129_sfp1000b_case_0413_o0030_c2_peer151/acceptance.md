**Acceptance check: sfp1000b_case_0413_o0030 / c2_peer151**

train building, earthquake Spitak Armenia, 1024 hinges, 1002 clock rows. Model gru_seed1_e500_wd03_story025 / best.pt (epoch 498). Built by the program in a worker process in 13 s (project sfp1000b_case_0413_o0030__20261129_230508). Result: **PASSED**.

| Rule | Result |
|---|---|
| R1 graph arrays identical (spring inputs to 1e-4 standardised; three noise inputs at rounding level) | pass |
| R2 motion, folded motion and peak accelerations identical | pass |
| R3 prediction to 1e-5 with the three noise inputs as stored | pass |

| Output | Largest value | Difference, noise inputs as stored | Difference, as rebuilt | As rebuilt over largest |
|---|---|---|---|---|
| moment_ratio | 1.066 | 6.9e-07 | 0.0018 | 0.17 % |
| plastic | 0.611 | 5.7e-07 | 0.0012 | 0.20 % |
| floor_drift | 0.8689 | 0 | 0 | 0.00 % |

| Noise input | Largest raw / largest mode share | Largest standardised, stored | Largest standardised, rebuilt |
|---|---|---|---|
| mode_3_share_x_over_my | 1.9e-08 | 0.566 | 0.052 |
| mode_3_share_y_over_my | 6.1e-08 | 2.3 | 0.853 |
| mode_9_share_x_over_my | 0.0e+00 | 0 | 0 |

Units: moment ratio M / My; plastic rotation in 0.01 rad; floor drift in percent of floor elevation.
