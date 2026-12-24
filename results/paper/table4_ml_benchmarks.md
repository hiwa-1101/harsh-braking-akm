Held-out deviance change relative to the additive model 2c (%); negative = better; 95% driver-bootstrap interval

Definition A

| model | Philadelphia | Atlanta | Memphis |
|---|---|---|---|
| LightGBM, road features only | +7.64 | +7.81 | +11.48 |
| LightGBM with target encoding | -1.18 [-2.82, +0.39] | -1.98 [-3.46, -0.54] | -0.42 [-2.29, +1.36] |
| LightGBM boosted from the additive model | -1.76 [-2.41, -1.13] | -2.59 [-3.66, -1.42] | -1.91 [-3.37, -0.70] |
| LightGBM hybrid, road features only | -0.91 [-1.54, -0.25] | -1.47 [-2.24, -0.84] | -0.86 [-1.39, -0.35] |
| GNN prior inside the additive model (4b) | -0.61 [-0.82, -0.39] | -1.05 [-1.58, -0.57] | -1.52 [-2.31, -0.69] |
| Driver x road interaction (4c v3) | +0.03 [-0.03, +0.08] | +0.04 [-0.01, +0.10] | +0.25 [+0.02, +0.55] |

Definition B

| model | Philadelphia | Atlanta | Memphis |
|---|---|---|---|
| LightGBM, road features only | +5.69 | +6.20 | +9.41 |
| LightGBM with target encoding | -1.45 [-2.90, -0.15] | -2.81 [-4.25, -1.42] | -1.83 [-3.95, +0.09] |
| LightGBM boosted from the additive model | -1.78 [-2.80, -0.90] | -3.09 [-4.29, -1.88] | -2.37 [-3.50, -1.27] |
| LightGBM hybrid, road features only | -0.92 [-1.47, -0.38] | -1.63 [-2.27, -1.06] | -0.97 [-1.50, -0.45] |
| GNN prior inside the additive model (4b) | -0.81 [-1.10, -0.53] | -1.09 [-1.51, -0.69] | -2.07 [-2.99, -1.13] |
| Driver x road interaction (4c v3) | -0.02 [-0.07, +0.03] | +0.01 [+0.00, +0.02] | -0.01 [-0.08, +0.08] |

