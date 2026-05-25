# Final evaluation

- model: `model.zip`
- env config: `config.yaml`
- scenarios: 31

Each row compares the **nominal** zero-residual controller with the **residual** policy on identical seeds.

## Accuracy

### generalisation

| scenario | pos mean nom (cm) | pos mean res (cm) | pos p95 nom (cm) | pos p95 res (cm) | pos max nom (cm) | pos max res (cm) | rot mean nom (deg) | rot mean res (deg) | rot p95 nom (deg) | rot p95 res (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circle/trained | 3.13 | 0.409 | 4.49 | 0.578 | 4.54 | 0.6 | 4.31 | 1.44 | 6.13 | 2.18 |
| circle/radius_x0.70 | 2.16 | 0.32 | 3 | 0.443 | 3.05 | 0.46 | 3.05 | 1.45 | 4.14 | 2.13 |
| circle/radius_x0.85 | 2.64 | 0.361 | 3.73 | 0.507 | 3.78 | 0.525 | 3.68 | 1.47 | 5.1 | 2.24 |
| circle/radius_x1.15 | 3.63 | 0.463 | 5.3 | 0.656 | 5.34 | 0.687 | 4.94 | 1.34 | 7.25 | 2.14 |
| circle/radius_x1.30 | 4.16 | 0.519 | 6.15 | 0.741 | 6.23 | 0.783 | 5.58 | 1.3 | 8.5 | 2.13 |
| circle/period_x0.75 | 3.96 | 0.531 | 5.54 | 0.785 | 5.73 | 0.811 | 5.85 | 1.23 | 8.34 | 1.92 |
| circle/period_x0.90 | 3.37 | 0.423 | 4.87 | 0.638 | 4.96 | 0.672 | 4.64 | 1.25 | 6.81 | 2.1 |
| circle/period_x1.10 | 3.02 | 0.382 | 4.17 | 0.528 | 4.2 | 0.542 | 3.92 | 1.53 | 5.57 | 2.24 |
| circle/period_x1.25 | 2.63 | 0.334 | 3.74 | 0.479 | 3.77 | 0.491 | 3.35 | 1.54 | 4.87 | 2.24 |
| circle/plane_xy | 3.67 | 0.408 | 5.59 | 0.797 | 5.75 | 0.804 | 3.38 | 2.88 | 6.16 | 4.41 |
| circle/plane_xz | 4.19 | 0.439 | 6.98 | 0.71 | 7.23 | 0.73 | 2.12 | 2.07 | 5.22 | 3.01 |
| figure_eight/trained | 4.3 | 0.472 | 6.52 | 0.87 | 6.82 | 0.923 | 5.97 | 1.58 | 8.96 | 2.46 |
| figure_eight/radius_x0.70 | 2.99 | 0.356 | 4.51 | 0.63 | 4.74 | 0.664 | 4.15 | 1.48 | 6.26 | 2.37 |
| figure_eight/radius_x0.85 | 3.64 | 0.404 | 5.52 | 0.732 | 5.77 | 0.795 | 5.06 | 1.45 | 7.64 | 2.18 |
| figure_eight/radius_x1.15 | 4.96 | 0.579 | 7.57 | 1.1 | 7.9 | 1.22 | 6.88 | 1.9 | 10.4 | 3.85 |
| figure_eight/radius_x1.30 | 5.62 | 0.693 | 8.62 | 1.27 | 9 | 1.52 | 7.8 | 2.17 | 11.7 | 4.63 |
| figure_eight/period_x0.75 | 5.34 | 0.774 | 7.75 | 1.39 | 7.92 | 1.55 | 8.1 | 3.09 | 11.4 | 5.66 |
| figure_eight/period_x0.90 | 4.85 | 0.544 | 7.11 | 1.04 | 7.19 | 1.08 | 6.81 | 1.87 | 9.85 | 3.52 |
| figure_eight/period_x1.10 | 4.06 | 0.448 | 6.21 | 0.779 | 6.48 | 0.819 | 5.47 | 1.54 | 8.19 | 2.31 |
| figure_eight/period_x1.25 | 3.6 | 0.399 | 5.78 | 0.672 | 6.01 | 0.738 | 4.69 | 1.51 | 7.17 | 2.61 |
| figure_eight/plane_xy | 4.73 | 0.873 | 7.27 | 2.18 | 7.82 | 2.33 | 5.92 | 2.44 | 9.69 | 4.12 |
| figure_eight/plane_xz | 4.19 | 0.58 | 7.61 | 0.903 | 8.02 | 1.04 | 5.24 | 1.84 | 9.84 | 3.83 |
| circle/randomised | 3.17 | 0.458 | 4.41 | 0.705 | 7.22 | 1.14 | 4.49 | 1.74 | 6.08 | 2.59 |
| figure_eight/randomised | 4.46 | 0.598 | 6.78 | 1.09 | 10 | 1.57 | 6.22 | 1.95 | 9.48 | 3.66 |

### delay

| delay (steps) | pos mean nom (cm) | pos mean res (cm) | pos p95 nom (cm) | pos p95 res (cm) | pos max nom (cm) | pos max res (cm) | rot mean nom (deg) | rot mean res (deg) | rot p95 nom (deg) | rot p95 res (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4.3 | 0.472 | 6.52 | 0.87 | 6.82 | 0.923 | 5.97 | 1.58 | 8.96 | 2.46 |
| 1 | 4.3 | 0.476 | 6.54 | 0.877 | 6.81 | 0.97 | 5.97 | 1.59 | 8.99 | 2.46 |
| 2 | 4.31 | 0.488 | 6.54 | 0.9 | 6.8 | 1.3 | 5.97 | 1.61 | 9.01 | 2.46 |
| 3 | 4.32 | 0.517 | 6.54 | 0.91 | 6.79 | 1.64 | 5.97 | 1.7 | 8.97 | 2.96 |

### rotation

| scenario | pos mean nom (cm) | pos mean res (cm) | pos p95 nom (cm) | pos p95 res (cm) | pos max nom (cm) | pos max res (cm) | rot mean nom (deg) | rot mean res (deg) | rot p95 nom (deg) | rot p95 res (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation_z | 1.65 | 0.372 | 2.69 | 0.548 | 2.78 | 0.557 | 4.93 | 2.25 | 8.08 | 2.91 |

### se3

| scenario | pos mean nom (cm) | pos mean res (cm) | pos p95 nom (cm) | pos p95 res (cm) | pos max nom (cm) | pos max res (cm) | rot mean nom (deg) | rot mean res (deg) | rot p95 nom (deg) | rot p95 res (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| se3_combined | 2.96 | 0.398 | 3.77 | 0.624 | 3.81 | 0.631 | 5.6 | 1.91 | 9.58 | 2.75 |

### unreachable

| scenario | pos mean nom (cm) | pos mean res (cm) | pos p95 nom (cm) | pos p95 res (cm) | pos max nom (cm) | pos max res (cm) | rot mean nom (deg) | rot mean res (deg) | rot p95 nom (deg) | rot p95 res (deg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unreachable_recover | 15.8 | 14.9 | 25.5 | 27.8 | 26 | 28.8 | 10.1 | 15.7 | 28 | 25.4 |

## Smoothness & effort (residual policy)

*act-box sat* = residual action at its ±1 box (the policy's authority limit, the binding constraint). *motor clip* = applied joint torque at the actuator force limit; it stays ≈0 because the residual wrench maps through the Jacobian to modest joint torques, so the motors are never the bottleneck.

### generalisation

| scenario | mean |Δa| | p95 |Δa| | mean |Δτ| (Nm) | p95 |Δτ| (Nm) | mean ‖q̈‖ (rad/s²) | p95 ‖q̈‖ (rad/s²) | ‖τ‖ (Nm) | act-box sat (%) | motor clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| circle/trained | 0.00928 | 0.00872 | 0.0655 | 0.0831 | 0.273 | 0.279 | 24.2 | 0 | 0 |
| circle/radius_x0.70 | 0.00841 | 0.0104 | 0.0447 | 0.0538 | 0.198 | 0.191 | 22.8 | 0 | 0 |
| circle/radius_x0.85 | 0.00899 | 0.00813 | 0.0554 | 0.0674 | 0.235 | 0.23 | 23.5 | 0 | 0 |
| circle/radius_x1.15 | 0.00993 | 0.0106 | 0.0759 | 0.0972 | 0.31 | 0.34 | 24.9 | 0 | 0 |
| circle/radius_x1.30 | 0.0106 | 0.0133 | 0.0848 | 0.115 | 0.35 | 0.392 | 25.7 | 0 | 0 |
| circle/period_x0.75 | 0.0138 | 0.0202 | 0.0836 | 0.128 | 0.481 | 0.634 | 24.3 | 0 | 0 |
| circle/period_x0.90 | 0.0104 | 0.0121 | 0.0715 | 0.0929 | 0.329 | 0.368 | 24.5 | 0 | 0 |
| circle/period_x1.10 | 0.00847 | 0.00739 | 0.0616 | 0.0736 | 0.23 | 0.224 | 23.8 | 0 | 0 |
| circle/period_x1.25 | 0.00785 | 0.00716 | 0.0529 | 0.0632 | 0.185 | 0.18 | 23.7 | 0 | 0 |
| circle/plane_xy | 0.0117 | 0.0108 | 0.118 | 0.155 | 0.289 | 0.439 | 27.6 | 0 | 0 |
| circle/plane_xz | 0.0112 | 0.0131 | 0.109 | 0.155 | 0.291 | 0.345 | 28 | 0 | 0 |
| figure_eight/trained | 0.0257 | 0.0509 | 0.0716 | 0.12 | 0.814 | 1.15 | 20.8 | 0 | 0 |
| figure_eight/radius_x0.70 | 0.018 | 0.0267 | 0.0549 | 0.0816 | 0.561 | 0.71 | 20.6 | 0 | 0 |
| figure_eight/radius_x0.85 | 0.0211 | 0.0346 | 0.0603 | 0.0989 | 0.685 | 0.914 | 20.7 | 0 | 0 |
| figure_eight/radius_x1.15 | 0.03 | 0.0569 | 0.0831 | 0.16 | 0.951 | 1.39 | 20.9 | 0.333 | 0 |
| figure_eight/radius_x1.30 | 0.035 | 0.083 | 0.0975 | 0.22 | 1.11 | 1.61 | 21.1 | 0.333 | 0 |
| figure_eight/period_x0.75 | 0.0595 | 0.137 | 0.153 | 0.349 | 1.6 | 2.81 | 21.4 | 0.333 | 0 |
| figure_eight/period_x0.90 | 0.0338 | 0.0751 | 0.0919 | 0.207 | 1.04 | 1.59 | 20.9 | 0.167 | 0 |
| figure_eight/period_x1.10 | 0.0192 | 0.0302 | 0.0604 | 0.0943 | 0.652 | 0.869 | 20.8 | 0 | 0 |
| figure_eight/period_x1.25 | 0.0148 | 0.0191 | 0.0514 | 0.0747 | 0.508 | 0.665 | 21 | 0 | 0 |
| figure_eight/plane_xy | 0.0317 | 0.0606 | 0.14 | 0.274 | 0.922 | 1.4 | 20.4 | 0.5 | 0 |
| figure_eight/plane_xz | 0.03 | 0.0789 | 0.126 | 0.26 | 0.861 | 1.3 | 20 | 0 | 0 |
| circle/randomised | 0.0115 | 0.0114 | 0.055 | 0.0694 | 0.297 | 0.376 | 21.8 | 0 | 0 |
| figure_eight/randomised | 0.0289 | 0.0621 | 0.0882 | 0.185 | 0.868 | 1.37 | 22 | 0.0583 | 0 |

### delay

| delay (steps) | mean |Δa| | p95 |Δa| | mean |Δτ| (Nm) | p95 |Δτ| (Nm) | mean ‖q̈‖ (rad/s²) | p95 ‖q̈‖ (rad/s²) | ‖τ‖ (Nm) | act-box sat (%) | motor clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0257 | 0.0509 | 0.0716 | 0.12 | 0.814 | 1.15 | 20.8 | 0 | 0 |
| 1 | 0.0281 | 0.0598 | 0.0873 | 0.152 | 0.851 | 1.22 | 20.8 | 0 | 0 |
| 2 | 0.0299 | 0.062 | 0.0936 | 0.15 | 0.91 | 1.3 | 20.8 | 0 | 0 |
| 3 | 0.185 | 0.454 | 0.54 | 1.58 | 2.99 | 7.79 | 20.9 | 0.167 | 0 |

### rotation

| scenario | mean |Δa| | p95 |Δa| | mean |Δτ| (Nm) | p95 |Δτ| (Nm) | mean ‖q̈‖ (rad/s²) | p95 ‖q̈‖ (rad/s²) | ‖τ‖ (Nm) | act-box sat (%) | motor clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotation_z | 0.0111 | 0.00775 | 0.0332 | 0.0436 | 0.329 | 0.423 | 21 | 0 | 0 |

### se3

| scenario | mean |Δa| | p95 |Δa| | mean |Δτ| (Nm) | p95 |Δτ| (Nm) | mean ‖q̈‖ (rad/s²) | p95 ‖q̈‖ (rad/s²) | ‖τ‖ (Nm) | act-box sat (%) | motor clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| se3_combined | 0.0113 | 0.0122 | 0.0717 | 0.0939 | 0.366 | 0.503 | 24.1 | 0 | 0 |

### unreachable

| scenario | mean |Δa| | p95 |Δa| | mean |Δτ| (Nm) | p95 |Δτ| (Nm) | mean ‖q̈‖ (rad/s²) | p95 ‖q̈‖ (rad/s²) | ‖τ‖ (Nm) | act-box sat (%) | motor clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unreachable_recover | 0.0981 | 0.368 | 0.351 | 1.11 | 2.07 | 5.89 | 43.4 | 31.3 | 0 |

## Unreachable: clipping & torque

### unreachable: actuator clipping & torque (nominal vs residual)

| scenario | act-box sat res (%) | motor clip nom (%) | motor clip res (%) | ‖τ‖ nom (Nm) | ‖τ‖ res (Nm) |
| --- | --- | --- | --- | --- | --- |
| unreachable_recover | 31.3 | 0 | 0 | 42.2 | 43.4 |

## Per-group summaries

![bars__generalisation.png](plots/bars__generalisation.png)

![delay_sweep.png](plots/delay_sweep.png)

## Detailed scenarios

### generalisation / circle/trained

![xyz__generalisation__circle_trained.png](plots/xyz__generalisation__circle_trained.png)
![poserr__generalisation__circle_trained.png](plots/poserr__generalisation__circle_trained.png)

### generalisation / figure_eight/trained

![xyz__generalisation__figure_eight_trained.png](plots/xyz__generalisation__figure_eight_trained.png)
![poserr__generalisation__figure_eight_trained.png](plots/poserr__generalisation__figure_eight_trained.png)

### generalisation / circle/randomised

![xyz__generalisation__circle_randomised.png](plots/xyz__generalisation__circle_randomised.png)
![poserr__generalisation__circle_randomised.png](plots/poserr__generalisation__circle_randomised.png)

### generalisation / figure_eight/randomised

![xyz__generalisation__figure_eight_randomised.png](plots/xyz__generalisation__figure_eight_randomised.png)
![poserr__generalisation__figure_eight_randomised.png](plots/poserr__generalisation__figure_eight_randomised.png)

### delay / figure_eight/delay00

![xyz__delay__figure_eight_delay00.png](plots/xyz__delay__figure_eight_delay00.png)
![poserr__delay__figure_eight_delay00.png](plots/poserr__delay__figure_eight_delay00.png)

### delay / figure_eight/delay03

![xyz__delay__figure_eight_delay03.png](plots/xyz__delay__figure_eight_delay03.png)
![poserr__delay__figure_eight_delay03.png](plots/poserr__delay__figure_eight_delay03.png)

### rotation / rotation_z

![xyz__rotation_z.png](plots/xyz__rotation_z.png)
![poserr__rotation_z.png](plots/poserr__rotation_z.png)

### se3 / se3_combined

![xyz__se3_combined.png](plots/xyz__se3_combined.png)
![poserr__se3_combined.png](plots/poserr__se3_combined.png)

### unreachable / unreachable_recover

![xyz__unreachable_recover.png](plots/xyz__unreachable_recover.png)
