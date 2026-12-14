# Phase 4 Spatial Crosstalk & Heterogeneous QEC Report (Live IBM Quantum `ibm_fez`)

## 1. Multi-Region Simultaneous RB & Live 5-Qubit Repetition Code Summary

| Region | Topology & 5Q Chain | SRB Job / File | $\Delta\mathrm{EPC}_a$ / $\Delta\mathrm{EPC}_b$ | Extracted $f_{ZZ}$ (MHz) | RepCode LER ($R=4$, Meas) | Digital-Twin LER ($R=4$, Pred) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Region A: Corner (0,1)** | `deg(1,2) leaf-boundary [0,1,2,3,4]` | `dcg3skism80s73drkh7g` | `-4.91e-05` / `+2.10e-04` | `0.3803 ± 0.0766` | `0.1260 ± 0.0073` | `0.0623` |
| **Region B: Mid Junction (81,82)** | `deg(3,2) bulk heavy-hex [81,82,83,84,85]` | `dcg3uodq9bcs73a8mrng` | `+1.18e-05` / `+5.23e-04` | `0.1733 ± 0.1077` | `0.1899 ± 0.0087` | `0.0939` |
| **Region C: Far Interior (136,143)** | `deg(2,3) clean interior [136,143,144,145,146]` | `dcg40n051mas73dgvrg0` | `+4.92e-04` / `+2.04e-05` | `0.1975 ± 0.0523` | `0.1177 ± 0.0071` | `0.0479` |

- **Pearson correlation ($f_{ZZ}$ vs. Measured $R=4$ Repetition-Code LER):** `-0.502`
- **Pearson correlation (Digital-Twin Predicted LER vs. Measured LER at $R=4$):** `+0.979`

## 2. Multi-Round Phase-Flip Repetition Code Trajectory ($R \in \{1, 2, 3, 4\}$)

| Region | RepCode Job | $R=1$ (Meas / Pred) | $R=2$ (Meas / Pred) | $R=3$ (Meas / Pred) | $R=4$ (Meas / Pred) | Adj. Detector Corr ($R=4$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Region A: Corner (0,1)** | `dcg3t08o52fc7383e4og` | `0.0181` / `0.0061` | `0.0654` / `0.0218` | `0.0874` / `0.0421` | `0.1260` / `0.0623` | `+0.00318` |
| **Region B: Mid Junction (81,82)** | `dcg3v3oo52fc7383e72g` | `0.0308` / `0.0201` | `0.1006` / `0.0438` | `0.1519` / `0.0703` | `0.1899` / `0.0939` | `+0.06402` |
| **Region C: Far Interior (136,143)** | `dcg412tq9bcs73a8mu60` | `0.0137` / `0.0047` | `0.0610` / `0.0191` | `0.1030` / `0.0330` | `0.1177` / `0.0479` | `+0.03117` |

## 3. Homogeneous Corner Extrapolation vs. Heterogeneous Multi-Region Surface Code ($60{,}000$ shots/point)

| Surface Code Model | LER ($d=3$) | LER ($d=5$) | LER ($d=7$) | $\Lambda_{3\to 5}$ | $\Lambda_{5\to 7}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-Pair Corner Homogeneous Projection** | `1.1202e-01 ± 1.3e-03` | `1.9123e-01 ± 1.6e-03` | `2.6997e-01 ± 1.8e-03` | `0.59` | `0.71` |
| **Empirical Heterogeneous Chip + Naive Decoder** | `6.4517e-02 ± 1.0e-03` | `9.4417e-02 ± 1.2e-03` | `1.3080e-01 ± 1.4e-03` | `0.68` | `0.72` |
| **Empirical Heterogeneous Chip + Per-Edge Twin Decoder** | `6.4833e-02 ± 1.0e-03` | `9.4583e-02 ± 1.2e-03` | `1.2787e-01 ± 1.4e-03` | `0.69` | `0.74` |

- **Per-Edge Noise-Aware Decoder LER Reduction on Heterogeneous Grid:** `-0.2%` at $d=5$, `+2.2%` at $d=7$.

![Phase 4 Spatial Crosstalk and Heterogeneous QEC](../plots/phase4_spatial_qec_validation.png)
