# qtwin

[![DOI](https://zenodo.org/badge/1468482817.svg)](https://doi.org/10.5281/zenodo.24459168)

`qtwin` is a hardware-calibrated open-system Lindblad digital twin for superconducting quantum processors. It closes the loop from live IBM Heron (`ibm_fez`) Randomized Benchmarking (RB), multi-region Simultaneous Randomized Benchmarking (SRB), and native 5-qubit repetition-code measurements to Pauli-twirled circuit-level noise models for `stim` and `pymatching` rotated surface code simulations.

---

## Key Experimental Findings (`ibm_fez`)

All live hardware benchmarks were executed on the 156-qubit IBM Heron processor `ibm_fez` (free-tier `open-instance`) and verified against synthetic ground-truth simulations in `qiskit-aer`.

| Phase | Protocol / System | Measured Hardware Metric | Baseline Prediction | Fitted Digital Twin | Fit Quality / Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | 1Q RB, Qubit 0 (`dc1umd2nj2vs73dfstig`) | $\mathrm{EPC} = 1.18 \times 10^{-3} \pm 1.75 \times 10^{-4}$ | IBM $T_1/T_2$ limit: $\mathrm{EPC} = 1.95 \times 10^{-4}$ (`RMSE = 0.1469`) | $\epsilon_{\mathrm{res}} = (1.02 \pm 0.27)\times 10^{-3}$, $\mathrm{EPC} = 1.21 \times 10^{-3}$ | 14.7x RMSE reduction (`0.0100`); $\chi^2_\nu: 377.46 \to 2.14$ |
| **Phase 2** | 2Q SRB, Pair `(0, 1)` (`dc1uvb5hdvas73blcht0`) | $\Delta\mathrm{EPC}_{Q0} = +2.66 \times 10^{-4}$, $\Delta\mathrm{EPC}_{Q1} = +5.27 \times 10^{-5}$ | Uncorrelated ($f_{ZZ}=0$): Sim `RMSE = 0.0098`, $\chi^2_\nu = 2.47$ | $f_{ZZ} = 0.2864 \pm 0.1036\text{ MHz}$ ($\sim 2.8\sigma$) | 2.0x Sim RMSE reduction (`0.0050`); $\chi^2_\nu: 2.47 \to 1.19$ |
| **Phase 3** | Rotated Surface Code ($d \in \{3,5,7\}$, 60k shots/pt) | — | Uncorrelated Twin: $\Lambda_{3\to 5} = 1.65$, $\Lambda_{5\to 7} = 1.77$ | Correlated ($f_{ZZ}=0.286\text{ MHz}$): $\Lambda_{3\to 5} = 0.72\text{–}0.75$ | Crosstalk threshold at $f_{ZZ} \approx 0.19\text{ MHz}$; above threshold at `0.286 MHz` |
| **Phase 4** | 3-Region SRB + Live 5Q Repetition Code ($R \in \{1..4\}$) | $f_{ZZ} \in [0.173, 0.380]\text{ MHz}$; $R=4$ LER: `0.118` (C), `0.126` (A), `0.190` (B) | $f_{ZZ}$ alone vs. $R=4$ LER: $r = -0.502$; corner-only $d=7$ LER: `0.270` | Held-out Twin vs. $R=4$ LER: $r = +0.979$; empirical heterogeneous $d=7$ LER: `0.128` | 2.1x lower $d=7$ surface-code LER vs. single-corner projection; `+2.2%` per-edge MWPM gain |

### Phase 1: Single-Qubit Lindblad Calibration (`ibm_fez`, Qubit 0)

IBM's reported coherence calibration ($T_1 = 56.77\,\mu\text{s}$, $T_2 = 49.63\,\mu\text{s}$, `sx` duration $24\text{ ns}$) yields a coherence-limited floor of $\mathrm{EPC} = 1.95 \times 10^{-4}$, underestimating the measured RB error ($\mathrm{EPC} = 1.18 \times 10^{-3}$) by approximately 6x. Adding a fitted residual control/coherent error term $\epsilon_{\mathrm{res}} = (1.02 \pm 0.27) \times 10^{-3}$ to the QuTiP Lindblad model reduces survival-curve RMSE by 14.7x (from `0.1469` to `0.0100`) and reduced chi-squared from `377.46` to `2.14`.

![Phase 1 Live IBM Quantum Calibration](outputs/plots/phase1_ibm_validation.png)

### Phase 2: Two-Qubit Simultaneous RB and ZZ Crosstalk (`ibm_fez`, Pair `(0, 1)`)

Isolated and simultaneous 1-qubit RB circuits were executed in a single `SamplerV2` job batch to suppress time-drift. Joint fitting of the QuTiP two-qubit Lindblad model extracts an effective static coupling of $f_{ZZ} = 0.2864 \pm 0.1036\text{ MHz}$ ($\sim 2.8\sigma$ detection), reducing simultaneous RB RMSE from `0.0098` to `0.0050` ($\chi^2_\nu: 2.47 \to 1.19$). The observed crosstalk is asymmetric by approximately 5x between Q0 ($\Delta\mathrm{EPC} = +2.66 \times 10^{-4}$) and Q1 ($\Delta\mathrm{EPC} = +5.27 \times 10^{-5}$), indicating asymmetric dynamic/RF drive crosstalk alongside static $ZZ$ coupling.

![Phase 2 Live IBM Quantum Crosstalk](outputs/plots/phase2_ibm_crosstalk.png)

### Phase 3: Surface Code Logical Error Impact (`stim` + `pymatching`)

Mapping the calibrated Lindblad parameters and extracted $f_{ZZ}$ via Pauli twirling into a rotated surface code X-memory circuit (`rounds = d`, $d \in \{3, 5, 7\}$, 60,000 shots per point) shows that both the IBM-reported $T_1/T_2$ baseline ($\Lambda \approx 3.0\text{–}3.5$) and the uncorrelated digital twin ($\Lambda \approx 1.7$) predict below-threshold scaling. Sweeping $f_{ZZ} \in [0.0, 0.8]\text{ MHz}$ identifies a crosstalk threshold at $f_{ZZ} \approx 0.19\text{ MHz}$. At `ibm_fez`'s measured $0.286\text{ MHz}$, the code is pushed above threshold ($\Lambda < 1$), and reweighting a graph-based MWPM decoder yields only marginal recovery (`+0.1%–0.3%` at $d=5$), quantifying the requirement for hardware $ZZ$ suppression or correlated/hypergraph decoders.

![Phase 3 QEC Logical Error Benchmark](outputs/plots/phase3_qec_logical_error.png)

### Phase 4: Multi-Region Spatial Crosstalk and Live 5-Qubit Repetition Code (`ibm_fez`)

To test whether single-pair corner calibration generalizes across the heavy-hex lattice, three disjoint 5-qubit chains were benchmarked on `ibm_fez` via paired SRB and native SWAP-free $d=3$ phase-flip repetition codes ($R \in \{1, 2, 3, 4\}$, 2,048 shots/round):

- **Region A — Corner leaf `(0, 1)`, chain `[0,1,2,3,4]` (`deg 1-2`):** SRB (`dcg3skism80s73drkh7g`) $f_{ZZ} = 0.3803 \pm 0.0766\text{ MHz}$; RepCode (`dcg3t08o52fc7383e4og`) $R=4$ LER $= 0.1260 \pm 0.0073$ (held-out twin: `0.0623`).
- **Region B — Mid junction `(81, 82)`, chain `[81,82,83,84,85]` (`deg 3-2`):** SRB (`dcg3uodq9bcs73a8mrng`) $f_{ZZ} = 0.1733 \pm 0.1077\text{ MHz}$; RepCode (`dcg3v3oo52fc7383e72g`) $R=4$ LER $= 0.1899 \pm 0.0087$ (held-out twin: `0.0939`).
- **Region C — Far interior `(136, 143)`, chain `[136,143,144,145,146]` (`deg 2-3`):** SRB (`dcg40n051mas73dgvrg0`) $f_{ZZ} = 0.1975 \pm 0.0523\text{ MHz}$; RepCode (`dcg412tq9bcs73a8mu60`) $R=4$ LER $= 0.1177 \pm 0.0071$ (held-out twin: `0.0479`).

The `deg(1,2)` corner pair `(0, 1)` exhibits ~2x higher static $ZZ$ crosstalk than interior heavy-hex junctions; replacing single-corner homogeneous projection with the empirical 3-region distribution lowers predicted $d=7$ surface-code LER by 2.1x (`0.2700` to `0.1279`, with a `+2.2%` per-edge MWPM gain over a chip-mean decoder). Across regions, $f_{ZZ}$ alone does not predict QEC logical error ($r = -0.502$) because Region B is dominated by degraded `CZ` gates (`~2.45%`), elevated readout error (`~3.58%`), and shorter $T_2$ (`70.7 us`). Combining SRB-fitted $f_{ZZ}$ with per-qubit $(T_1, T_2, \mathrm{RO})$, `CZ` errors, and hardware mid-circuit `readout_length` (`1.66 us`) + `reset` (`1.684 us`) idle decoherence—with zero parameters fitted to QEC data—recovers the exact regional rank order (`C < A < B`, Pearson $r = +0.979$).

![Phase 4 Multi-Region Spatial Crosstalk and Live Repetition Code](outputs/plots/phase4_spatial_qec_validation.png)

---

## Core Technical Contributions

Beyond standard Qiskit/QuTiP/Stim usage, `qtwin` centers on two custom integration and inverse-problem modules designed and engineered by **Omer Yel** to close the loop from live superconducting hardware telemetry to circuit-level QEC evaluation:

1. **Joint 2-Qubit Lindblad Crosstalk Fitter (`src/qtwin/calibration/crosstalk_model.py`):**
   A custom inverse-problem solver that jointly fits isolated and simultaneous 1-qubit RB survival curves from live `ibm_fez` measurements inside a unified QuTiP two-qubit Lindblad master-equation model (`TwoQubitParams`, `simulate_two_qubit`). It extracts effective static $ZZ$ crosstalk ($f_{ZZ}$) and local residual gate errors with Jacobian-covariance 1-sigma uncertainty bounds while separating static $ZZ$ shifts from asymmetric dynamic/RF drive crosstalk.
2. **Lindblad-to-Pauli Twirl QEC Bridge (`src/qtwin/qec/noise_bridge.py`):**
   A physics-to-QEC translation layer that maps continuous-time, hardware-calibrated Lindblad parameters ($T_1$, $T_2$, residual control error $\epsilon_{\mathrm{res}}$, gate/cycle durations, and extracted $f_{ZZ}$) into strictly normalized discrete single-qubit (`PAULI_CHANNEL_1`) and correlated two-qubit (`PAULI_CHANNEL_2`) Pauli-twirled channels, injecting them directly into `stim` rotated surface code circuits for `pymatching` threshold benchmarking.

---

## Limitations and Modeling Assumptions

1. **Sparse Spatial Sampling vs. Full-Chip Tomography:** Phase 3 projected single-pair corner crosstalk ($f_{ZZ} = 0.2864\text{ MHz}$) homogeneously across all surface-code couplers. Phase 4 extends characterization to three topologically distinct 5-qubit regions across the 156-qubit `ibm_fez` lattice (`deg(1,2)` leaf vs. `deg(3,2)` and `deg(2,3)` interior junctions), demonstrating a 2.1x reduction in $d=7$ surface-code LER overestimate; however, three chains remain a sparse sample of all 176 couplers rather than exhaustive full-chip crosstalk tomography.
2. **Mid-Circuit Measurement-Induced Dephasing Gap:** In Phase 4 live multi-round repetition-code runs ($R=4$), measured hardware LER (`0.118–0.190`) exceeds the held-out digital-twin prediction (`0.048–0.094`) by approximately 2.0x despite accurate spatial ranking ($r = +0.979$). Passive $T_1/T_2$ decoherence during `1.66 us` readout and `1.684 us` reset windows is included, isolating the remaining factor-of-two gap to unmodeled measurement-induced dephasing (AC-Stark photon scatter / resonator crosstalk) on spectator data qubits and non-Markovian reset leakage.
3. **MWPM Graph-Decomposition Ceiling:** `pymatching` decodes a graph-based Detector Error Model (`decompose_errors=True`), which decomposes multi-detector correlated two-qubit faults into pairwise edges. This imposes a structural ceiling on correlated error recovery (accounting for the near-parity between naive and noise-aware MWPM at $d=3$) compared to hypergraph, belief-propagation, or neural decoders.
4. **Two-Level Qubit Truncation and Pauli Twirling:** The physics model treats transmons as two-level systems (no $|2\rangle$ leakage) and converts coherent $ZZ$ rotations to stochastic Pauli channels via the Pauli Twirl Approximation for Clifford-level `stim` simulation.

---

## Architecture and Reproducibility

```text
qtwin/
├── pyproject.toml
├── LICENSE
├── CITATION.cff
├── .env.example
├── src/qtwin/
│   ├── physics/
│   │   ├── params.py              # SingleQubitParams, TwoQubitParams (us / MHz, hbar=1)
│   │   └── lindblad.py            # QuTiP mesolve 1q and 2q open-system engine
│   ├── hardware/
│   │   ├── rb_experiment.py       # 1q RB on IBM Quantum or local Aer dry-run
│   │   ├── srb_experiment.py      # 2q Isolated + Simultaneous RB in single batch
│   │   └── repetition_code.py     # Native 5q (d=3) multi-round phase-flip repetition code & Stim mirror
│   ├── calibration/
│   │   ├── rb_model.py            # 1q Lindblad RB fitter (mesolve + analytic closed-form survival)
│   │   └── crosstalk_model.py     # 2q QuTiP Lindblad / analytic ZZ crosstalk fitter
│   └── qec/
│       ├── noise_bridge.py        # Lindblad-to-Pauli twirl bridge
│       └── qec_simulator.py       # Homogeneous & heterogeneous Stim surface code + PyMatching benchmark
├── scripts/
│   ├── plot_physics_verification.py
│   ├── run_phase1_validation.py
│   ├── run_phase2_validation.py
│   ├── run_phase3_qec.py
│   └── run_phase4_spatial_validation.py
├── tests/
│   ├── test_physics_lindblad.py   # Analytical T1/T2/ZZ, positivity & analytic RB alpha tests
│   ├── test_calibration_fitter.py # 1q fitter recovery tests (mesolve & analytic)
│   ├── test_crosstalk_fitter.py   # 2q ZZ fitter recovery tests (mesolve & analytic)
│   ├── test_qec_pipeline.py       # Pauli-twirl & Stim/PyMatching surface code tests
│   └── test_spatial_qec.py        # 5q repetition code & heterogeneous per-edge surface code tests
└── outputs/
    ├── hardware/                  # Raw Aer and ibm_fez JSON datasets (Phases 1, 2, and 4)
    ├── plots/                     # Verification and benchmark figures (Phases 0–4)
    └── reports/                   # Phase 1–4 validation Markdown reports
```

### Installation and Verification

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
pytest
```

All 55 unit tests across Phases 0–4 pass (`55 passed`).

### Reproducing Benchmarks

**Local Aer dry-run (no API token required):**

```bash
python scripts/plot_physics_verification.py
python -m qtwin.hardware.rb_experiment --dry-run --lengths 1 100 300 600 1000 1500 --num-samples 8
python -m qtwin.hardware.srb_experiment --dry-run --zz-mhz 0.25 --lengths 1 100 300 600 1000 1500 --num-samples 8
python scripts/run_phase1_validation.py
python scripts/run_phase2_validation.py
python scripts/run_phase3_qec.py
python scripts/run_phase4_spatial_validation.py --dry-run
```

**Live IBM Quantum execution:**

Copy `.env.example` to `.env`, set `IBM_QUANTUM_TOKEN`, and run:

```bash
python -m qtwin.hardware.rb_experiment --qubit 0 --lengths 1 20 50 100 200 350 500 --num-samples 5 --shots 1024
python -m qtwin.hardware.srb_experiment --backend ibm_fez --lengths 1 20 50 100 200 350 500 --num-samples 5 --shots 1024
python scripts/run_phase4_spatial_validation.py --live --reuse
```

---

## Author and Citation

Designed and engineered by **Omer Yel**.

If you use `qtwin` or the `ibm_fez` calibration and crosstalk benchmark datasets, please cite via the Zenodo archive (`10.5281/zenodo.24459168`):

```bibtex
@software{yel2026qtwin,
  author  = {Yel, Omer},
  title   = {qtwin: Hardware-Calibrated Open-System Digital Twin for Superconducting Quantum Processors},
  version = {0.2.0},
  year    = {2026},
  doi     = {10.5281/zenodo.24459168},
  url     = {https://doi.org/10.5281/zenodo.24459168}
}
```
