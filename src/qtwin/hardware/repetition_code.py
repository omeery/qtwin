"""5-qubit (d=3) multi-round phase-flip repetition code runner for IBM Quantum and Aer."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import stim
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError, thermal_relaxation_error

from qtwin.hardware.rb_experiment import (
    QubitCalibrationMetadata,
    connect_ibm_backend,
    extract_qubit_calibration,
)
from qtwin.qec.noise_bridge import pauli_twirl_single_qubit, pauli_twirl_zz_crosstalk


@dataclass(frozen=True)
class ChainCalibrationMetadata:
    qubits: list[int]
    per_qubit: list[QubitCalibrationMetadata]
    cz_errors: list[float]
    cz_durations_ns: list[float]


@dataclass(frozen=True)
class RepetitionCodeConfig:
    region_label: str = "region_A"
    qubit_chain: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4)
    rounds_list: tuple[int, ...] = (1, 2, 3, 4)
    twirl_layers_per_round: int = 4
    shots: int = 2048
    seed: int = 42
    dry_run: bool = False
    backend_name: str | None = None
    timeout_s: float = 300.0
    # Synthetic dry-run ground-truth parameters
    dry_run_t1_us: float = 120.0
    dry_run_t2_us: float = 90.0
    dry_run_gate_1q_ns: float = 24.0
    dry_run_cz_error: float = 0.003
    dry_run_readout_error: float = 0.012
    dry_run_zz_mhz: float = 0.25
    output_dir: Path = Path("outputs/hardware")


@dataclass(frozen=True)
class RoundQECMetrics:
    rounds: int
    shots: int
    logical_errors_mwpm: int
    ler_mwpm: float
    ler_mwpm_std: float
    raw_majority_ler: float
    mean_detector_density: float
    adjacent_detector_corr: float


@dataclass(frozen=True)
class RepetitionCodeResult:
    mode: str
    region_label: str
    backend_name: str
    qubit_chain: list[int]
    rounds_list: list[int]
    twirl_layers_per_round: int
    shots: int
    metrics_by_round: list[RoundQECMetrics]
    calibration: ChainCalibrationMetadata
    synthetic_zz_mhz: float | None
    job_ids: list[str]
    timestamp_utc: str
    output_file: str


def extract_chain_calibration(
    backend: Any,
    chain: tuple[int, int, int, int, int],
    *,
    dry_run: bool = False,
    config: RepetitionCodeConfig | None = None,
) -> ChainCalibrationMetadata:
    if dry_run and config is not None:
        per_q = [
            QubitCalibrationMetadata(
                t1_us=config.dry_run_t1_us,
                t2_us=config.dry_run_t2_us,
                sx_duration_ns=config.dry_run_gate_1q_ns,
                sx_error=3e-4,
                x_error=3e-4,
                readout_error=config.dry_run_readout_error,
            )
            for _ in chain
        ]
        return ChainCalibrationMetadata(
            qubits=list(chain),
            per_qubit=per_q,
            cz_errors=[config.dry_run_cz_error] * 4,
            cz_durations_ns=[68.0] * 4,
        )

    per_q = [extract_qubit_calibration(backend, q) for q in chain]
    props = backend.properties()
    cz_errs: list[float] = []
    cz_durs: list[float] = []
    for idx in range(4):
        pair = (chain[idx], chain[idx + 1])
        err_val = 0.003
        dur_val = 68.0
        if props is not None:
            for gname in ("cz", "ecr", "cx"):
                try:
                    e = props.gate_error(gname, pair)
                    if e is not None:
                        err_val = float(e)
                        d = props.gate_length(gname, pair)
                        if d is not None:
                            dur_val = float(d) * 1e9
                        break
                except Exception:
                    continue
        cz_errs.append(err_val)
        cz_durs.append(dur_val)

    return ChainCalibrationMetadata(
        qubits=list(chain),
        per_qubit=per_q,
        cz_errors=cz_errs,
        cz_durations_ns=cz_durs,
    )


def build_chain_aer_simulator(config: RepetitionCodeConfig) -> AerSimulator:
    """Local 5-qubit AerSimulator with T1/T2 relaxation, 2q CZ error, and readout error."""
    t1_s = config.dry_run_t1_us * 1e-6
    t2_s = config.dry_run_t2_us * 1e-6
    t_1q_s = config.dry_run_gate_1q_ns * 1e-9

    err_1q = thermal_relaxation_error(t1_s, t2_s, t_1q_s)
    err_2q = depolarizing_error(config.dry_run_cz_error, 2)
    ro = config.dry_run_readout_error
    ro_err = ReadoutError([[1.0 - ro, ro], [ro, 1.0 - ro]])

    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(err_1q, ["sx", "x", "h", "id"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cz", "cx"])
    noise_model.add_all_qubit_readout_error(ro_err)

    # 'cp' is left noiseless so it acts purely as the coherent ZZ crosstalk unitary in dry-run
    return AerSimulator(
        noise_model=noise_model,
        basis_gates=["id", "rz", "sx", "x", "cz", "cx", "cp", "reset"],
    )


def build_phase_flip_repetition_circuit(
    rounds: int,
    *,
    twirl_layers_per_round: int = 4,
    zz_phase_per_step_rad: float = 0.0,
) -> QuantumCircuit:
    """Build a 5-qubit d=3 phase-flip repetition code circuit on [d0, a0, d1, a1, d2] = [0..4].

    Data qubits [0, 2, 4] encode |+>_L = |+++>. Ancillas [1, 3] measure X0*X2 and X2*X4.
    During the active twirl block of each round, ancillas are placed on the equator so
    all 5 qubits experience simultaneous 1q microwave driving and neighbor ZZ crosstalk.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}.")

    qr = QuantumRegister(5, "q")
    cr_syn = ClassicalRegister(2 * rounds, "syn")
    cr_dat = ClassicalRegister(3, "dat")
    qc = QuantumCircuit(qr, cr_syn, cr_dat, name=f"repcode_phase_r{rounds}")

    data_qs = [0, 2, 4]
    anc_qs = [1, 3]

    for q in data_qs:
        qc.h(q)
    qc.barrier()

    for r in range(rounds):
        if r > 0:
            qc.reset(anc_qs[0])
            qc.reset(anc_qs[1])
            qc.barrier()

        if twirl_layers_per_round > 0:
            # Place ancillas on equator (50% |1>) so neighbor ZZ coupling acts on |+> data qubits
            qc.sx(anc_qs[0])
            qc.sx(anc_qs[1])
            qc.barrier()

            for _ in range(twirl_layers_per_round):
                for q in range(5):
                    qc.sx(q)
                if zz_phase_per_step_rad != 0.0:
                    for edge_i in range(4):
                        qc.cp(-zz_phase_per_step_rad, edge_i, edge_i + 1)
                qc.barrier()
                for q in range(5):
                    qc.rz(math.pi, q)
                    qc.sx(q)
                    qc.rz(math.pi, q)
                if zz_phase_per_step_rad != 0.0:
                    for edge_i in range(4):
                        qc.cp(-zz_phase_per_step_rad, edge_i, edge_i + 1)
                qc.barrier()

            for a in anc_qs:
                qc.rz(math.pi, a)
                qc.sx(a)
                qc.rz(math.pi, a)
                qc.reset(a)
            qc.barrier()

        # Measure X_{d0} X_{d1} onto a0 (q1) and X_{d1} X_{d2} onto a1 (q3)
        qc.h(anc_qs[0])
        qc.h(anc_qs[1])

        qc.cx(1, 0)
        qc.cx(3, 2)
        if zz_phase_per_step_rad != 0.0:
            qc.cp(-zz_phase_per_step_rad, 0, 1)
            qc.cp(-zz_phase_per_step_rad, 2, 3)
        qc.barrier()

        qc.cx(1, 2)
        qc.cx(3, 4)
        if zz_phase_per_step_rad != 0.0:
            qc.cp(-zz_phase_per_step_rad, 1, 2)
            qc.cp(-zz_phase_per_step_rad, 3, 4)
        qc.barrier()

        qc.h(anc_qs[0])
        qc.h(anc_qs[1])
        qc.measure(1, cr_syn[2 * r])
        qc.measure(3, cr_syn[2 * r + 1])

    qc.barrier()
    for idx, q in enumerate(data_qs):
        qc.h(q)
        qc.measure(q, cr_dat[idx])

    return qc


def extract_detectors_and_observables(
    syn_bits: np.ndarray,
    dat_bits: np.ndarray,
    rounds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw syndrome (N, 2*R) and data (N, 3) bit arrays into Stim-order detectors (N, 2*(R+1)) and L0 (N, 1)."""
    n_shots = syn_bits.shape[0]
    syn = syn_bits.reshape(n_shots, rounds, 2).astype(np.uint8)
    dat = dat_bits.astype(np.uint8)

    dets = np.zeros((n_shots, 2 * (rounds + 1)), dtype=np.uint8)
    # Round 0 detectors
    dets[:, 0] = syn[:, 0, 0]
    dets[:, 1] = syn[:, 0, 1]
    # Difference detectors for rounds 1 .. R-1
    for r in range(1, rounds):
        dets[:, 2 * r] = syn[:, r, 0] ^ syn[:, r - 1, 0]
        dets[:, 2 * r + 1] = syn[:, r, 1] ^ syn[:, r - 1, 1]
    # Final data parity detectors
    dets[:, 2 * rounds] = dat[:, 0] ^ dat[:, 1] ^ syn[:, rounds - 1, 0]
    dets[:, 2 * rounds + 1] = dat[:, 1] ^ dat[:, 2] ^ syn[:, rounds - 1, 1]

    obs = (dat[:, 0] ^ dat[:, 1] ^ dat[:, 2]).reshape(n_shots, 1).astype(np.uint8)
    return dets, obs


def build_stim_phase_flip_repetition_circuit(
    rounds: int,
    *,
    t1_us: float,
    t2_us: float,
    gate_1q_ns: float,
    cz_errors: list[float],
    readout_error: float,
    local_residual_error: float,
    zz_coupling_mhz: float,
    twirl_layers_per_round: int = 4,
    cz_duration_ns: float = 68.0,
    per_qubit_t1_t2_ro: list[tuple[float, float, float]] | None = None,
    readout_length_us: float = 0.0,
    reset_length_us: float = 0.0,
) -> stim.Circuit:
    """Build the Digital-Twin Stim circuit mirroring the 5-qubit phase-flip repetition code."""
    n_1q_pulses = max(2.0 * twirl_layers_per_round, 1.0)
    step_1q_us = n_1q_pulses * (gate_1q_ns * 1e-3)
    eff_res = 0.5 * (1.0 - (1.0 - 2.0 * min(max(local_residual_error, 0.0), 0.2)) ** n_1q_pulses)

    q_specs = (
        per_qubit_t1_t2_ro
        if per_qubit_t1_t2_ro is not None and len(per_qubit_t1_t2_ro) == 5
        else [(t1_us, min(t2_us, 2.0 * t1_us), readout_error)] * 5
    )

    p_1q_step = pauli_twirl_zz_crosstalk(
        zz_coupling_mhz=max(zz_coupling_mhz, 0.0),
        duration_us=max(gate_1q_ns * 1e-3, 0.024),
    )[2]
    p_2q_step = pauli_twirl_zz_crosstalk(
        zz_coupling_mhz=max(zz_coupling_mhz, 0.0),
        duration_us=0.5 * (cz_duration_ns * 1e-3),
    )[2]
    fid_zz = ((1.0 - 3.0 * p_1q_step) ** n_1q_pulses) * ((1.0 - 3.0 * p_2q_step) ** 2)
    p_comp = float(np.clip((1.0 - fid_zz) / 3.0, 0.0, 0.25))
    zz_probs = [0.0] * 15
    zz_probs[2] = p_comp
    zz_probs[11] = p_comp
    zz_probs[14] = p_comp

    c = stim.Circuit()
    c.append("R", [0, 1, 2, 3, 4])
    for q_idx, (_, _, q_ro) in enumerate(q_specs):
        c.append("X_ERROR", [q_idx], float(np.clip(0.5 * q_ro, 1e-5, 0.45)))
    c.append("H", [0, 2, 4])

    for r in range(rounds):
        if r > 0:
            c.append("R", [1, 3])
            for a_idx in (1, 3):
                c.append("X_ERROR", [a_idx], float(np.clip(0.5 * q_specs[a_idx][2], 1e-5, 0.45)))
            # Data qubits sit idle during previous round's ancilla readout + start-of-round ancilla reset
            idle_gap_us = readout_length_us + reset_length_us
            if idle_gap_us > 0.0:
                for d_idx in (0, 2, 4):
                    qt1, qt2, _ = q_specs[d_idx]
                    ix, iy, iz = pauli_twirl_single_qubit(
                        t1_us=qt1, t2_us=min(qt2, 2.0 * qt1), duration_us=idle_gap_us
                    )
                    c.append("PAULI_CHANNEL_1", [d_idx], [ix, iy, iz])

        for q_idx, (qt1, qt2, _) in enumerate(q_specs):
            px, py, pz = pauli_twirl_single_qubit(
                t1_us=qt1,
                t2_us=min(qt2, 2.0 * qt1),
                duration_us=step_1q_us,
                residual_error=min(eff_res, 0.25),
            )
            c.append("PAULI_CHANNEL_1", [q_idx], [px, py, pz])

        if p_comp > 0.0:
            c.append("PAULI_CHANNEL_2", [0, 1, 2, 3], zz_probs)
            c.append("PAULI_CHANNEL_2", [1, 2, 3, 4], zz_probs)

        # Post-twirl ancilla reset subjects data qubits to reset_length_us of idle T1/T2 decoherence
        if twirl_layers_per_round > 0 and reset_length_us > 0.0:
            for d_idx in (0, 2, 4):
                qt1, qt2, _ = q_specs[d_idx]
                ix, iy, iz = pauli_twirl_single_qubit(
                    t1_us=qt1, t2_us=min(qt2, 2.0 * qt1), duration_us=reset_length_us
                )
                c.append("PAULI_CHANNEL_1", [d_idx], [ix, iy, iz])

        c.append("H", [1, 3])
        c.append("CX", [1, 0, 3, 2])
        c.append("DEPOLARIZE2", [1, 0], float(np.clip(cz_errors[0], 1e-5, 0.5)))
        c.append("DEPOLARIZE2", [3, 2], float(np.clip(cz_errors[2], 1e-5, 0.5)))

        c.append("CX", [1, 2, 3, 4])
        c.append("DEPOLARIZE2", [1, 2], float(np.clip(cz_errors[1], 1e-5, 0.5)))
        c.append("DEPOLARIZE2", [3, 4], float(np.clip(cz_errors[3], 1e-5, 0.5)))

        c.append("H", [1, 3])
        for a_idx in (1, 3):
            c.append("X_ERROR", [a_idx], float(np.clip(q_specs[a_idx][2], 1e-5, 0.45)))
        c.append("M", [1, 3])

        if r == 0:
            c.append("DETECTOR", [stim.target_rec(-2)], [0.0, 0.0])
            c.append("DETECTOR", [stim.target_rec(-1)], [1.0, 0.0])
        else:
            c.append("DETECTOR", [stim.target_rec(-2), stim.target_rec(-4)], [0.0, float(r)])
            c.append("DETECTOR", [stim.target_rec(-1), stim.target_rec(-3)], [1.0, float(r)])

    c.append("H", [0, 2, 4])
    for d_idx in (0, 2, 4):
        c.append("X_ERROR", [d_idx], float(np.clip(q_specs[d_idx][2], 1e-5, 0.45)))
    c.append("M", [0, 2, 4])

    # Final parity detectors matching extract_detectors_and_observables
    c.append(
        "DETECTOR",
        [stim.target_rec(-3), stim.target_rec(-2), stim.target_rec(-5)],
        [0.0, float(rounds)],
    )
    c.append(
        "DETECTOR",
        [stim.target_rec(-2), stim.target_rec(-1), stim.target_rec(-4)],
        [1.0, float(rounds)],
    )
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-3), stim.target_rec(-2), stim.target_rec(-1)], 0)
    return c


def _parse_bitarrays_from_aer_counts(
    counts: dict[str, int],
    rounds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand Qiskit Aer counts ('dat syn' little-endian bitstrings) into per-shot bit matrices."""
    syn_rows: list[list[int]] = []
    dat_rows: list[list[int]] = []
    for raw_key, cnt in counts.items():
        parts = raw_key.replace(" ", "")
        # QuantumCircuit(qr, cr_syn, cr_dat) orders bitstring as: cr_dat[::-1] + cr_syn[::-1]
        dat_str = parts[:3][::-1]
        syn_str = parts[3 : 3 + 2 * rounds][::-1]
        d_row = [int(ch) for ch in dat_str]
        s_row = [int(ch) for ch in syn_str]
        for _ in range(cnt):
            dat_rows.append(d_row)
            syn_rows.append(s_row)
    return np.asarray(syn_rows, dtype=np.uint8), np.asarray(dat_rows, dtype=np.uint8)


def _unpack_sampler_bitarray(bit_array: Any, num_bits: int) -> np.ndarray:
    """Convert Qiskit SamplerV2 BitArray into an (N, num_bits) uint8 array in register order [0..num_bits-1]."""
    bs_list = bit_array.get_bitstrings()
    mat = np.zeros((len(bs_list), num_bits), dtype=np.uint8)
    for row_idx, s in enumerate(bs_list):
        # s is big-endian c[num_bits-1]...c[0]; reverse to c[0]...c[num_bits-1]
        rev = s[::-1]
        for b_idx in range(num_bits):
            if rev[b_idx] == "1":
                mat[row_idx, b_idx] = 1
    return mat


def _compute_adjacent_detector_corr(dets: np.ndarray, rounds: int) -> float:
    """Average connected correlation <D_0 D_1> - <D_0><D_1> between neighboring space-like detectors."""
    corrs: list[float] = []
    for r in range(rounds + 1):
        d0 = dets[:, 2 * r].astype(float)
        d1 = dets[:, 2 * r + 1].astype(float)
        cov = float(np.mean(d0 * d1) - np.mean(d0) * np.mean(d1))
        corrs.append(cov)
    return float(np.mean(corrs))


def run_phase_flip_repetition_code(
    config: RepetitionCodeConfig,
    *,
    decoder_zz_mhz: float = 0.0,
    decoder_local_error: float = 5e-4,
    backend: Any | None = None,
) -> RepetitionCodeResult:
    """Execute multi-round 5-qubit phase-flip repetition code on Aer or live IBM Quantum."""
    rounds_list = list(config.rounds_list)

    if config.dry_run:
        backend = build_chain_aer_simulator(config)
        mode = "dry_run_aer"
        backend_label = f"aer_repcode(zz={config.dry_run_zz_mhz:.2f}MHz)"
        cal = extract_chain_calibration(backend, config.qubit_chain, dry_run=True, config=config)
        # Each cp injection represents one pulse/gate step duration
        step_us = max(config.dry_run_gate_1q_ns * 1e-3, 0.024)
        zz_phase = float(2.0 * math.pi * config.dry_run_zz_mhz * step_us)
        synthetic_zz = config.dry_run_zz_mhz
        layout = [0, 1, 2, 3, 4]
    else:
        if backend is None:
            backend = connect_ibm_backend(config.backend_name)
        mode = "ibm_quantum"
        backend_label = getattr(backend, "name", str(backend))
        cal = extract_chain_calibration(backend, config.qubit_chain)
        zz_phase = 0.0
        synthetic_zz = None
        layout = list(config.qubit_chain)

    circuits = [
        build_phase_flip_repetition_circuit(
            r,
            twirl_layers_per_round=config.twirl_layers_per_round,
            zz_phase_per_step_rad=zz_phase,
        )
        for r in rounds_list
    ]
    transpiled = transpile(
        circuits,
        backend=backend,
        initial_layout=layout,
        optimization_level=1,
    )

    raw_round_bits: list[tuple[np.ndarray, np.ndarray]] = []
    job_ids: list[str] = []

    if config.dry_run:
        job = backend.run(transpiled, shots=config.shots, seed_simulator=config.seed)
        job_ids.append(str(job.job_id()))
        sim_res = job.result()
        for idx, r in enumerate(rounds_list):
            counts = dict(sim_res.get_counts(idx))
            raw_round_bits.append(_parse_bitarrays_from_aer_counts(counts, r))
    else:
        from qiskit_ibm_runtime import SamplerV2

        sampler = SamplerV2(mode=backend)
        job = sampler.run(transpiled, shots=config.shots)
        job_id = str(job.job_id())
        job_ids.append(job_id)

        try:
            pub_results = job.result(timeout=config.timeout_s)
        except Exception as exc:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            config.output_dir.mkdir(parents=True, exist_ok=True)
            pending_file = (
                config.output_dir
                / f"pending_repcode_{backend_label}_{config.region_label}_{timestamp}.json"
            )
            with pending_file.open("w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "region_label": config.region_label,
                        "backend_name": backend_label,
                        "qubit_chain": list(config.qubit_chain),
                        "rounds_list": rounds_list,
                        "job_ids": job_ids,
                        "timestamp_utc": timestamp,
                        "error": str(exc),
                    },
                    fh,
                    indent=2,
                )
            raise RuntimeError(
                f"Repetition-code job {job_id} timed out after {config.timeout_s}s; saved {pending_file}."
            ) from exc

        for pub_res, r in zip(pub_results, rounds_list):
            syn_mat = _unpack_sampler_bitarray(pub_res.data.syn, 2 * r)
            dat_mat = _unpack_sampler_bitarray(pub_res.data.dat, 3)
            raw_round_bits.append((syn_mat, dat_mat))

    # Mean regional calibration for PyMatching DEM construction
    t1_avg = float(np.mean([q.t1_us for q in cal.per_qubit if q.t1_us]))
    t2_avg = float(np.mean([q.t2_us for q in cal.per_qubit if q.t2_us]))
    ro_avg = float(np.mean([q.readout_error for q in cal.per_qubit if q.readout_error is not None]))
    sx_ns = float(cal.per_qubit[0].sx_duration_ns or 24.0)

    metrics_by_round: list[RoundQECMetrics] = []
    for r, (syn_mat, dat_mat) in zip(rounds_list, raw_round_bits):
        dets, obs = extract_detectors_and_observables(syn_mat, dat_mat, r)
        stim_circ = build_stim_phase_flip_repetition_circuit(
            r,
            t1_us=t1_avg,
            t2_us=min(t2_avg, 2.0 * t1_avg),
            gate_1q_ns=sx_ns,
            cz_errors=cal.cz_errors,
            readout_error=max(ro_avg, 1e-4),
            local_residual_error=decoder_local_error,
            zz_coupling_mhz=decoder_zz_mhz,
            twirl_layers_per_round=config.twirl_layers_per_round,
        )
        dem = stim_circ.detector_error_model(
            decompose_errors=True,
            approximate_disjoint_errors=True,
        )
        matcher = pymatching.Matching.from_detector_error_model(dem)
        preds = matcher.decode_batch(dets)

        n_shots = int(dets.shape[0])
        err_mwpm = int(np.sum(np.any(preds != obs, axis=1)))
        ler = float(err_mwpm / n_shots)
        ler_std = float(math.sqrt(max(ler * (1.0 - ler), 0.0) / n_shots))

        # Raw 3-qubit majority vote on final data bits (ignoring intermediate syndromes): error if >=2 data flips
        maj_pred = (np.sum(dat_mat, axis=1) >= 2).astype(np.uint8)
        # Note: single data flip has parity 1 (correctable to 0), >=2 flips has majority 1 -> logical error!
        raw_maj_ler = float(np.mean(maj_pred))

        det_density = float(np.mean(dets))
        adj_corr = _compute_adjacent_detector_corr(dets, r)

        metrics_by_round.append(
            RoundQECMetrics(
                rounds=r,
                shots=n_shots,
                logical_errors_mwpm=err_mwpm,
                ler_mwpm=ler,
                ler_mwpm_std=ler_std,
                raw_majority_ler=raw_maj_ler,
                mean_detector_density=det_density,
                adjacent_detector_corr=adj_corr,
            )
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    safe_backend = backend_label.split("(")[0].replace("/", "_")
    out_file = (
        config.output_dir
        / f"repcode_d3_{mode}_{safe_backend}_{config.region_label}_{timestamp}.json"
    )

    result = RepetitionCodeResult(
        mode=mode,
        region_label=config.region_label,
        backend_name=backend_label,
        qubit_chain=list(config.qubit_chain),
        rounds_list=rounds_list,
        twirl_layers_per_round=config.twirl_layers_per_round,
        shots=config.shots,
        metrics_by_round=metrics_by_round,
        calibration=cal,
        synthetic_zz_mhz=synthetic_zz,
        job_ids=job_ids,
        timestamp_utc=timestamp,
        output_file=str(out_file),
    )

    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(asdict(result), fh, indent=2)

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-qubit d=3 phase-flip repetition code on IBM Quantum or Aer dry-run."
    )
    parser.add_argument("--region", type=str, default="region_A")
    parser.add_argument("--chain", type=int, nargs=5, default=[0, 1, 2, 3, 4])
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--twirl-layers", type=int, default=2)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--zz-mhz", type=float, default=0.25)
    parser.add_argument("--backend", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hardware"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RepetitionCodeConfig(
        region_label=args.region,
        qubit_chain=tuple(args.chain),  # type: ignore[arg-type]
        rounds_list=tuple(args.rounds),
        twirl_layers_per_round=args.twirl_layers,
        shots=args.shots,
        seed=args.seed,
        dry_run=args.dry_run,
        dry_run_zz_mhz=args.zz_mhz,
        backend_name=args.backend,
        output_dir=args.output_dir,
    )
    res = run_phase_flip_repetition_code(cfg)
    print(f"Repetition code completed ({res.mode} | {res.backend_name} | {res.region_label} {res.qubit_chain})")
    for m in res.metrics_by_round:
        print(
            f"  rounds={m.rounds}: LER_mwpm={m.ler_mwpm:.4f} +/- {m.ler_mwpm_std:.4f}, "
            f"det_density={m.mean_detector_density:.4f}, adj_corr={m.adjacent_detector_corr:+.5f}"
        )
    print(f"  Saved = {res.output_file}")


if __name__ == "__main__":
    main()
