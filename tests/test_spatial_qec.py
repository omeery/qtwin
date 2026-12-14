"""Unit tests for Phase 4 multi-region repetition code and heterogeneous surface code QEC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymatching
from qiskit_aer import AerSimulator

from qtwin.hardware.repetition_code import (
    RepetitionCodeConfig,
    _parse_bitarrays_from_aer_counts,
    build_phase_flip_repetition_circuit,
    build_stim_phase_flip_repetition_circuit,
    extract_detectors_and_observables,
    run_phase_flip_repetition_code,
)
from qtwin.qec import (
    HardwareCalibrationInput,
    build_heterogeneous_surface_code_circuit,
    build_surface_code_circuit,
    evaluate_surface_code_memory,
    lindblad_to_circuit_noise,
)


def test_noiseless_phase_flip_repetition_code_zero_detectors_and_ler() -> None:
    """Noiseless 5-qubit phase-flip repetition circuit must fire zero detectors and zero L0 flips."""
    rounds = 3
    qc = build_phase_flip_repetition_circuit(rounds=rounds, twirl_layers_per_round=2)
    sim = AerSimulator()
    counts = dict(sim.run(qc, shots=256, seed_simulator=11).result().get_counts())
    syn_mat, dat_mat = _parse_bitarrays_from_aer_counts(counts, rounds)
    dets, obs = extract_detectors_and_observables(syn_mat, dat_mat, rounds)

    assert dets.shape == (256, 2 * (rounds + 1))
    assert obs.shape == (256, 1)
    assert int(np.sum(dets)) == 0
    assert int(np.sum(obs)) == 0


def test_repetition_code_ler_moves_with_zz_crosstalk(tmp_path: Path) -> None:
    """Higher regional f_ZZ must increase both Stim digital-twin LER and Aer repetition-code LER."""
    cfg_low = RepetitionCodeConfig(
        region_label="test_low_zz",
        rounds_list=(4,),
        twirl_layers_per_round=6,
        shots=2048,
        seed=17,
        dry_run=True,
        dry_run_zz_mhz=0.05,
        dry_run_cz_error=0.004,
        dry_run_readout_error=0.010,
        output_dir=tmp_path,
    )
    cfg_high = RepetitionCodeConfig(
        region_label="test_high_zz",
        rounds_list=(4,),
        twirl_layers_per_round=6,
        shots=2048,
        seed=17,
        dry_run=True,
        dry_run_zz_mhz=1.50,
        dry_run_cz_error=0.004,
        dry_run_readout_error=0.010,
        output_dir=tmp_path,
    )

    res_low = run_phase_flip_repetition_code(cfg_low)
    res_high = run_phase_flip_repetition_code(cfg_high)
    assert res_high.metrics_by_round[0].ler_mwpm > res_low.metrics_by_round[0].ler_mwpm

    # Verify Stim digital-twin mirror moves in the same direction
    stim_low = build_stim_phase_flip_repetition_circuit(
        3,
        t1_us=120.0,
        t2_us=90.0,
        gate_1q_ns=24.0,
        cz_errors=[0.002] * 4,
        readout_error=0.005,
        local_residual_error=2e-4,
        zz_coupling_mhz=0.05,
        twirl_layers_per_round=3,
    )
    stim_high = build_stim_phase_flip_repetition_circuit(
        3,
        t1_us=120.0,
        t2_us=90.0,
        gate_1q_ns=24.0,
        cz_errors=[0.002] * 4,
        readout_error=0.005,
        local_residual_error=2e-4,
        zz_coupling_mhz=1.20,
        twirl_layers_per_round=3,
    )
    for sc, out_list in ((stim_low, []), (stim_high, [])):
        dem = sc.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        m = pymatching.Matching.from_detector_error_model(dem)
        dets, obs = sc.compile_detector_sampler(seed=23).sample(shots=10_000, separate_observables=True)
        preds = m.decode_batch(dets)
        out_list.append(float(np.mean(np.any(preds != obs, axis=1))))

    dem_l = stim_low.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    m_l = pymatching.Matching.from_detector_error_model(dem_l)
    d_l, o_l = stim_low.compile_detector_sampler(seed=23).sample(shots=10_000, separate_observables=True)
    ler_stim_low = float(np.mean(np.any(m_l.decode_batch(d_l) != o_l, axis=1)))

    dem_h = stim_high.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    m_h = pymatching.Matching.from_detector_error_model(dem_h)
    d_h, o_h = stim_high.compile_detector_sampler(seed=23).sample(shots=10_000, separate_observables=True)
    ler_stim_high = float(np.mean(np.any(m_h.decode_batch(d_h) != o_h, axis=1)))

    assert ler_stim_high > ler_stim_low


def test_heterogeneous_surface_code_per_edge_decoder_routes_around_hotspots() -> None:
    """Under strong spatial crosstalk hotspots, per-edge noise-aware MWPM beats naive uniform MWPM."""
    base_cal = HardwareCalibrationInput(
        t1_us=150.0,
        t2_us=120.0,
        gate_duration_ns=24.0,
        cycle_duration_us=0.12,
        residual_error=3e-4,
        zz_coupling_mhz=0.0,
        readout_error=0.002,
    )
    # 75% quiet couplers (0.02 MHz), 25% hot couplers (1.10 MHz)
    pool = [0.02, 0.02, 0.02, 1.10]

    circ_hetero, edge_map = build_heterogeneous_surface_code_circuit(
        5, base_cal, pool, rounds=5, layout_seed=42
    )
    assert len(edge_map) > 10
    assert set(edge_map.values()).issubset({0.02, 1.10})

    circ_uncorr = build_surface_code_circuit(5, lindblad_to_circuit_noise(base_cal), rounds=5)

    naive = evaluate_surface_code_memory(
        circ_hetero, decoder_circuit=circ_uncorr, shots=25_000, seed=77, distance=5, rounds=5
    )
    per_edge = evaluate_surface_code_memory(
        circ_hetero, decoder_circuit=circ_hetero, shots=25_000, seed=77, distance=5, rounds=5
    )

    assert per_edge.ler < naive.ler, (
        f"Expected per-edge decoder LER ({per_edge.ler:.4e}) < naive LER ({naive.ler:.4e}) on hotspot grid"
    )
