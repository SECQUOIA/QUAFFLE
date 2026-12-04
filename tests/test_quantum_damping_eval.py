"""Regression and physics-parity tests for analytical depolarizing damping (#49)."""

import argparse
import json
import math
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.training_common as tc
from scripts import evaluate_checkpoint
from tools.make_mini_flood_dataset import generate_mini_flood_dataset
from utilsTorch import unetTorch as unet
from utilsTorch.utilsTorch import (
    ClassicalAblationUNetSegmentation,
    QVUNetSegmentation,
    UNetSegmentation,
    evaluate_model,
)


def _two_qubit_depolarizing_kraus(p):
    """Exact 16-operator Kraus set for PennyLane's two-qubit depolarizing channel."""
    i2 = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = (i2, x, y, z)
    ops = [math.sqrt(1.0 - p) * np.kron(i2, i2)]
    weight = math.sqrt(p / 15.0)
    for a_idx, pa in enumerate(paulis):
        for b_idx, pb in enumerate(paulis):
            if a_idx == 0 and b_idx == 0:
                continue
            ops.append(weight * np.kron(pa, pb))
    return ops


def test_analytical_depolarizing_counts_and_closed_form_values():
    assert unet.analytical_depolarizing_counts(4) == ((3, 4), (2, 2), (3, 3), (4, 4))
    assert unet.analytical_depolarizing_counts(2) == ((1, 2), (2, 2))

    # Endpoints: p=0 -> 1, p=3/4 -> 0
    assert torch.equal(unet.analytical_depolarizing_factors(0.0), torch.ones(4, dtype=torch.float64))
    assert torch.equal(unet.analytical_depolarizing_factors(0.75), torch.zeros(4, dtype=torch.float64))

    # Closed-form table values from Manuscript Section 4.6 / Issue #49
    manuscript_table = {
        0.001: (0.988, 0.993, 0.989, 0.985),
        0.01: (0.884, 0.928, 0.893, 0.861),
        0.05: (0.531, 0.680, 0.561, 0.463),
        0.10: (0.270, 0.450, 0.302, 0.203),
    }
    counts = ((3, 4), (2, 2), (3, 3), (4, 4))
    for p, expected_3dp in manuscript_table.items():
        got = unet.analytical_depolarizing_factors(p, n_qubits=4, q_layers=1)
        exact = torch.tensor(
            [((1.0 - (4.0 / 3.0) * p) ** (2 * s)) * ((1.0 - (16.0 / 15.0) * p) ** b) for s, b in counts],
            dtype=torch.float64,
        )
        assert torch.allclose(got, exact, atol=1e-15, rtol=0.0)
        assert torch.allclose(got, torch.tensor(expected_3dp, dtype=torch.float64), atol=1e-3, rtol=0.0)

        # Layer-wise power scaling eta_j(p)^L for L >= 2
        got_l2 = unet.analytical_depolarizing_factors(p, n_qubits=4, q_layers=2)
        got_l3 = unet.analytical_depolarizing_factors(p, n_qubits=4, q_layers=3)
        assert torch.allclose(got_l2, got ** 2, atol=1e-15, rtol=0.0)
        assert torch.allclose(got_l3, got ** 3, atol=1e-15, rtol=0.0)

    # Reject invalid inputs
    for bad_p in (-1e-6, 0.7501, 1.0, float("nan"), float("inf"), True, False, "bad"):
        with pytest.raises(ValueError):
            unet.analytical_depolarizing_factors(bad_p)
    for bad_nq in (0, 1, -4, 4.5, True):
        with pytest.raises(ValueError):
            unet.analytical_depolarizing_factors(0.01, n_qubits=bad_nq)
    for bad_layers in (0, -1, 1.5, False):
        with pytest.raises(ValueError):
            unet.analytical_depolarizing_factors(0.01, q_layers=bad_layers)


@pytest.mark.parametrize("n_qubits", [2, 4])
def test_analytical_depolarizing_matches_pennylane_default_mixed_exact(n_qubits):
    qml = pytest.importorskip("pennylane")
    dev_noisy = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev_noisy)
    def noisy_legacy_circuit(x_vec, theta_vec, p):
        k2 = _two_qubit_depolarizing_kraus(p)
        for i in range(n_qubits):
            qml.RX(x_vec[i], wires=i)
            qml.DepolarizingChannel(p, wires=i)
        for i in range(n_qubits):
            qml.RY(theta_vec[i], wires=i)
            qml.DepolarizingChannel(p, wires=i)
        for i in range(n_qubits):
            c, t = i, (i + 1) % n_qubits
            qml.CNOT(wires=[c, t])
            qml.QubitChannel(k2, wires=[c, t])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    blk = unet.QuantumBlock(
        backend="pennylane",
        quantum_channels=n_qubits,
        seed=17,
        q_ansatz="legacy",
        q_layers=1,
        q_backend="pennylane",
        n_qubits=n_qubits,
    )
    blk.eval()
    g = torch.Generator().manual_seed(123)
    x = torch.randn(1, n_qubits, 2, 2, generator=g, dtype=torch.float64)
    x_pooled = x.mean(dim=(2, 3))[0].detach().numpy()
    theta = blk.quantum_params[0].detach().double().numpy()

    for p in (0.0, 0.001, 0.01, 0.05, 0.10, 0.75):
        blk.set_quantum_damping(p)
        with torch.no_grad():
            y_block = blk(x)[0, :, 0, 0].detach().numpy()
        y_mixed = np.asarray(noisy_legacy_circuit(x_pooled, theta, p), dtype=np.float64)
        np.testing.assert_allclose(y_block, y_mixed, atol=1e-6, rtol=0.0)

    blk.set_quantum_damping(None)


@pytest.mark.parametrize("q_ansatz,q_layers", [("legacy", 1), ("reupload", 2)])
@pytest.mark.parametrize("q_backend", ["pennylane", "torch", "pennylane_pergroup"])
@pytest.mark.parametrize("q_spatial_mode", ["global", "patch2x2", "se_gate"])
def test_quantum_block_damping_endpoints_backends_and_state_dict_preservation(
    q_ansatz, q_layers, q_backend, q_spatial_mode
):
    blk = unet.QuantumBlock(
        backend="pennylane",
        quantum_channels=8,
        seed=31,
        q_ansatz=q_ansatz,
        q_layers=q_layers,
        q_backend=q_backend,
        q_spatial_mode=q_spatial_mode,
        n_qubits=4,
    )
    blk.eval()
    state_keys_before = list(blk.state_dict().keys())
    state_before = {k: v.detach().clone() for k, v in blk.state_dict().items()}
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, 8, 4, 4, generator=g)

    with torch.no_grad():
        y_ideal = blk(x)

        blk.set_quantum_damping(0.0)
        y_p0 = blk(x)
        assert torch.allclose(y_p0, y_ideal, atol=1e-6, rtol=0.0)

        blk.set_quantum_damping(0.05)
        y_p005 = blk(x)
        if q_spatial_mode != "se_gate":
            eta = unet.analytical_depolarizing_factors(0.05, n_qubits=4, q_layers=q_layers, dtype=y_ideal.dtype)
            expected = y_ideal * eta.repeat(2).view(1, 8, 1, 1)
            assert torch.allclose(y_p005, expected, atol=1e-6, rtol=0.0)
        else:
            assert not torch.allclose(y_p005, y_ideal)

        blk.set_quantum_damping(0.75)
        y_p075 = blk(x)
        if q_spatial_mode != "se_gate":
            blk.set_quantum_damping(None)
            blk.set_quantum_mode("zero")
            y_zero = blk(x)
            blk.set_quantum_mode("on")
            assert torch.allclose(y_p075, y_zero, atol=1e-6, rtol=0.0)
        else:
            # At p=3/4, <Z_j> = 0 -> sigmoid(0) = 0.5 -> 0.5 * x_eff
            assert torch.allclose(y_p075, 0.5 * x, atol=1e-6, rtol=0.0)

        # Pickling preserves damping configuration (for picklable backends)
        if q_backend != "pennylane_pergroup":
            blk.set_quantum_damping(0.01)
            restored = pickle.loads(pickle.dumps(blk))
            assert torch.allclose(restored(x), blk(x), atol=1e-6, rtol=0.0)

        # Restoring None recovers bit-identical ideal output and leaves state_dict untouched
        blk.set_quantum_damping(None)
        y_restored = blk(x)
        assert torch.equal(y_restored, y_ideal)

    assert list(blk.state_dict().keys()) == state_keys_before
    for k, v in state_before.items():
        assert torch.equal(blk.state_dict()[k], v)


def _mini_config(model_type="quantum", q_ansatz="legacy", q_layers=1, q_share_blocks=True):
    cfg = {
        "base_channels": 2,
        "init_dim": 2,
        "out_dim": 2,
        "dim_mults": [1, 2, 4, 8],
        "resnet_block_groups": 1,
        "image_size": 32,
        "dataset": "optical",
        "seed": 42,
        "use_time_emb": False,
        "decoder_skip_gate": "none",
        "combined_input_mode": "shared3",
        "backbone_conv_mode": "ws_conv",
        "model_type": model_type,
        "loss": "dice_ce",
    }
    if model_type != "classical":
        cfg.update(
            {
                "quantum_channels": 8,
                "q_ansatz": q_ansatz,
                "q_layers": q_layers,
                "q_spatial_mode": "global",
                "q_share_blocks": q_share_blocks,
                "skip_modulation": "affine",
                "q_backend": "torch",
                "n_qubits": 4,
            }
        )
        if q_ansatz == "hqunet":
            cfg["hqunet_grid"] = 2
            cfg.pop("n_qubits")
    if model_type == "ablation":
        cfg["ablation_mode"] = "auto"
        cfg["ablation_mlp_mode"] = "param_matched"
    return cfg


def test_quantum_damping_unsupported_models_and_graceful_damping_eval():
    # Direct API raises NotImplementedError on hqunet, no_entanglement, and ablation QVUNet
    hqunet_blk = unet.QuantumBlock(
        backend="pennylane", quantum_channels=8, seed=7, q_ansatz="hqunet", q_layers=1, hqunet_grid=2
    )
    with pytest.raises(NotImplementedError):
        hqunet_blk.set_quantum_damping(0.01)

    no_ent_blk = unet.QuantumBlock(
        backend="pennylane",
        quantum_channels=8,
        seed=7,
        q_ansatz="reupload",
        q_layers=2,
        q_backend="pennylane",
        q_training_control="no_entanglement",
    )
    with pytest.raises(NotImplementedError):
        no_ent_blk.set_quantum_damping(0.01)

    loader = DataLoader(
        TensorDataset(torch.randn(2, 3, 32, 32), torch.randint(0, 2, (2, 1, 32, 32)).float()),
        batch_size=2,
    )
    for cls, cfg in (
        (UNetSegmentation, _mini_config("classical")),
        (ClassicalAblationUNetSegmentation, _mini_config("ablation", q_ansatz="legacy", q_layers=1)),
        (QVUNetSegmentation, _mini_config("quantum", q_ansatz="hqunet", q_layers=1)),
    ):
        model = tc.build_model(cls, cfg)
        model.eval()
        res = tc.damping_eval(model, loader, torch.device("cpu"), evaluate_model)
        assert res["available"] is False
        assert res["by_p"] == {}
        assert "unavailable" in tc.format_damping_eval(res)


@pytest.mark.parametrize("q_ansatz,q_layers,q_share_blocks", [
    ("legacy", 1, True),
    ("reupload", 2, False),
])
def test_damping_eval_helper_restores_state_and_formats_safely(tmp_path, q_ansatz, q_layers, q_share_blocks):
    cfg = _mini_config("quantum", q_ansatz=q_ansatz, q_layers=q_layers, q_share_blocks=q_share_blocks)
    model = tc.build_model(QVUNetSegmentation, cfg)
    model.eval()
    g = torch.Generator().manual_seed(55)
    images = torch.randn(4, 3, 32, 32, generator=g)
    masks = torch.randint(0, 2, (4, 1, 32, 32), generator=g).float()
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    device = torch.device("cpu")

    baseline = evaluate_model(model, loader, device)
    knockout = tc.knockout_eval(model, loader, device, evaluate_model, knockout_seed=42)
    damping = tc.damping_eval(
        model,
        loader,
        device,
        evaluate_model,
        rates=[0.0, 0.001, 0.01, 0.05, 0.10, 0.75],
    )

    assert damping["available"] is True
    assert damping["exact_for_ansatz"] is (q_ansatz == "legacy" and q_layers == 1)
    assert list(damping["by_p"].keys()) == ["0", "0.001", "0.01", "0.05", "0.1", "0.75"]
    assert damping["by_p"]["0"]["iou"] == pytest.approx(baseline["iou"], abs=1e-6)
    assert damping["by_p"]["0"]["dice"] == pytest.approx(baseline["dice"], abs=1e-6)
    assert damping["by_p"]["0.75"]["iou"] == pytest.approx(knockout["zero"]["iou"], abs=1e-6)
    assert damping["by_p"]["0.75"]["dice"] == pytest.approx(knockout["zero"]["dice"], abs=1e-6)

    # All QuantumBlocks restored to undamped 'on' state
    for blk in tc._iter_damping_blocks(model):
        assert blk._damping_p is None
        assert blk._damping_factors is None
        assert blk.quantum_mode == "on"

    # Exception mid-sweep still restores undamped 'on' state
    calls = {"n": 0}

    def failing_eval(m, ldr, dev):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated mid-sweep failure")
        return evaluate_model(m, ldr, dev)

    with pytest.raises(RuntimeError, match="simulated mid-sweep failure"):
        tc.damping_eval(model, loader, device, failing_eval)
    for blk in tc._iter_damping_blocks(model):
        assert blk._damping_p is None
        assert blk._damping_factors is None
        assert blk.quantum_mode == "on"

    # Formatting never triggers analyze_results.py's "Test Results:" parser
    formatted = tc.format_damping_eval(damping)
    assert "Test Results:" not in formatted
    assert re.search(r"Test Results:\s*\n((?:\s*\w+:\s+[\d.]+\s*\n)+)", formatted) is None
    for rate_key in ("0", "0.001", "0.01", "0.05", "0.1", "0.75"):
        assert f"p={rate_key}" in formatted

    # write_metrics_json persists damping_eval cleanly
    m_path = tc.write_metrics_json(
        str(tmp_path),
        script="test.py",
        training="centralized",
        model_type="quantum",
        config=cfg,
        val_metrics=baseline,
        test_metrics=baseline,
        knockout=knockout,
        damping_eval=damping,
    )
    payload = json.loads(Path(m_path).read_text())
    assert payload["damping_eval"]["available"] is True
    assert set(payload["damping_eval"]["by_p"].keys()) == {"0", "0.001", "0.01", "0.05", "0.1", "0.75"}


def test_cli_args_and_evaluate_checkpoint_quantum_damping_eval(tmp_path):
    # CLI parser in tools/training_common.py
    parser = argparse.ArgumentParser()
    tc.add_common_args(parser, federated=False, quantum=True)
    args = parser.parse_args(["--quantum-damping-eval", "--quantum-damping-rates", "0", "0.01", "0.75"])
    cfg = tc.apply_common_args({"seed": 17, "dataset": "optical"}, args)
    assert cfg["quantum_damping_eval"] is True
    assert cfg["quantum_damping_rates"] == [0.0, 0.01, 0.75]

    bad_args = parser.parse_args(["--quantum-damping-eval", "--quantum-damping-rates", "0", "0.8"])
    with pytest.raises(ValueError, match="0.75"):
        tc.apply_common_args({"seed": 17, "dataset": "optical"}, bad_args)

    # End-to-end checkpoint evaluation with --quantum-damping-eval
    data_root = tmp_path / "data"
    generate_mini_flood_dataset(str(data_root), n_train=8, n_test=4, seed=42, seeds=[42])
    ckpt_cfg = _mini_config("quantum", q_ansatz="legacy", q_layers=1)
    model = tc.build_model(QVUNetSegmentation, ckpt_cfg)
    ckpt_path = tmp_path / "checkpoint.pt"
    tc.atomic_torch_save({"config": ckpt_cfg, "best_state_dict": tc.clone_state_dict_cpu(model.state_dict())}, str(ckpt_path))

    out_path = tmp_path / "damping_eval.json"
    payload = evaluate_checkpoint.main([
        "--checkpoint", str(ckpt_path),
        "--data-root", str(data_root),
        "--out", str(out_path),
        "--quantum-damping-eval",
    ])
    assert payload["damping_eval"]["available"] is True
    assert payload["damping_eval"]["exact_for_ansatz"] is True
    assert list(payload["damping_eval"]["by_p"].keys()) == ["0", "0.001", "0.01", "0.05", "0.1"]
    assert payload["damping_eval"]["by_p"]["0"]["iou"] == pytest.approx(payload["test"]["iou"], abs=1e-6)
    assert json.loads(out_path.read_text()) == payload

    # --quantum-damping-rates without --quantum-damping-eval is rejected
    with pytest.raises(SystemExit):
        evaluate_checkpoint.main([
            "--checkpoint", str(ckpt_path),
            "--data-root", str(data_root),
            "--out", str(tmp_path / "bad.json"),
            "--quantum-damping-rates", "0", "0.01",
        ])


def test_centralized_quantum_entrypoint_logs_damping_eval(tmp_path):
    data_root = tmp_path / "data"
    generate_mini_flood_dataset(str(data_root), n_train=8, n_test=4, seed=42, seeds=[42])
    results_dir = tmp_path / "results_root"
    env = os.environ.copy()
    env["QUAFFLE_SKIP_EXCEL_TRACKER"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "centralized_demoTorchQ.py"),
        "--dataset", "optical",
        "--data-root", str(data_root),
        "--results-dir", str(results_dir),
        "--seed", "42",
        "--epochs", "1",
        "--batch-size", "4",
        "--base-channels", "4",
        "--quantum-channels", "8",
        "--image-size", "32",
        "--q-ansatz", "legacy",
        "--q-backend", "torch",
        "--no-time-emb",
        "--quantum-knockout-eval",
        "--quantum-damping-eval",
        "--no-save-samples",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    metrics_files = list(results_dir.rglob("metrics.json"))
    summary_files = list(results_dir.rglob("summary.txt"))
    assert len(metrics_files) == 1
    assert len(summary_files) == 1
    metrics_path = metrics_files[0]
    summary_path = summary_files[0]

    metrics = json.loads(metrics_path.read_text())
    assert metrics["damping_eval"]["available"] is True
    assert metrics["damping_eval"]["exact_for_ansatz"] is True
    assert list(metrics["damping_eval"]["by_p"].keys()) == ["0", "0.001", "0.01", "0.05", "0.1"]
    assert metrics["damping_eval"]["by_p"]["0"]["iou"] == pytest.approx(metrics["test"]["iou"], abs=1e-6)

    summary_text = summary_path.read_text()
    assert "Quantum Analytical Depolarizing Damping (exact, legacy L=1) test metrics:" in summary_text
    # Ensure only one "Test Results:" block exists for analyze_results.py
    assert len(re.findall(r"Test Results:\s*\n", summary_text)) == 1


def test_federated_parser_accepts_quantum_damping_flags():
    parser = argparse.ArgumentParser()
    tc.add_common_args(parser, federated=True, quantum=True)
    args = parser.parse_args([
        "--quantum-damping-eval",
        "--quantum-damping-rates", "0", "0.001", "0.01", "0.05", "0.10", "0.75",
    ])
    cfg = tc.apply_common_args({"seed": 17, "dataset": "optical"}, args)
    assert cfg["quantum_damping_eval"] is True
    assert cfg["quantum_damping_rates"] == [0.0, 0.001, 0.01, 0.05, 0.1, 0.75]
