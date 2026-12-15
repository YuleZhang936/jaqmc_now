# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import csv
import logging
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from jaqmc_contrib_lit.cli import lit
from jaqmc_contrib_lit.spectrum import SpectrumPoint, SpectrumWriter
from upath import UPath


def test_spectrum_updates_after_each_point(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    writer = SpectrumWriter(UPath(tmp_path / "scan.npz"), points_per_axis=2)
    table = tmp_path / "scan.csv"
    plot = tmp_path / "scan.png"
    caplog.set_level(logging.INFO)
    first = SpectrumPoint(
        axis="z",
        omega_ha=0.75,
        eta_ha=0.01,
        signed_lit=10.0,
        broadened=0.1 / np.pi,
        signed_lit_standard_error=None,
        fidelity=0.98,
        reweight_ess_fraction=0.84,
        selected_iteration=20,
        executed_iterations=30,
        point_seconds=15.0,
        elapsed_seconds=90.0,
    )
    writer.write(first)
    assert "axis_remaining_s=15.0" in caplog.text
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["signed_lit_standard_error"] == ""
    original = plot.read_bytes()
    assert original.startswith(b"\x89PNG\r\n\x1a\n")

    writer.write(first._replace(omega_ha=0.751, signed_lit=-1, broadened=-0.01 / np.pi))
    assert "max_so_far_omega=0.75000000" in caplog.messages[-1]
    assert "axis_remaining_s=0.0" in caplog.messages[-1]
    assert plot.read_bytes() != original
    writer.write(first._replace(axis="x", signed_lit=3, broadened=0.03 / np.pi))
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["axis"] for row in rows] == ["z", "z", "x"]
    assert [float(row["signed_lit"]) for row in rows] == [10, -1, 3]
    assert not (tmp_path / "scan.npz").exists()


def test_scan_csv_matches_final_archive(tmp_path: Path) -> None:
    # A tiny untrained model exercises the output path without a ground-state job.
    result = CliRunner().invoke(
        lit,
        [
            "run",
            f"workflow.save_path={tmp_path}",
            "workflow.batch_size=8",
            "workflow.seed=1234",
            "system.module=atom",
            "system.symbol=H",
            "sampler.steps=1",
            "wf.ndets=1",
            "wf.hidden_dims_single=[4]",
            "wf.hidden_dims_double=[2]",
            "lit.axes=z",
            "lit.eta=0.01",
            "lit.omega.values=[0.375,0.376]",
            "lit.ground.allow_untrained=true",
            "lit.ground.burn_in=1",
            "lit.ground.energy=-0.5",
            "lit.source.center_override=0.0",
            "lit.source.burn_in=1",
            "lit.source.train_pool_batches=1",
            "lit.source.eval_pool_batches=2",
            "lit.source.distillation_iterations=1",
            "lit.solver.warm_start_omega=0.373",
            "lit.solver.warm_start_iterations=1",
            "lit.solver.iterations=1",
            "lit.continuation.iterations=1",
            "lit.continuation.step_fraction=0.000001",
            "lit.continuation.minimum_step=0.001",
            "lit.ansatz.determinants=1",
            "lit.ansatz.hidden_dims_single=[4]",
            "lit.ansatz.hidden_dims_double=[2]",
            "lit.ansatz.atomic_ground_parity_max_loss=0.99",
            "lit.ansatz.atomic_source_parity_max_loss=0.99",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    rows = np.genfromtxt(tmp_path / "lit_spectrum.csv", delimiter=",", names=True)
    with np.load(tmp_path / "lit_spectrum.npz") as raw:
        np.testing.assert_allclose(raw["continuation_omega"], [0.374, 0.375])
        np.testing.assert_allclose(rows["omega_ha"], [0.375, 0.376])
        for field in (
            "signed_lit",
            "broadened",
            "signed_lit_standard_error",
            "fidelity",
            "point_seconds",
            "elapsed_seconds",
            "executed_iterations",
        ):
            assert np.all(np.isfinite(rows[field]))
            np.testing.assert_allclose(rows[field], raw[field][0])
        np.testing.assert_array_equal(rows["executed_iterations"], [1, 1])
        assert np.all(rows["point_seconds"] > 0)
        assert np.all(
            np.diff(rows["elapsed_seconds"], prepend=0) >= rows["point_seconds"]
        )
        np.testing.assert_allclose(
            rows["broadened"], 0.01 * rows["signed_lit"] / np.pi, rtol=1e-6
        )
