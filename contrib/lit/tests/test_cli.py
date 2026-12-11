# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from click.testing import CliRunner
from jaqmc_contrib_lit.cli import lit

from jaqmc.app.cli import cli as jaqmc_cli


def test_lit_plugin_exposes_frequency_diagnostics():
    assert set(lit.commands) == {"run", "invert", "diagnose"}
    result = CliRunner().invoke(lit, ["diagnose", "--help"])
    assert result.exit_code == 0
    for command in ("collect", "solve", "enrich"):
        assert command in result.output


def test_he_example_configs_resolve_through_public_cli(caplog):
    config_dir = Path(__file__).parents[1] / "examples" / "he" / "config"
    runner = CliRunner()

    ground = runner.invoke(
        jaqmc_cli,
        ["molecule", "train", "--yml", str(config_dir / "ground.yml"), "--dry-run"],
    )
    spectrum = runner.invoke(
        jaqmc_cli,
        ["lit", "run", "--yml", str(config_dir / "lit.yml"), "--dry-run"],
    )
    inversion = runner.invoke(
        jaqmc_cli,
        ["lit", "invert", "--yml", str(config_dir / "invert.yml"), "--dry-run"],
    )

    assert ground.exit_code == 0, ground.output
    assert spectrum.exit_code == 0, spectrum.output
    assert inversion.exit_code == 0, inversion.output
    assert "minimum: 0.75" in caplog.text
    assert "determinants:" in caplog.text
    assert "pole_count: 1" in caplog.text
