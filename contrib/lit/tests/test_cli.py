# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from click.testing import CliRunner
from jaqmc_contrib_lit.cli import lit

from jaqmc.app.cli import cli as jaqmc_cli


def test_lit_plugin_exposes_only_run_and_invert_commands():
    assert set(lit.commands) == {"run", "invert"}
    result = CliRunner().invoke(lit, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "invert" in result.output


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
    nes = runner.invoke(
        jaqmc_cli,
        ["lit", "run", "--yml", str(config_dir / "nes.yml"), "--dry-run"],
    )
    second = runner.invoke(
        jaqmc_cli,
        [
            "lit",
            "run",
            "--yml",
            str(config_dir / "nes_second.yml"),
            "lit.nes.projection=singlet_odd",
            "--dry-run",
        ],
    )
    inversion = runner.invoke(
        jaqmc_cli,
        ["lit", "invert", "--yml", str(config_dir / "invert.yml"), "--dry-run"],
    )

    assert ground.exit_code == 0, ground.output
    assert spectrum.exit_code == 0, spectrum.output
    assert nes.exit_code == 0, nes.output
    assert second.exit_code == 0, second.output
    assert "projection: singlet_odd" in caplog.text
    assert "second_order_columns: [512, 1024, 2048]" in caplog.text
    assert inversion.exit_code == 0, inversion.output
    assert "method: nes_vmc" in caplog.text
    assert "points: 1201" in caplog.text
    assert "minimum: 0.75" in caplog.text
    assert "determinants:" in caplog.text
    assert "pole_count: 1" in caplog.text
