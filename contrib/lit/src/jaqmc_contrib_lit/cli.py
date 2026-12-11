# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry points for the optional LIT package."""

from pathlib import Path

import click

from jaqmc.utils.cli import make_cli


@click.group(help="Electric-dipole Lorentz integral transform workflows.")
def lit() -> None:
    """Run and postprocess LIT calculations."""


@lit.add_command
@make_cli(name="run", help="Compute a molecular electric-dipole LIT spectrum.")
def run_lit(configs, dotlist, dry_run: bool) -> None:
    from jaqmc_contrib_lit.workflow import LITWorkflow

    workflow = LITWorkflow.from_config(configs, dotlist)
    workflow.initialize_runtime(dry_run)
    workflow(dry_run)


@lit.add_command
@make_cli(name="invert", help="Fit saved raw LIT archives on the CPU.")
def invert_lit(configs, dotlist, dry_run: bool) -> None:
    from jaqmc_contrib_lit.postprocess import LITInversionPostprocessor

    postprocessor = LITInversionPostprocessor.from_config(configs, dotlist)
    postprocessor.logging.apply()
    postprocessor(dry_run)


@lit.group()
def diagnose() -> None:
    """Compare molecular responses on a frozen frequency-trained space."""


@diagnose.command(name="collect")
@click.argument("run", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output", type=click.Path(file_okay=False, path_type=Path))
@click.option("--seed", type=int, default=73141, show_default=True)
@click.option("--repeats", type=click.IntRange(min=2), default=4, show_default=True)
@click.option("--gradients", type=click.IntRange(min=0), default=4, show_default=True)
def collect_frequency(
    run: Path, output: Path, seed: int, repeats: int, gradients: int
) -> None:
    """Draw independent fits at one and four times the original fit budget."""
    import jax

    from jaqmc_contrib_lit.frequency_pools import collect

    with jax.enable_x64():
        collect(run, output, seed, repeats, gradients)


@diagnose.command(name="solve")
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
def diagnose_frequency(directory: Path) -> None:
    """Compare four coefficient choices on the saved blind groups."""
    from jaqmc_contrib_lit.frequency_diagnostics import compare

    compare(directory)


@diagnose.command(name="enrich")
@click.argument("run", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output", type=click.Path(file_okay=False, path_type=Path))
@click.option("--seed", type=int, default=83141, show_default=True)
@click.option("--heads", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--steps", type=click.IntRange(min=1), default=500, show_default=True)
def enrich_frequency(
    run: Path, output: Path, seed: int, heads: int, steps: int
) -> None:
    """Compare ordinary and residual-guided extensions at matched update counts."""
    import jax

    from jaqmc_contrib_lit.frequency_enrichment import enrich

    with jax.enable_x64():
        enrich(run, output, seed, heads, steps)
