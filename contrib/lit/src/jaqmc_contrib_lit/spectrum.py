# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Publish completed LIT observations as the serial scan advances."""

import csv
import logging
from io import BytesIO, StringIO
from typing import NamedTuple

from upath import UPath

logger = logging.LoggerAdapter(
    logging.getLogger(__name__), extra={"category": "response"}
)


class SpectrumPoint(NamedTuple):
    """One held-out measurement at a reported frequency."""

    axis: str
    omega_ha: float
    eta_ha: float
    signed_lit: float
    broadened: float
    signed_lit_standard_error: float | None
    fidelity: float
    reweight_ess_fraction: float
    selected_iteration: int
    executed_iterations: int
    point_seconds: float
    elapsed_seconds: float


def _publish(path: UPath, data: bytes) -> None:
    """Replace a local snapshot only after the new file is complete."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


class SpectrumWriter:
    """Keep the CSV and plot beside the final archive up to date."""

    def __init__(self, archive: UPath, points_per_axis: int) -> None:
        archive.parent.mkdir(parents=True, exist_ok=True)
        stem = archive.name.removesuffix(".npz")
        self.csv_path = archive.with_name(f"{stem}.csv")
        self.plot_path = archive.with_name(f"{stem}.png")
        self.points_per_axis = points_per_axis
        self.series: dict[str, list[SpectrumPoint]] = {}

    def write(self, point: SpectrumPoint) -> None:
        """Publish a completed point before optimization of the next frequency."""
        points = self.series.setdefault(point.axis, [])
        points.append(point)
        table = StringIO(newline="")
        writer = csv.writer(table)
        writer.writerow(SpectrumPoint._fields)
        for observations in self.series.values():
            writer.writerows(observations)
        _publish(self.csv_path, table.getvalue().encode())

        peak = max(points, key=lambda sample: sample.broadened)
        mean_seconds = sum(p.point_seconds for p in points) / len(points)
        logger.info(
            "axis=%s spectrum_point=%d/%d omega=%.8f signed_lit=%.9e "
            "broadened=%.9e fidelity=%.6f ess=%.3f "
            "max_so_far_omega=%.8f max_so_far_broadened=%.9e "
            "iterations=%d point_s=%.3f elapsed_s=%.3f axis_remaining_s=%.1f",
            point.axis,
            len(points),
            self.points_per_axis,
            point.omega_ha,
            point.signed_lit,
            point.broadened,
            point.fidelity,
            point.reweight_ess_fraction,
            peak.omega_ha,
            peak.broadened,
            point.executed_iterations,
            point.point_seconds,
            point.elapsed_seconds,
            mean_seconds * (self.points_per_axis - len(points)),
        )
        try:
            self._plot(point)
        except Exception:
            # A plotting failure must not discard an expensive response state.
            logger.exception("Could not refresh %s", self.plot_path)

    def _plot(self, point: SpectrumPoint) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(8, 4.5), dpi=150, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        ax = figure.subplots()
        for axis, points in self.series.items():
            ax.plot(
                [p.omega_ha for p in points],
                [p.broadened for p in points],
                ".-",
                color={"x": "#A84418", "y": "#6648B5", "z": "#006B72"}[axis],
                label=axis,
                linewidth=1.4,
                markersize=4,
            )
        ax.set_title("Dipole response", loc="left", weight="bold")
        ax.set_title(
            f"η = {point.eta_ha:g} Ha    {point.axis}  "
            f"{len(self.series[point.axis])} / {self.points_per_axis}",
            loc="right",
            fontsize=10,
        )
        ax.set_xlabel("Excitation energy ω (Ha)")
        ax.set_ylabel("Broadened response η L(ω) / π (a.u.)")
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        if len(self.series) > 1:
            ax.legend(frameon=False)
        image = BytesIO()
        canvas.print_png(image)
        _publish(self.plot_path, image.getvalue())
