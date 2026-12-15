# JaQMC contributed LIT

Optional electric-dipole Lorentz integral transform workflows for JaQMC.

This is an experimental contributed package maintained independently from the
JaQMC core API. Install it from the workspace with:

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
```

The distribution registers `jaqmc lit run` through JaQMC's `jaqmc.apps`
contribution interface. Each completed frequency updates a CSV and a PNG of
the raw response. The final NPZ includes the spectrum and diagnostics.

The [He example](examples/he/README.md) scans the z response from 0.750 to
1.500 Ha at 0.001 Ha intervals with a fixed width of 0.01 Ha. The example
writes under `runs/he_lit` by default.

## Execution limits

LIT runs must use exactly one JAX process. Set `lit.parallel.mode=off` for a
single-device calculation or `lit.parallel.mode=local_devices` for one process
controlling multiple local devices. Multi-process and multi-host launches are
rejected before the workflow creates source pools, checkpoints, or spectrum
files.

Detailed usage and scientific assumptions are documented in `docs/index.md`.
