# Electronic excited states

This experimental JaQMC contribution targets discrete excitation energies
within 1 mHa and oscillator strengths within 1% where the reference permits
that comparison.

The [research proposal in Chinese](docs/ionic-channels.md) describes how
to reuse neutral and ionic neural quantum states for highly excited states.
The current calculations below serve as baselines for testing that proposal.

## Reproduce the helium benchmark

From the repository root, run

```bash
uv sync --locked --group test --package jaqmc-contrib-excited
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=3
python contrib/excited/examples/window.py runs/excited/he --shift=-2.011
python contrib/excited/examples/refine_window.py runs/excited/refined runs/excited/he/seed-*.npz
python contrib/excited/examples/check_nodes.py runs/excited/refined/seed-*.npz
python contrib/excited/examples/score_atomic.py --first-n 6 runs/excited/refined/seed-*.npz
```

## Existing evidence

The [method and benchmarks](docs/index.md) cover two complementary experiments.
The [benchmark tables](benchmarks/) contain the reported observations.
Checkpoints and new measurements belong under `runs/excited/`.

* A three-state interior solve optimizes the readouts of 136 real-space
  features and then updates 96 nonlinear gates. The ground state has a
  separate optimization. The [initial](benchmarks/he_window.csv) and
  [refined](benchmarks/he_refined.csv) measurements, [projected node counts](benchmarks/he_nodes.csv)
  and ordered controls for [He](benchmarks/he_ordered.csv) and
  [Li⁺](benchmarks/li_ion_ordered.csv) use two-electron integration.
* A Cartesian NES workflow trains neural singlets with and without spatial
  symmetry constraints. [He, Be and molecular hydrogen](benchmarks/paired.csv)
  show that low energy errors alone cannot guarantee oscillator strengths.
  The [molecular CI comparison](benchmarks/h2_control.csv) is independent of
  the neural calculation.

Direct selection of high states in larger systems and computational cost
at fixed accuracy remain open questions.
