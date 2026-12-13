# Active pairs in the LiH dipole response

At 3.0 bohr the first axial LiH maximum moves from 0.14725 to
0.13525 Ha. The [frozen-core CI control](../nes_molecules/lih_reference.csv)
has a maximum at 0.13100 Ha. The remaining shift of 0.00425 Ha exceeds
the Lorentz half-width of 0.003 Ha. The computed height **at 0.131 Ha**
is 30,151 against 103,192. The much closer heights of the separate
maxima alone would hide this discrepancy.

![Axial LiH response near the first peak and over the full band](pairs.png)

## Matched comparisons

The [active pair](../../../docs/index.md#correlated-active-pairs)
replaces the single-row neural features by a learned two-electron
function times a frozen dication wavefunction, antisymmetrized across
both spin blocks. The neutral and cation networks are identical across
the LiH runs. There is no excited-state seed. No control energies enter
training or the selection of the frequency shifts.

Every row uses two independent fits of 131,072 points each and five fresh
groups of 65,536 points. Heights are unnormalized grid maxima. Residuals
are relative to the source norm, expressed as ratios. The last column
is the sum of absolute spectral differences divided by the sum of
control values on the 351 coincident frequencies, without interpolation.

| Run | Peak 1 Ha / height | Peak 2 Ha / height | At 0.131 Ha | First residual | Relative L1 |
|---|---:|---:|---:|---:|---:|
| [Single row](results/lih_ext.npz) | 0.14725 / 90,620 | 0.22300 / 30,425 | 3,081 | 47.88 | 152.0% |
| [Active pair](results/lih_pair.npz) | 0.13800 / 91,524 | 0.22375 / 20,191 | 14,142 | 36.80 | 134.8% |
| [Pair sampling](results/lih_sample.npz) | 0.13800 / 92,195 | 0.22575 / 21,191 | 14,050 | 34.33 | 114.8% |
| [Pair sampling and cusp](results/lih_cusp.npz) | 0.13800 / 88,737 | 0.22375 / 22,693 | 13,459 | 40.48 | 134.8% |
| [Pair and local cation](results/lih_both.npz) | 0.13575 / 89,968 | 0.22150 / 21,637 | 26,146 | 27.72 | 97.2% |
| [Wider pair and local cation](results/lih_wide.npz) | 0.13525 / 89,176 | 0.22075 / 22,687 | 30,151 | 25.61 | 94.0% |
| Frozen-core CI | 0.13100 / 103,192 | 0.21500 / 16,037 | 103,192 | | |

Peak numbers indicate order on each curve. They do not establish line
identity. The finite CI spectrum has its own basis errors. None of the
new calculations passes the joint precision test.

* The first pair run uses the same sampled coordinates as the
  [single-row baseline](README.md). Its two fits place the first peak
  at 0.13350 and 0.14200 Ha. Pair sampling narrows this separation
  from 0.00850 to 0.00125 Ha and raises median effective sample size
  across 96 pair columns and five groups from 211 to 2,701. This is
  an amplitude diagnostic. The same neutral checkpoint gives an RMS
  defect of 0.108 and 0.161 Ha under the two proposals, so uncertainty
  in Hamiltonian integrals remains significant.
* Local cation features supplement 72 long-range modes in each of two
  angular channels with 96 fixed neural features. These runs use pair
  sampling with no cusp constraint. The wider network increases the
  trainable pair width from 96 to 256 with 100 Adam updates, 8,192
  pilot points and 16 shifts. The two first maxima from separate fits
  are 0.13300 and 0.13575 Ha. Increasing width also changes the
  initialization. The runs use one seed (3842) and share integration
  streams within each sampling scheme.
* The short-range cusp factor raises first-peak residuals in the matched
  two-electron controls from 1.04 to 1.32 on [He](results/he_cusp.npz)
  and from 1.38 to 5.62 on [H₂](results/h2_cusp.npz). It stays off by
  default. The two-electron controls use the smaller sample budget
  of the earlier `he_ext` and `h2_ext` runs.

## What the span can represent

The [constrained minimization](../../../docs/index.md#minimum-residual-at-a-specified-intensity)
uses the mean of five validation matrices. At the first control frequency
it minimizes the full relative equation residual over every complex
coefficient vector in the pooled span with squared norm within 2% of the
control height. This is a retrospective diagnostic on the sampled metric.
The optimized coefficients never enter the reported spectra.

| Span | First control Ha | Minimum residual |
|---|---:|---:|
| He dense | 0.77975 | 0.0921 |
| H₂ dense | 0.46825 | 1.0912 |
| LiH single row | 0.13100 | 24.7788 |
| LiH active pair | 0.13100 | 24.6080 |
| LiH pair sampling | 0.13100 | 21.3616 |
| LiH pair and local cation | 0.13100 | 20.4074 |
| LiH wider pair and local cation | 0.13100 | 20.1989 |

Reoptimizing separately on the five validation groups gives LiH wide
minima of 17.10, 20.06, 18.67, 17.28 and 19.63. The single shared
coefficient vector on the pooled metric faces a stronger constraint.
The desired residual is 0.01. At the calculated first peak the
out-of-space contribution alone is 25.54. A wider coordinate layer
still shares the same frozen spectator. Relaxation of that spectator
conditional on the active coordinates is a distinct missing freedom.

## Reproduction

From the repository root with the LIT package installed, these commands
check the archives and regenerate the figure.

```bash
d=contrib/lit/examples/closed_shell/all_electron
export OPENBLAS_NUM_THREADS=6
python "$d/audit.py" --pairs --feasibility
python "$d/audit.py" --feasibility he_dense h2_dense lih_ext
python "$d/plot_pairs.py"
```

The [dication checkpoint](checkpoints/lih_dication) holds the exact
weights, model configuration and final 1,000 training energies.
Training from [the input](lih_dication.yml) took about 149 s on one
A100 including initialization. The LiH response took 118 s for the
first pair run, 129 s with local cation channels and 175 s for the
wider pair. These costs exclude all parent training.

```bash
jaqmc molecule train --yml "$d/lih_dication.yml"
bash "$d/reproduce_pairs.sh" runs/correlated_pairs
python "$d/audit.py" --pairs --feasibility --collect runs/correlated_pairs
```

The first command is optional. The script loads the archived dication.
To change it, set `lit.packet.pair_checkpoint` to the new training
directory. Collection overwrites the seven example spectra. It computes
the five group minima before reducing the matrices for storage. The
mean-matrix minimization and the original direct norms and residuals
can be independently reconstructed from the compact archives.
