# Atomic spectra and independent equation checks

The finite-mass He calculation gives a maximum relative equation residual
of **0.512%** and a maximum pointwise difference of **0.529%** from the
[folded reference](../frequency_he_10000.csv) over 561 frequencies.
Both measurements use the same frozen solution. In Be, the second seed
puts the first pole within 0.54 cm⁻¹ of the measured level difference,
yet its relative residual at the peak is 57.73. This contrast makes the
spectroscopic and equation checks useful together.

![Unshifted He and Be spectra with equation defects](atoms.png)

The upper panels show the direct squared response norms. The vertical
markers are observed or evaluated line positions. The lower panels show
dimensionless residuals on different logarithmic scales. The He window
ends below ionization. The Be calculation extends to 0.45 Ha, with the
plot restricted to the first two resonances.

## Which quantities can be compared?

The [NIST He I](https://physics.nist.gov/PhysRefData/Handbook/Tables/heliumtable5.htm)
and [Be I](https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5.htm)
level tables identify ground-state singlet transitions to odd-parity
singlet P states. Subtracting levels avoids mixing air and vacuum
wavelengths. The [CODATA conversion and alpha particle mass](https://physics.nist.gov/cuu/Constants/Table/allascii.txt)
are 219474.63136314 cm⁻¹ per Ha and 7294.29954171 electron masses.
The first He transition also has a direct
[⁴He measurement](https://doi.org/10.1103/PhysRevLett.76.1216) of
171134.8936(58) cm⁻¹. The Be assignments follow the
[experimental compilation](https://doi.org/10.1063/1.555999).

A pole energy is a transition energy. A grid peak maximizes a sum
of broadened contributions and can fall at a different energy. For an
isotropic singlet ground state the length-gauge oscillator strength is
$f_n=2\omega_n |\langle n,M=0|D_z|0\rangle|^2$. This uses one axial
matrix element and sums over the final angular multiplet. The NIST
[selection rules and transition strengths](https://physics.nist.gov/Pubs/AtSpec/node17.html)
explain the distinctions between transition strengths and line
intensities. All peak heights below refer to $\eta=0.003$ Ha and the
unnormalized Lorentz kernel. They are numerical quantities, independent
of the detector response or populations in an emission experiment.

## Helium

| Transition | NIST Ha | Fixed nucleus Ha | ⁴He Ha | ⁴He minus NIST cm⁻¹ | Calculated ⁴He $f$ | Measured $f$ |
|---|---:|---:|---:|---:|---:|---:|
| 1s² → 1s2p | 0.77974796 | 0.77988128 | 0.77975889 | +2.40 | 0.27615 | 0.2700 ± 0.0076 |
| 1s² → 1s3p | 0.84843229 | 0.84857799 | 0.84844187 | +2.10 | 0.07344 | 0.0737 ± 0.0023 |
| 1s² → 1s4p | 0.87250499 | 0.87265470 | 0.87251415 | +2.01 | 0.02987 | |

The [absolute absorption measurements](https://doi.org/10.1103/PhysRevA.52.4451)
give the two quoted experimental strengths. Neither these strengths
nor the NIST levels enter the solve. The fixed-nucleus poles agree with
the differences between published nonrelativistic
[ground](https://www.nist.gov/publications/high-precision-hy-ci-variational-calculations-ground-state-neutral-helium-and-helium)
and [excited](https://doi.org/10.3390/atoms13080072) energies to within
$3\times10^{-8}$ Ha for this run. The smaller repeat has a maximum
difference of $7.4\times10^{-7}$ Ha across the same three poles.
This is a numerical comparison, without a rigorous uncertainty bound.

The fixed-nucleus offsets from NIST are +29.26, +31.98 and +32.86 cm⁻¹.
For ⁴He we solve for the ground and response again after adding the
[nuclear kinetic energy](https://arxiv.org/abs/1107.2150) in relative coordinates,

$$
 H_M=H_\infty-\frac{1}{2M}(\nabla_1+\nabla_2)^2 .
$$

This includes the cross derivative. The dipole of the neutral atom is
unchanged. Relativistic and radiative terms are absent. The remaining
offset exceeds the measurement uncertainty of the first line.

| Peak | Grid Ha | Five-group mean ± SE | Folded control | Relative equation residual |
|---|---:|---:|---:|---:|
| 1 | 0.77975 | 19,683.4 ± 7.2 | 19,713.4 | 0.5104% |
| 2 | 0.84850 | 4,903.9 ± 0.8 | 4,894.7 | 0.1636% |
| 3 | 0.87250 | 2,122.8 ± 0.8 | 2,117.4 | 0.0922% |
| 4 | 0.88375 | 1,343.4 ± 0.8 | 1,339.6 | 0.0632% |

SE measures integration scatter with the model and coefficients held
fixed. The [folded spectrum](../frequency_response.md) is a secondary
control assembled from discrete lines and continuum absorption. The
experimental tests above use line centers and strengths directly.

| Run on 0.75–0.89 Ha | Maximum residual | Mean absolute relative spectral error | Maximum spectral error | Within 2% |
|---|---:|---:|---:|---:|
| [Previous dense](results/he_dense.npz) | 26.31% | 0.992% | 4.021% | 454/561 |
| [Fixed nucleus](results/he_window.npz) | 0.512% | 1.837% | 4.936% | 342/561 |
| [Fixed repeat](results/he_window_repeat.npz) | 0.614% | 1.839% | 4.868% | 344/561 |
| [⁴He](results/he_recoil.npz) | 0.512% | 0.172% | 0.529% | 561/561 |
| [⁴He repeat](results/he_recoil_repeat.npz) | 0.614% | 0.164% | 0.531% | 561/561 |

### Numerical method

The [solver](atomic_window.py) uses the same exponential envelopes as
the [perimetric packet option](../../../docs/index.md#correlated-exponential-envelopes-and-atomic-validation)
with fixed initial phases and rates. Its scalar and response coefficients
are variational. This is a correlated exponential expansion in a single
hidden layer, related to [exponential variational calculations](https://doi.org/10.1103/PhysRevA.61.064503).
It needs no NES roots, GTO expansion or tabulated transition energies.

* For a central two-electron problem the integrated measure is
  $16\pi^2 r s t\,du\,dv\,dw$, with $r=u+w$, $s=v+w$, $t=u+v$.
  The average axial product of two vectors is one third of their dot
  product. Cartesian JAX differentiation tests the analytic action
  including recoil. The angular reduction is specific to two electrons.
* The scalar estimate uses 300 units and three shifted-action refinements.
  The ⁴He ground energy is −2.903304548 Ha. Its ground defect on the
  denser grid is 0.000687 Ha. The validation residual measures the
  equation with this approximate ground and source.
* For weighted columns $V$ and shifted actions $W=(H_M-E_0)V$, the
  [readout](../../../src/jaqmc_contrib_lit/residual_fit.py) conditions the
  stacked fields $[V, W-\bar\omega V]$ vertically, using the original rows
  a second time for small singular directions. The retained dimension
  is 921 of 1,024 for the main fit. Each complex vector minimizes
  $\|(W-zV)c-\Phi\|^2$ with $z=\omega+i\eta$. Validation evaluates this
  difference directly, including components outside the response span.
* Seed 3842 uses composite Gauss rules of orders 9 and 10 for fit and
  validation. The second grid expands the intervals by 15%. Five
  independent scrambled Sobol rules of 32,768 radial triples each also
  cover the unbounded octant. For ⁴He the worst individual scramble has
  a 0.524% residual or less. The independent grid and group mean norms
  differ by at most 0.129%. Seed 8453 changes the width to 896 and the
  orders to 8 and 9. These changes jointly test numerical sensitivity.
* [Pole extraction](atomic_lines.py) projects the Hamiltonian onto the real
  and imaginary parts of the frozen responses every 20th frequency.
  Only fit coordinates enter this calculation. Each reported pole has
  the largest projected contribution near its corresponding grid peak.
  The spectra and residuals above come from the original solutions.

## Beryllium and LiH

Be I uses the existing molecular solver with the
[neutral](checkpoints/be), [cation](checkpoints/be_ion) and
[dication](checkpoints/be_dication) networks. Each response has two
fits of 131,072 configurations and five validation groups of 65,536.
The full band has 1,201 points from 0.15 to 0.45 Ha. Residuals below
are dimensionless ratios with target 0.01.

| Be calculation | First pole Ha | First $f$ | Peak height | First residual | Second pole Ha | Second residual |
|---|---:|---:|---:|---:|---:|---:|
| [Seed 3842](results/be.npz) | 0.19477225 | 1.3664 | 388,024 | 79.18 | 0.27496901 | 7.19 |
| [Seed 8453](results/be_repeat.npz) | 0.19394443 | 1.3594 | 388,205 | 57.73 | 0.27476973 | 5.04 |
| [Perimetric, seed 3842](results/be_exp.npz) | 0.19496991 | 1.3693 | 388,459 | 82.08 | 0.27530184 | 8.21 |
| NIST | 0.19394200 | | | | 0.27423370 | |

[Irving et al., Table 1](https://astro1.panet.utoledo.edu/~ljc/bebak3.pdf#page=5)
report a beam-foil determination of $f=1.40\pm0.04$ for the first line
and list an earlier measurement of $1.34\pm0.05$. The two seed results
differ by 182 cm⁻¹ in energy despite similar strengths. The second seed
agrees closely with the measured line position, but the out-of-space
defect remains large.

A retrospective feasibility check takes a deliberately loose strength
of 1.29 at the first observed resonance. Its contribution alone would
give $L\ge 1.29/(2\omega\eta^2)=369526$. Reoptimizing any complex
coefficients at this frequency on the **mean validation metric**, with
the upper bound $\|\Phi\|^2/\eta^2$, gives minimum relative residuals
of 46.54, 45.50 and 47.01 in table order. This checks a hypothetical
intensity in each sampled span. It is conditional on the approximate
source and is not an experimental confidence bound.

The [LiH test](results/lih_exp.npz) keeps the previous 529 columns and
switches only the active packet parameterization. Its first peak remains
at 0.13300 Ha. Its residual rises from 20.24 to 21.99. Neither four-electron
case uses the two-electron angular reduction or the new direct row solve.
Changing the pair envelope alone leaves a large defect. No general
fixed-accuracy scaling claim follows from the helium benchmark.

## Reproduction

From the repository root with the LIT package and Matplotlib installed,
the following checks recompute line tables, verify the retained molecular
matrix products, and regenerate the plot.

```bash
d=contrib/lit/examples/closed_shell/all_electron
export OPENBLAS_NUM_THREADS=6
python "$d/atomic_lines.py"
python "$d/audit.py" be be_repeat be_exp lih_exp
python "$d/plot_atoms.py"
bash "$d/reproduce_atoms.sh" runs/atomic_comparison
```

The last command runs the calculations afresh in a separate directory.
The main ⁴He example took 164 s on CPU. The two Be seeds took about
127–131 s each on a single A100 with archived checkpoints. The
[ion](be_ion.yml) and [dication](be_dication.yml) checkpoints use
10,000 steps each. The archived neutral uses 5,000. Each compact
checkpoint retains the last 1,000 energy estimates used to set its energy.
