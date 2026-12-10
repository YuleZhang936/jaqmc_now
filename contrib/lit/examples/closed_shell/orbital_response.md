# Frozen FermiNet orbital response on four closed-shell systems

The zero-update orbital space produced bright Ritz peaks on all four grids.
Their locations and strengths failed the independent refit and rank controls.
At the target half-width of 0.003 Ha, none of the 6,344 grid points passed
the two development accuracy tests. Those tests apply to all polarizations.
The nonlinear expansion and final blind test therefore did not run on
these systems.

All frequencies were spaced by 0.00025 Ha. The two matrix fits used 65,536
and 131,072 configurations. A separate 65,536-configuration development
sample, shared by the two fits and both nested spaces, supplied the
stationary spectrum and strong residual. He used ground step 49,999 and
$E_0=-2.90370140$ Ha. H₂, Li⁺ and Be used step 4,999, with offsets
−1.17446684, −7.27983993 and −14.66697962 Ha. H₂ was aligned with the
$z$ axis at 1.4 bohr. Each real ground checkpoint had 16 full determinants
and final single-electron width 64. External spectra enter only in the
post-run comparison.

## Spectral accuracy

The table gives the independent stationary $L_z$, without the $\eta/\pi$
factor. “Det.” uses the 19-dimensional source and determinant space with
131,072 fit samples. The two orbital columns share the physical basis and
differ in the sample used to estimate its projected matrices. The quoted
standard error measures development-sample variation at fixed coefficients.

| System | Frequency (Ha) | Det. | Orbital, 65,536 | Orbital, 131,072 ± SE | Reference |
|---|---:|---:|---:|---:|---:|
| He, first line | 0.77975 | 4.58 | 114,665 | 1,636 ± 148 | 19,713 |
| He, second line | 0.84850 | 7.18 | 2,141 | −465 ± 53 | 4,895 |
| He, continuum | 0.95000 | 21.31 | 291,755 | 291 ± 46 | 932 |
| H₂, first line | 0.46875 | 162.3 | 462 | 5,581 ± 115 | ≈107,000 |
| Li⁺, first line | 2.28650 | 0.37 | −1.13 | 97.0 ± 4.7 | ≈11,099 |
| Be, first line | 0.19400 | 99.2 | −237,840 | −463,190 ± 33,287 | ≈393,000 |

The helium reference is the complete folded discrete and continuum
spectrum. The H₂, Li⁺ and Be reference entries are independent single-line
contributions. Higher excitations and continuum intensities in these three
systems lack an external benchmark in this experiment.
[Reference definitions and original sources](README.md#four-system-controls-with-100-updates)

## What increasing the sample count did for He

Two more coefficient fits used 262,144 and 524,288 new configurations, the
same ground state, frozen source center, numerical threshold and development
configurations. At the three listed frequencies the 524,288 fit gave
**−7,205 ± 1,048, 214 ± 14 and −9.1 ± 12.3**. The positive norm spectra
there were 2,387, 89.2 and 29.6. Negative stationary values indicate failure
of the approximate response. Absolute relative errors on the full He grid
had medians of 157.8% at 131,072 and 98.0% at 524,288. Respectively 13 and
1 of the 1,201 points agreed with the folded reference to within 2%.
A pointwise match alone gives no evidence for a stable line.

For each refit, the following table lists the retained rank under the
nominal $10^{-8}$ cutoff. The drift column is the range of absolute
changes of the matched bright peak centers. The position target was
0.000125 Ha. The last column gives the worst-polarization residual of
minimum-residual coefficients across the diagnostic frequencies, assessed
on independent chains held out from their least-squares fit.

| System | Frequencies | Rank, first → second fit | Peak drift (Ha) | Held-out minimum-residual range |
|---|---:|---:|---:|---:|
| He | 1,201 | 2,508 → 2,552 | 0.000919–0.0465 | 61.3–88.5% |
| H₂ | 1,201 | 3,276 → 3,310 | 0.0863–0.2317 | 53.9–100.5% |
| Li⁺ | 2,801 | 2,203 → 2,260 | 0.0562–0.4386 | 61.3–85.0% |
| Be | 1,141 | 7,860 → 7,919 | 0.000093–0.1494 | 128.9–159.4% |
| He, larger fits | 1,201 | 2,578 → 2,591 | 0.00253–0.2870 | 61.4–88.6% |

The three matched He clusters changed in dipole-strength tensor by
89.5–110.3% in the standard comparison, against a 2% target. At 131,072
samples, changing the rank threshold from $10^{-6}$ to $10^{-10}$
moved the retained dimension from 1,316 to 3,562. The ground and source
identities held numerically. For every system the complete fitted dipole
sum agreed with the fitted physical source Gram matrix to relative error
below $3\times10^{-14}$.

On the He diagnostic frequencies the standard refit's Galerkin residual
was 922–13,404% on the same held-out half. Changing the coefficients
reduced this to 61–89%. The target is 1%. The lowest refit Ritz value
was −0.03231 Ha, with squared ground overlap 0.995 on the independent
sample. Its independent direct and integration-by-parts energies were
0.03495 and 0.06112 Ha, with a paired difference standard error of
0.01592 Ha. The three bright representative roots had independent
energy defects of about 1.26–1.28 Ha. Such roots supply no resolved
excitation assignment at the requested width.

A separate source check remeasured the electronic position sum on the
held-out configurations. For Be its $x$ component was −0.0198 ± 0.0116
bohr, while the frozen guide-based estimate used in both fits was −0.1849
bohr. Its $z$ components were 0.0030 ± 0.0183 and 0.0027 bohr, respectively.
The quoted error describes only the independent remeasurement. All spectra
and residuals above use the original center. The variation in $x$ is a
separate source uncertainty for the three-polarization Be calculation.

![He stationary transforms and independent equation residuals for two sample counts](orbital_he.png)

[Full grid data for both nominal spaces and the larger He calculation](orbital_results.csv)

## Cost and reproduction

A single 40 GB NVIDIA A100 was used at a time. Times below include
compilation and reading the existing ground checkpoint. “Prepare” includes
calibration, both fits, eigensolves at all three cutoffs, and drawing the
development sample. Sampling and field columns are portions of preparation.
“Check” includes the full-grid and selected-frequency development
diagnostics. The times exclude ground-state training and queueing.

| System | Sampling (s) | Weighted fields (s) | Prepare (s) | Check (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| He | 18.5 | 7.4 | 79.6 | 53.0 | 132.6 |
| H₂ | 18.3 | 6.6 | 92.1 | 45.1 | 137.2 |
| Li⁺ | 18.6 | 7.3 | 79.3 | 46.5 | 125.8 |
| Be | 43.7 | 21.7 | 528.7 | 208.2 | 736.9 |

The larger He refit pair and its development checks took a further 144.9 s
using the saved development sample. The first Be diagnostic exceeded device
memory during a QR transpose. Fusing the factor extraction and limiting
the QR row block to 4,096 completed the calculation on the same GPU. The
table reports the successful path. Scheduler elapsed time for the initial
five jobs, including launch, larger He and the failed attempt, totaled
1,405 s (0.390 single-GPU hours). Peak scheduler-reported host memory was
16.0 GiB across these jobs.

An additional complete public CLI run of He with seed 3842 took 127.4 s
(response wall time), with a JAX-reported peak of 1.82 GiB of allocated
device memory and a process-reported host peak of 5.36 GiB. The independent
stationary spectrum agreed with the split workflow to a relative Euclidean
difference of $1.03\times10^{-8}$. The largest pointwise difference was
0.0048, below $10^{-6}$ times the corresponding development standard error.
The additional job took 133 scheduler seconds, bringing all six jobs to
1,538 s (0.427 single-GPU hours). The Be job has no recorded peak device
allocation. The final He development sample had importance-weight effective
sample sizes of 39,947 for the ground norm and 24,810–24,958 for the
three dipole norms. These describe the weights and exclude chain
autocorrelation.

The following commands use the existing example checkpoint layout. The
reference ground-generation commands are in the accompanying benchmark.
[Ground configurations and commands](README.md#reproduction)

~~~bash
ex=contrib/lit/examples/closed_shell
for system in he h2 li be; do
  jaqmc lit run --yml "$ex/response.yml" --yml "$ex/$system.yml" \
    lit.method=orbital_tangent workflow.save_path="runs/orbital/$system"
done
~~~

The four benchmark grids and $z$ output axis are set in these YAML files.
`orbital_fit.npz` and `orbital_refit.npz` contain the frozen Ritz vectors,
dipoles and pole energies. The four development archives contain the
full measured tensors, independent Ritz defects, overlaps, selected
minimum-residual coefficients and energy cross-checks.
