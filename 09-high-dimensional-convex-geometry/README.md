# Isoperimetry and high-dimensional convex geometry

[Read PDF](https://teamfan.github.io/msc-optimization-projects/convex-geometry.pdf) · [GitHub](report/pgmo_report.pdf) · [LaTeX](report/pgmo_report.tex) · [Simulation](thin_shell_demo.py)

For an isotropic random vector in dimension n, E‖X‖² = n. The thin-shell
problem concerns fluctuations of ‖X‖ around √n. The PGMO course report
relates this problem to slicing and the KLS conjecture using the bound
Var(‖X‖²) ≤ Cn for isotropic log-concave vectors in
[Klartag and Lehec, *Thin-shell bounds via parallel coupling*](https://arxiv.org/abs/2507.15495).

For the general Poincaré inequality, see the October 2026 preprint
by [Bizeul, Klartag and Lehec](https://arxiv.org/abs/2610.05474).

## Numerical illustration

The simulation compares three uniform distributions on convex bodies
and a mixture of two Gaussians with different scales. All four examples
have identity covariance. The entries estimate Var(‖X‖²)/n.

| Distribution | n = 10 | n = 100 | n = 1,000 |
| --- | ---: | ---: | ---: |
| Cube | 0.79 | 0.80 | 0.80 |
| Ball | 0.285 | 0.039 | 0.004 |
| Simplex | 2.7 | 3.8 | 3.9 |
| Gaussian mixture | 8.6 | 60 | 563 |

The exact ratio for the cube is 0.8 and the simplex ratio tends to 4.
For the mixture, the difference between the component radii makes
Var(‖X‖²) grow quadratically with dimension. The [figure](results/thin_shell.png)
compares radial fluctuations and one-dimensional projections.

Use `--no-plot` to print the estimates with NumPy alone.
The following commands draw the figure and compile the report from
the course directory.

```bash
python thin_shell_demo.py
latexmk -cd -pdf report/pgmo_report.tex
```
