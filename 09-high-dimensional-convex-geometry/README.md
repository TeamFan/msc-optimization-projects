# Isoperimetry and high-dimensional convex geometry

[Report](report/pgmo_report.pdf) · [Download PDF](https://github.com/TeamFan/msc-optimization-projects/raw/refs/heads/main/09-high-dimensional-convex-geometry/report/pgmo_report.pdf) · [LaTeX](report/pgmo_report.tex) · [Simulation](thin_shell_demo.py)

How tightly does the length of an isotropic random vector concentrate
around √n? The PGMO course report connects the thin-shell problem to
Bourgain's slicing problem and the KLS conjecture. It discusses the
bound Var(‖X‖²) ≤ Cn for isotropic log-concave vectors in
[Klartag and Lehec, *Thin-shell bounds via parallel coupling*](https://arxiv.org/abs/2507.15495).

## Numerical illustration

The simulation compares three uniform distributions on convex bodies
and a mixture of two Gaussians with different scales. All four examples
have identity covariance. The entries estimate Var(‖X‖²)/n.

| Distribution | n = 10 | n = 100 | n = 1,000 |
| --- | ---: | ---: | ---: |
| Cube | 0.79 | 0.80 | 0.80 |
| Ball | 0.29 | 0.039 | 0.004 |
| Simplex | 2.7 | 3.8 | 3.9 |
| Gaussian mixture | 8.6 | 60 | 563 |

The exact ratio for the cube is 0.8 and the simplex ratio tends to 4.
For the mixture, the difference between the component radii makes
Var(‖X‖²) grow quadratically with dimension. The [figure](results/thin_shell.png)
compares radial fluctuations and one-dimensional projections.

The following commands draw the figure and compile the report from
the course directory.

```bash
python thin_shell_demo.py
latexmk -cd -pdf report/pgmo_report.tex
```
