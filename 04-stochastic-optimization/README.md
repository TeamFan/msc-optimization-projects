# Stochastic optimization for multinomial logistic regression

[Read PDF](https://teamfan.github.io/msc-optimization-projects/mnist-optimization.pdf) · [GitHub](report/stochastic_opt_report.pdf) · [LaTeX](report/stochastic_opt_report.tex) · [Training curves](results/curves.csv) · [Paired test results](results/paired_mnist.csv)

A bias-free softmax classifier fits a 784 × 10 coefficient matrix on [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).
Each method uses the analytic gradient and incorporates the ridge penalty
before computing any adaptive moments.

## Validation and stopping

The [validation runs](results/summary_20260125_130540.json) use 48,000 training and 12,000 validation images.
The [search history](results/tuning_history_20260125_130540.json) gives
the score for every parameter pair. The [epoch records](results/training_results_20260125_130540.json)
give the losses, accuracies and elapsed times for the selected settings.
The 65 coarse and 75 fine trials all reached their respective budgets of
15 and 30 epochs. A separate validation run retains the first best checkpoint
and stops after eleven consecutive epochs without a higher score.

| Method | Step size | Penalty | Best validation accuracy | Epoch | First epoch at 91.5% |
|---|---:|---:|---:|---:|---:|
| SGD | 0.31623 | 0 | 91.69% | 38 | 5 |
| Adam | 0.001 | 0 | 91.99% | 19 | 6 |
| Adagrad | 0.1 | 0 | 92.08% | 20 | 2 |

## Test experiment

All methods start from identical weights within each seed and use the same
shuffle stream. Each fit processes 1.8 million example gradients on the full
60,000-image training set. SVRG uses half the passes for snapshots. The
[paired contrasts](results/paired_differences.csv) resample both seeds and
the 10,000 test images.

| Method | Final test accuracy | Averaged test accuracy | Averaged cross-entropy |
|---|---:|---:|---:|
| SGD | 92.346% | 92.618% | 0.2712 |
| Adam | 92.642% | 92.711% | 0.2690 |
| Adagrad | 92.695% | 92.674% | 0.2709 |
| SVRG | 92.589% | 92.524% | 0.2714 |

Averaging raises mean SGD accuracy by 0.272 percentage points across seeds
42–51. Its seed standard deviation falls from 0.258 to 0.029 points.
The paired interval for averaged Adam minus averaged Adagrad is
[−0.043, 0.121] points.

## Reproduction

From this directory, use the dependencies in [requirements.txt](../requirements.txt).
The first command downloads the MNIST archives to `data/MNIST/raw` and
runs model selection. The NumPy programs also accept `--raw PATH` pointing
to those four compressed IDX files.

```bash
python stochastic_opt_code.py
python numpy_training.py
python paired_mnist.py
python -m unittest test_mnist
python curves.py
latexmk -cd -pdf report/stochastic_opt_report.tex
```

`numpy_training.py` compares the recorded trials with a single-precision
CPU implementation. It follows the small-array [permutation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/TensorFactories.cpp)
and [sampler](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/sampler.py)
conventions. Five large-step trials give different counts in the two
implementations. All grid winners and the 110 training and validation
accuracy pairs agree. `curves.py` reads the recorded training JSON by
default and accepts another run through `--source`.
