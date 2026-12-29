# Loss of plasticity in neural networks

How long does a network take to learn a fresh task after it has already learned many others? The theory tracks the time needed to reach a target loss as the training history grows. The experiments ask how much a new task can improve under a fixed update budget.

## Theory

Start with the [working manuscript](theory/plasticity_setup.pdf) or [LaTeX source](theory/plasticity_setup.tex). The case studies give sufficient conditions for preserving learnability and examples where discrete updates attenuate gradients. In a two-dimensional linear construction, gradient flow and gradient descent have different long-run behavior. The assumptions differ across models.

- [Linear, radial and softmax attention examples](theory/plasticity_three_models_comparison_20261014.md) compare the role of fluctuations across tasks.
- [Deep linear scaling](theory/deep_linear_explicit_scaling_v3_report.md) records the width and history assumptions for a separate calculation.

These are working derivations. The accompanying research notes include AI-assisted derivation and checking. Internal cross-checks do not constitute independent peer review. The general results do not establish loss of plasticity in an arbitrary neural network. The manuscript uses the ICML 2026 LaTeX style, available separately.

## Permuted MNIST

The [screen](benchmark/REPORT_zh.md) crossed 48 configurations with three paired seeds and 100 sequential tasks. We evaluated learning on fresh permutations from copies of the trained state. Each row below is the highest mean in its group at the 512-gradient budget. Selection and reporting use the same screen.

| Group | Configuration | Fresh-task accuracy |
|---|---|---:|
| 30 candidates | Energy gate, b = 0.01 | 83.67% |
| 18 baselines | L2 Init, learning rate 0.01, coefficient 0.01 | 87.77% |

The detailed-balance-inspired candidates fell short of the strongest baseline. Counting gradient evaluations, attempted updates and elapsed optimization time gives different comparisons when a proposal can be rejected. See the [follow-up](benchmark/BUDGET_FOLLOWUP_zh.md) and [invariance argument](benchmark/large_budget_exact/STATIONARITY_SCOPE.md).

![Accuracy and learning curves for the optimizer screen](benchmark/combined/screen.png)

The [experimental protocol](benchmark/METHODS_AND_PROTOCOL.md) documents the external L2 Init dependency. The benchmark directory includes the training and analysis code and selected aggregate tables. To retrain, obtain MNIST and the pinned [L2 Init code](https://github.com/skumar9876/L2_Init/tree/3f86d26ff06c20a39c556dfc43a3ecd844d5c55e). The original data cache, intermediate histories and checkpoints are omitted.

## Check the archive

Recompute the three-seed means for all 48 rows and identify the best configuration within each group. Run from the repository root with Python 3.10 or later. The check uses the standard library and does not require a GPU.

```sh
python3 verify.py
```

The script checks the files listed in `SHA256SUMS` and the recorded measurements. Full training and independent proof review are outside the scope of this check.
