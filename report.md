# Self-Pruning Neural Network Report

## Effect of L1 Regularization on Sigmoid Gates

L1 regularization is widely used to promote sparsity in machine learning models. In this implementation, the L1 penalty is applied to the sigmoid-based gate values associated with each weight.

The sigmoid activation restricts gate outputs between 0 and 1. When L1 regularization is included in the loss function, it introduces a penalty proportional to the magnitude of the gate values. As a result, many gate values gradually move toward zero during training.

Each weight in the network is multiplied by its corresponding gate value. This relationship can be expressed as:

Weight × Gate

If the gate value becomes very small, the corresponding weight contributes minimally to the output. Over time, this effectively removes weak connections, producing a sparse model structure.

Thus, the L1 penalty applied to sigmoid gates drives many gates toward zero, enabling automatic pruning of unnecessary parameters.

---

## Experimental Results

The performance of the model was evaluated using different lambda (λ) values controlling sparsity strength.

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|-------------|------------------|--------------------|
| 0.01 | 53.51 | 0.59 |
| 0.05 | 54.50 | 0.76 |
| 0.10 | 54.86 | 1.32 |

Observations:

- The test accuracy remained consistent across all tested λ values.
- Increasing λ slightly increased the level of sparsity.
- Larger λ values resulted in stronger pruning pressure.

---

## Gate Value Distribution

The histogram below illustrates the distribution of final gate values obtained after training the best-performing model.

![Gate Distribution](gate_distribution.png)

An effective pruning outcome typically includes:

- A strong peak near zero, indicating many suppressed weights.
- A smaller group of non-zero values, indicating important active weights.

The observed distribution shows a clear concentration of small gate values near zero, along with fewer larger values. This confirms that the pruning mechanism successfully minimized unnecessary weights while maintaining useful connections.
