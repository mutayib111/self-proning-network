# Self-Pruning Neural Network on CIFAR-10

## Overview

This project implements a self-pruning neural network using PyTorch. The network introduces learnable gate parameters that control whether individual weights remain active during training.

Unlike traditional pruning methods that remove weights after training, this model learns to suppress unnecessary connections automatically. Sparsity is encouraged using L1 regularization applied to sigmoid gate values.

The model is trained on the CIFAR-10 dataset to evaluate the relationship between classification accuracy and model sparsity.

---

## Objectives

The primary goals of this project are:

- Build a custom prunable linear layer
- Introduce learnable gating parameters
- Apply L1 regularization to encourage sparsity
- Train a neural network on CIFAR-10
- Evaluate model accuracy
- Measure sparsity levels
- Visualize the distribution of gate values

---

## Model Architecture

The network is designed as a Multi-Layer Perceptron (MLP) composed of prunable linear layers.

Architecture:

Input Layer: 3072 neurons  
Hidden Layer 1: 512 neurons  
Hidden Layer 2: 256 neurons  
Output Layer: 10 neurons  

ReLU activation functions are used between hidden layers.

Each prunable layer multiplies its weights with sigmoid gate values:

Weight × Sigmoid(Gate Score)

If a gate value approaches zero, the corresponding weight becomes inactive.

---

## Training Setup

Dataset: CIFAR-10

Training Configuration:

- Optimizer: Adam
- Learning Rate: 0.001
- Epochs: 20
- Batch Size: 128

Lambda (λ) values tested:

- 0.01
- 0.05
- 0.10

Lambda controls the strength of sparsity regularization.

---

## Evaluation Metrics

Two evaluation metrics were used:

### Test Accuracy

Accuracy (%) =
Correct Predictions / Total Predictions × 100

### Sparsity Level

A parameter is considered pruned if:

Gate value < 1e-2

Sparsity (%) =
(Number of pruned weights / Total weights) × 100

---

## Results

| Lambda | Test Accuracy (%) | Sparsity (%) |
|--------|-------------------|---------------|
| 0.01 | 53.51 | 0.59 |
| 0.05 | 54.50 | 0.76 |
| 0.10 | 54.86 | 1.32 |

Observations:

- Accuracy remained stable across lambda values.
- Increasing lambda slightly increased sparsity.
- The pruning mechanism functioned consistently.

---

## Gate Distribution

The following figure shows the distribution of gate values after training.

![Gate Distribution](gate_distribution.png)

The histogram shows that many gate values moved toward zero, while some remained larger, indicating active connections.

---

## Project Structure

self-pruning-network/

self_pruning_network.py  
README.md  
report.md  
gate_distribution.png  

---

## How to Run

Install dependencies:

pip install torch torchvision matplotlib numpy

Run the script:

python self_pruning_network.py

The script will:

1. Download CIFAR-10 dataset  
2. Train the model  
3. Evaluate performance  
4. Compute sparsity  
5. Generate histogram  

---

## Conclusion

This project demonstrates how L1 regularization applied to sigmoid gate values enables automatic pruning during training. The model successfully suppresses unnecessary weights while maintaining consistent classification performance.

---
