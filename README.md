# 🧠 Custom Neural Network: Multi-Layer Perceptron from Scratch for "Lemon" Car Detection

## 📌 About the Project

This project focuses on building a **Multi-Layer Perceptron (MLP) from scratch** using only NumPy and comparing it against PyTorch and scikit-learn implementations. The model is applied to the same "lemon car" prediction task — identifying problematic vehicles at auction.

The core achievement is implementing backpropagation manually, including forward pass, loss computation, and gradient updates for a neural network with a single hidden layer and customizable activation functions.

## 🎯 Key Results

| Model | Train Gini | Test Gini | Valid Gini |
|-------|-----------|----------|------------|
| **My MLP (cosine)** | 0.2095 | 0.2286 | **0.2223** 🏆 |
| My MLP (sigmoid) | 0.2205 | 0.2347 | 0.2188 |
| My MLP (ReLU) | 0.2187 | 0.2127 | 0.2044 |
| sklearn MLP | 0.1898 | 0.1534 | 0.1485 |
| **PyTorch MLP** | 0.6172 | 0.4327 | **0.4351** 🚀 |

> **🏆 Best custom model**: My MLP with `cosine` activation (Gini = 0.222)  
> **🚀 Best overall**: PyTorch MLP (Gini = 0.435) — benefits from Adam optimizer, dropout, and deeper architecture

## 🛠️ Project Structure

### 1. Data Preprocessing
The same preprocessing pipeline from the previous project:
- **One-Hot Encoding** for `WheelType`
- **Target Encoding** (with smoothing) for high-cardinality categorical features like `Model`, `SubModel`, `Trim`
- **Time-based split** into train/validation/test sets using `PurchDate`
- **MinMaxScaler** for feature normalization
- **Median imputation** for MMR price features

### 2. Custom MLP Implementation (`MLP` class)

Built entirely with NumPy, supporting:

| Component | Description |
|-----------|-------------|
| **Architecture** | 1 hidden layer with configurable size + sigmoid output |
| **Activation functions** | `sigmoid`, `ReLU`, `cosine` (with numerical derivative support for custom callable activations) |
| **Weight initialization** | Uniform distribution in [-0.1, 0.1], biases initialized to zero |
| **Loss function** | Manual Binary Cross-Entropy implementation |
| **Optimization** | Mini-batch Stochastic Gradient Descent |
| **Training features** | Batch shuffling, loss history tracking, progress logging |

**Key methods:**
- `fit(X, y, epochs, learning_rate)` — trains the network using backpropagation
- `predict_proba(X)` — returns class probabilities
- `predict(X)` — returns binary class predictions

### 3. Activation Functions Tested

| Activation | Formula | Notes |
|------------|---------|-------|
| **Sigmoid** | `1 / (1 + e^(-x))` | Classic activation, smooth gradients |
| **ReLU** | `max(0, x)` | Most popular in modern deep learning |
| **Cosine** | `cos(x)` | Experimental — showed best results among custom models! |

The class also supports **custom callable functions** as activation, with automatic numerical derivative calculation.

### 4. Comparison with Library Implementations

Three implementations were compared:

1. **My MLP** — Custom NumPy implementation
2. **sklearn MLP** — `MLPClassifier` with identical architecture (20 hidden neurons, logistic activation, SGD solver)
3. **PyTorch MLP** — Deep network with:
   - 100 hidden neurons (vs 20)
   - ReLU activation + Dropout (0.3)
   - Adam optimizer
   - BCEWithLogitsLoss
   - 200 epochs of training

## 📊 Analysis & Insights

### Why PyTorch outperformed custom implementations

| Factor | Custom MLP | PyTorch MLP |
|--------|-----------|-------------|
| Hidden size | 20 | **100** |
| Optimizer | SGD | **Adam** (adaptive learning) |
| Regularization | None | **Dropout (0.3)** |
| Loss function | Manual BCE | **BCEWithLogitsLoss** (numerically stable) |
| Epochs | 100 | **200** |

### Why cosine activation worked best among custom models

The cosine function introduces **periodic non-linearity**, which can capture cyclic patterns in the data that sigmoid and ReLU miss. While unusual for tabular data, it proved effective here — possibly because some features (like `VehYear` or price ratios) have non-monotonic relationships with the target.

### Custom vs sklearn comparison

My custom MLP consistently **outperformed sklearn's MLPClassifier** (Gini 0.222 vs 0.149). Possible reasons:
- Different weight initialization strategy
- Manual BCE implementation with different numerical properties
- Slightly different gradient computation in the output layer

## 💡 Key Learnings

Through this project, I gained deep understanding of:

1. **Neural network internals**: Implementing forward pass, backpropagation, and gradient updates manually solidified my understanding of how neural networks actually learn.

2. **Activation function mechanics**: Testing sigmoid, ReLU, and cosine revealed how different activation functions affect gradient flow and convergence speed.

3. **Loss function implementation**: Writing Binary Cross-Entropy from scratch required careful handling of numerical stability (clipping predictions to avoid `log(0)`).

4. **Framework comparison**: Understanding why PyTorch's Adam optimizer and built-in loss functions lead to better convergence than naive SGD.

5. **Debugging neural networks**: Tracking loss history, monitoring gradient magnitudes, and identifying when a model stops learning.

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/custom-mlp-lemon-cars.git
cd custom-mlp-lemon-cars

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook sk.ipynb