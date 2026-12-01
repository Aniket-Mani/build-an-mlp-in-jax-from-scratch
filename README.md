<div align="center">
  <img src="profile/hero.svg" alt="A six-stage JAX training path, from random key to parameter update" width="100%" />
</div>

# A multilayer perceptron, made of first principles

A compact implementation of a complete classifier in JAX. Follow the computation from explicit PRNG-key handling and parameter initialization through forward propagation, loss, autodiff, SGD, and prediction.

The guided scaffold is split into **21 small steps**. Each step exposes a piece of the training loop so the full model stays understandable.

## The path

`PRNG key → parameters → forward pass → cross-entropy → gradients → SGD update`

## What is implemented

- Explicit key splitting and reproducible synthetic data generation
- One-hot labels and functional parameter initialization
- Linear layers, ReLU, softmax, and log-softmax
- Cross-entropy, accuracy, and loss as a function of parameters
- Gradients with `jax.grad`, pure functional SGD updates, and a training loop
- Class prediction from the trained network

## Run

Install JAX for your platform using the [official installation guide](https://docs.jax.dev/en/latest/installation.html), then run:

```bash
python scaffold.py
```

## Implementation map

- `scaffold.py` — the 21-function learning path
- `model.py` — assembled MLP implementation
- `docs/` — supporting notes

The steps cover random-key operations, data preparation, parameter initialization, forward operations, loss, gradients, updates, training, and inference.

Built on exercises from [Deep-ML](https://www.deep-ml.com/).
