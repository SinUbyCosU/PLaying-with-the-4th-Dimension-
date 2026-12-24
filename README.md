# 4D Neural Activation Steering

## Overview

This experiment demonstrates artificial induction of 4D spatial displacement within a neural network by extracting and injecting a directional activation vector along the fourth dimension ($w$).

## Methodology

### 1. Extracting the 4D Displacement Vector

We compute the expected difference in hidden neural activations between two spatial states separated exclusively along the fourth dimension by a step size $\delta$:

$$
v_w = \mathbb{E}\left[h(x, y, z, w + \delta) - h(x, y, z, w)\right]
$$

Where:
* $h(x, y, z, w)$ is the network's internal activation vector at 4D coordinates $(x, y, z, w)$.
* $\delta$ is the displacement magnitude along the fourth dimension ($w$).
* $v_w$ is the resulting activation steering vector representing displacement along $w$.

### 2. Activation Injection

Without physically moving the simulated hand, we inject $v_w$ directly into the network's hidden state:

$$
h' = h + v_w
$$

Where:
* $h$ is the baseline hidden activation.
* $h'$ is the steered activation state.

## Summary

By adding $v_w$ directly to the hidden representations, this approach artificially induces the internal activation pattern associated with physical displacement along the fourth dimension without altering the input coordinates.
