# MCMC Sampling for Statistical Mechanics

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains Python implementations of Markov Chain Monte Carlo (MCMC) methods, specifically utilizing the Metropolis-Hastings algorithm. The code is designed to perform numerical sampling of continuous probability distributions commonly encountered in statistical mechanics and kinetic theory.

Currently, the primary script demonstrates sampling from:
1. A Standard Normal Distribution (as a baseline validation).
2. The **Maxwell-Boltzmann Distribution**, which describes particle speeds in idealized gases.

## Physics Context
In materials science and computational physics, generating accurate microstates is essential for kinetic simulations. The Maxwell-Boltzmann distribution for particle velocity $v$ is given by:

$$f(v) = \sqrt{\frac{2}{\pi}} \frac{v^2}{\delta^3} e^{-\frac{v^2}{2\delta^2}}$$

Where $\delta$ relates to the thermodynamic temperature and particle mass ($\delta = \sqrt{k_B T / m}$). This repository demonstrates how to effectively sample this non-uniform distribution using purely stochastic Markov chains without relying on inverse transform sampling.

## Key Features
* **Modular Design:** Core mathematical kernels are separated from the MCMC logic for easy extension to other distributions (e.g., Gibbs, Bose-Einstein).
* **Modern NumPy Standards:** Utilizes `np.random.default_rng()` for robust, artifact-free pseudo-random number generation.
* **Type Hinting & PEP 8:** Code is statically typed and formatted for readability and production-readiness.

## Dependencies
* `numpy`
* `matplotlib`

## Author
**Felipe Longaray Kadel**
*Materials Engineering Undergraduate - UFRGS*
* felipe.longaray@ufrgs.br
