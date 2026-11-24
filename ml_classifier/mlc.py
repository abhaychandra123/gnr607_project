"""Gaussian maximum likelihood classifier and k-means.

Each class is a multivariate normal N(mean, cov). A pixel x goes to the class with the
largest  -0.5 * log|cov| - 0.5 * (x - mean)^T cov^-1 (x - mean)  (equal priors).
"""

import math

import numpy as np


def cholesky(a):
    """Lower-triangular L with L @ L.T == a."""
    n = len(a)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = a[i, j] - L[i, :j] @ L[j, :j]
            L[i, j] = math.sqrt(s) if i == j else s / L[j, j]
    return L


def fit(x):
    """Gaussian model of the rows of x (n samples, d bands)."""
    mean = x.mean(axis=0)
    centred = x - mean
    cov = centred.T @ centred / (len(x) - 1)
    L = cholesky(cov)
    L_inv = np.zeros_like(L)
    for j in range(len(L)):  # invert the triangular factor by forward substitution
        L_inv[j, j] = 1 / L[j, j]
        for i in range(j + 1, len(L)):
            L_inv[i, j] = -(L[i, j:i] @ L_inv[j:i, j]) / L[i, i]
    return {"mean": mean, "cov": cov, "inv": L_inv.T @ L_inv, "logdet": 2 * np.log(np.diag(L)).sum()}


def log_likelihood(x, model):
    centred = x - model["mean"]
    return -0.5 * model["logdet"] - 0.5 * ((centred @ model["inv"]) * centred).sum(axis=1)


def classify(x, models):
    """Index of the most likely model for each row of x."""
    return np.argmax([log_likelihood(x, m) for m in models], axis=0)


def kmeans(x, k, iterations=50, seed=0):
    """Lloyd's k-means. Returns (centres, cluster of each row)."""
    centres = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
    for _ in range(iterations):
        cluster = np.argmin([((x - c) ** 2).sum(axis=1) for c in centres], axis=0)
        new = np.array([x[cluster == c].mean(axis=0) for c in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres, cluster
