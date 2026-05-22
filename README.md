# TSAR

This repository is the official implementation of "Robust Principal Component Analysis for Tensor with Noise: Extracting Low-Rank and Sparse Structure from Imperfect Data" (submitted to CIKM 2026).

## Abstract

Robust tensor decomposition is a fundamental tool for recovering latent multiway structure from corrupted high-dimensional data. While prior Tensor Robust PCA (TRPCA) methods have largely focused on the idealized model which presumes the data consists solely of a low-rank structure and sparse outliers, real measurements often contain both sparse gross corruptions and small but dense noise. Motivated by this practical setting, we study robust tensor recovery under a mixed corruption model where the data is composed of the underlying low-rank component, sparse corruptions, and dense noise.

We propose TSAR, a noise-aware and rank-adaptive TRPCA framework designed for robust tensor recovery. TSAR addresses the limitations of existing methods through a cohesive integration of residual-aware modeling and factor-spectral rank adaptation. Unlike prior methods limited by the hard equality constraint and specific structural assumptions, TSAR adopts a residual-based CP formulation. This leaves dense perturbations in the residual rather than forcing them into the low-rank or sparse component, while maintaining universality across diverse tensor modalities. Furthermore, we characterize a "factor-spectral gap" in factor matrices as a distinct signature of model over-parameterization. Leveraging this insight, we introduce a robust rank-adaptive mechanism that infers intrinsic model complexity, effectively eliminating the need for manual rank tuning. Extensive experiments demonstrate that Tsar achieves superior recovery accuracy, reliable rank discovery, and competitive scalability in imperfect environments.

## Prerequisites

Our code requires Tensor Toolbox (available at https://gitlab.com/tensors/tensor_toolbox).
