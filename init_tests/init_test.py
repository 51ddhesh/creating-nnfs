# NOTE: This file was made to test the proper working of `numpy`
'''
    Low rank matrix approximation with SVD
'''

import numpy as np

np.random.seed(1337)   
m, n = 25, 20

A = np.random.randn(m, n)

# Get the SVD (A = U Σ Vᵀ)
U, S, Vt = np.linalg.svd(A, full_matrices=False)

# Choose k rank approximation
k = 5
U_k = U[:, :k]
S_k = np.diag(S[:k])
Vt_k = Vt[:k, :]

# Find the low-rank approximation of A
A_k = U_k @ S_k @ Vt_k

# Frobenius Norm
error_norm = np.linalg.norm(A - A_k, 'fro')
total_norm = np.linalg.norm(A, 'fro')
relative_error = error_norm / total_norm

# Energy retained (ratio of squared singular values)
energy = np.sum(S[:k] ** 2 / np.sum(S ** 2))

print(f'Original Matrix Shape: {A.shape}')
print(f'Low-rank approx Shape: {A_k.shape}')
print(f'Frobenius Norm Error: {error_norm:.6f}')
print(f'Relative Error: {relative_error:.4%}')
print(f'Energy retained: {energy:.4%}')
print(f'Actual rank of A_K = {np.linalg.matrix_rank(A_k)}')
print(f'Top-10 singular values: \n{S[:10]}')
