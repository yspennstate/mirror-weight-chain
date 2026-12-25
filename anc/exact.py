"""Exact ensemble average of the mirror-circuit echo: transfer matrix on the operator weight k in {0..N}.
T[k,k'] = sum_j P(j doubly occupied pairs | k) f^(2(k-j)) g^(k+k') P(Bin(k-2j,2/3) - Bin(j,4/9) = k'-k).
D_m = (T^L 1)_m ; mean signed weight-m parity = spam^m D_m ; return probability = 2^-N sum_m C(N,m) spam^m D_m."""
import numpy as np
from math import lgamma

def lchoose(n, k):
    return lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)

def binom(n, p):
    k = np.arange(n+1)
    lf = np.array([lchoose(n, i) for i in range(n+1)])
    return np.exp(lf + k*np.log(p) + (n-k)*np.log1p(-p))

def _b(n, p):
    if p in (0, 1):
        v = np.zeros(n+1); v[n if p == 1 else 0] = 1; return v
    return binom(n, p)

def transfer(N, f, g, ps=2/3, pd=4/9):
    """f: two-qubit Pauli eigenvalue, g: one-qubit memory eigenvalue per half layer pair (see the paper)."""
    n = N//2
    T = np.zeros((N+1, N+1))
    bs = [_b(s, ps) for s in range(N+1)]
    bd = [_b(j, pd) for j in range(n+1)]
    lf, lg = np.log(f), np.log(g)
    for k in range(N+1):
        base = lchoose(N, k)
        for j in range(max(0, k-n), k//2+1):
            s = k - 2*j
            pj = np.exp(lchoose(n, j) + lchoose(n-j, s) + s*np.log(2) - base)
            if pj < 1e-18:
                continue
            d = np.convolve(bs[s], bd[j][::-1])          # index i <-> k'-k = i-j
            lo = k - j
            kp = np.arange(lo, lo+len(d))
            T[k, lo:lo+len(d)] += pj*np.exp(2*(k-j)*lf + (k+kp)*lg)*d
    return T

def observables(N, L, f, g, spam, ms, ps=2/3, pd=4/9):
    T = transfer(N, f, g, ps, pd)
    v = np.ones(N+1)
    for _ in range(L):
        v = T @ v
    w = np.exp([lchoose(N, m) - N*np.log(2) for m in range(N+1)])
    return {m: float(spam**m*v[m]) for m in ms}, float(np.sum(w*spam**np.arange(N+1)*v))
