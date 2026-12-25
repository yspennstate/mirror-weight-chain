"""Exact finite-N chain for S of size one against the limit profile (limit by Monte Carlo over W)."""
import math, numpy as np
alpha, beta = 1.0, 0.25
rng = np.random.default_rng(14)
def G(x): return 5 * x / 3 - 8 * x * x / 9
M = 400000
k = np.ones(M, dtype=np.int64)
T = 34
for _ in range(T):
    k = k + rng.binomial(k, 2 / 3)
W = k * 0.6 ** T
def limit(theta):
    R = 45
    def psi(y, n=60):
        x = y * 0.6 ** n
        for _ in range(n):
            x = G(x)
        return x
    expo = np.zeros(M)
    y = psi(theta * W)                 # y_0
    for r in range(1, R + 1):
        yn = psi(theta * W * 0.6 ** r)
        expo += 2 * alpha * (yn - yn * yn / 2) + beta * (yn + y)
        y = yn
    v = np.exp(-expo)
    return v.mean(), v.std() / math.sqrt(M)
def binom_pmf(a, p):
    return np.array([math.comb(a, i) * p ** i * (1 - p) ** (a - i) for i in range(a + 1)])
def lg(a): return math.lgamma(a + 1)
def chain(N, L):
    n = N // 2
    f, g = math.exp(-alpha / N), math.exp(-beta / N)
    pa = [None] * (N + 1); pb = [None] * (n + 1)
    def pmf(a, p):
        i = np.arange(a + 1)
        lf = np.array([lg(x) for x in range(a + 1)])
        return np.exp(lg(a) - lf - lf[::-1] + i * math.log(p) + (a - i) * math.log(1 - p))
    T = np.zeros((N + 1, N + 1))
    T[0, 0] = 1
    for k in range(1, N + 1):
        ec = k * (k - 1) / (2 * (N - 1)); sd = math.sqrt(max(ec, 1))
        lo = max(0, k - n, int(ec - 9 * sd - 9)); hi = min(k // 2, int(ec + 9 * sd + 9))
        for j in range(lo, hi + 1):
            w = math.exp(lg(n) - lg(j) - lg(k - 2 * j) - lg(n - k + j) + (k - 2 * j) * math.log(2)
                         - (lg(N) - lg(k) - lg(N - k)))
            if w < 1e-15: continue
            a = pmf(k - 2 * j, 2 / 3); b = pmf(j, 4 / 9)
            c = np.convolve(a, b[::-1])         # index m <-> difference m - j
            kk = k + np.arange(len(c)) - j
            ok = (kk >= 0) & (kk <= N)
            T[k, kk[ok]] += w * f ** (2 * (k - j)) * g ** (k + kk[ok]) * c[ok]
    v = np.ones(N + 1)
    for _ in range(L):
        v = T @ v
    return v[1]
for N in (56, 128, 256, 512, 1024):
    L = round(math.log(N) / math.log(5 / 3))
    theta = (5 / 3) ** L / N
    ex = chain(N, L); li, se = limit(theta)
    print('N', N, 'L', L, 'theta %.3f chain %.5f limit %.5f se %.5f diff %.5f' % (theta, ex, li, se, ex - li), flush=True)
print('PROFDONE')
