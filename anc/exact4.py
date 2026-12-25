"""Exact checks of Theorem 3.1, Proposition 3.2 and Theorem 4.1 without the path argument.

N = 4 qubits. The average over the one-qubit gates of a layer is taken over the 24 one-qubit Cliffords
(exact for second moments), from the innermost layer outwards, on the full 256 x 256 Pauli transfer matrix
of the noisy mirror circuit. usage: python exact4.py"""
import itertools, math
import numpy as np

N = 4

def chain_T(N, f, g, p1=2 / 3, p2=4 / 9):
    n = N // 2
    T = np.zeros((N + 1, N + 1))
    bp = lambda a, q: np.array([math.comb(a, i) * q ** i * (1 - q) ** (a - i) for i in range(a + 1)])
    B1 = [bp(a, p1) for a in range(N + 1)]
    B2 = [bp(a, p2) for a in range(n + 1)]
    for k in range(N + 1):
        for j in range(max(0, k - n), k // 2 + 1):
            pj = math.comb(n, j) * math.comb(n - j, k - 2 * j) * 2 ** (k - 2 * j) / math.comb(N, k)
            v = np.convolve(B1[k - 2 * j], B2[j][::-1])          # index i <-> change i - j
            lo = k - j
            kk = np.arange(lo, lo + len(v))
            T[k, kk] += pj * f ** (2 * (k - j)) * g ** (k + kk) * v
    return T


P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def cliffords():
    H = np.array([[1, 1], [1, -1]]) / 2 ** .5
    S = np.diag([1, 1j])
    found, frontier = {}, [np.eye(2)]
    while frontier:
        U = frontier.pop()
        R = np.array([[np.trace(a @ U @ b @ U.conj().T).real / 2 for b in P1] for a in P1]).round(12)
        key = tuple(R.astype(int).ravel())
        if key in found:
            continue
        found[key] = R
        frontier += [H @ U, S @ U]
    return list(found.values())


CL = cliffords()
assert len(CL) == 24
strings = list(itertools.product(range(4), repeat=N))


def on(q, R):
    return np.kron(np.kron(np.eye(4 ** q), R), np.eye(4 ** (N - 1 - q)))


ONQ = [[on(q, R) for R in CL] for q in range(N)]


def pstring(s):
    M = np.eye(1)
    for a in s:
        M = np.kron(M, P1[a])
    return M


PS = [pstring(s) for s in strings]


def rzz(a, b):
    zz = pstring(tuple(3 if i in (a, b) else 0 for i in range(N)))
    U = math.cos(math.pi / 4) * np.eye(2 ** N) - 1j * math.sin(math.pi / 4) * zz
    out = np.zeros((4 ** N, 4 ** N))
    for j, P in enumerate(PS):
        Q = U @ P @ U.conj().T
        for i, P2 in enumerate(PS):
            out[i, j] = np.trace(P2.conj().T @ Q).real / 2 ** N
    return out.round(12)


MATCH = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
ROT = {m: rzz(*m[0]) @ rzz(*m[1]) for m in MATCH}


def run(f, g, matchseq):
    """matchseq: list over layers of lists of matchings to be averaged. Returns the averaged superoperator."""
    mem = np.diag([g ** sum(a > 0 for a in s) for s in strings])
    dep = {m: np.diag([f ** sum((s[a] > 0 or s[b] > 0) for a, b in m) for s in strings]) for m in MATCH}
    C = np.eye(4 ** N)
    for ms in reversed(matchseq):
        acc = 0
        for m in ms:
            E = ROT[m]
            fwd = dep[m] @ E @ mem                 # memory, rotation, gate noise
            bwd = dep[m] @ E.T @ mem               # memory, inverse rotation, gate noise
            acc = acc + bwd @ C @ fwd
        C = acc / len(ms)
        for q in range(N):
            C = sum(R.T @ C @ R for R in ONQ[q]) / 24
    return C


def Z_of(C, S, p):
    rho = np.array([1.0 if all(a in (0, 3) for a in s) else 0.0 for s in strings])   # |0000> : coefficients of Z strings
    out = C @ rho
    return (1 - 2 * p) ** len(S) * out[strings.index(tuple(3 if i in S else 0 for i in range(N)))]


def supports(f, g, matchings, S):
    """Proposition 3.2 by exact enumeration of the support distribution."""
    dist = {frozenset(S): 1.0}
    for m in matchings:
        new = {}
        for A, w in dist.items():
            M = sum(1 for a, b in m if a in A or b in A)
            branches = [(frozenset(), 1.0)]
            for a, b in m:
                x, y = a in A, b in A
                if x and y:
                    opts = [({a, b}, 5 / 9), ({b}, 2 / 9), ({a}, 2 / 9)]
                elif x or y:
                    opts = [({a} if x else {b}, 1 / 3), ({a, b}, 2 / 3)]
                else:
                    opts = [(set(), 1.0)]
                branches = [(B | o, q * r) for B, q in branches for o, r in opts]
            for B, q in branches:
                new[B] = new.get(B, 0) + w * q * f ** (2 * M) * g ** (len(A) + len(B))
        dist = new
    return sum(dist.values())


worst1 = worst2 = 0.0
rng = np.random.default_rng(7)
for L in (1, 2, 3):
    for r, rm, p in ((0.02, 0.01, 0.03), (0.1, 0.05, 0.0), (0.0, 0.0, 0.0)):
        f, g, s = 1 - 4 * r / 3, 1 - 2 * rm, 1 - 2 * p
        C = run(f, g, [MATCH] * L)
        T = chain_T(N, f, g)
        v = np.ones(N + 1)
        for _ in range(L):
            v = T @ v
        for m in range(1, N + 1):
            for S in itertools.combinations(range(N), m):
                worst1 = max(worst1, abs(Z_of(C, S, p) - s ** m * v[m]))
        fixed = [MATCH[i] for i in rng.integers(0, 3, L)]
        C = run(f, g, [[m] for m in fixed])
        for S in (T_ for m in range(1, N + 1) for T_ in itertools.combinations(range(N), m)):
            worst2 = max(worst2, abs(Z_of(C, S, p) - s ** len(S) * supports(f, g, fixed, S)))
    print('L', L, 'chain vs exact, worst', worst1, '; fixed matchings, worst', worst2, flush=True)

# Theorem 4.1: the bound |(T^t 1)_1 - e_t| <= sum_u E[k(k-1)] / (2(N-1))
for NN in (8, 24, 56, 200):
    for r, rm in ((1.568e-3, 4e-4), (0.02, 0.01), (0.0, 0.0), (0.2, 0.1)):
        f, g = 1 - 4 * r / 3, 1 - 2 * rm
        T = chain_T(NN, f, g)
        v = np.ones(NN + 1)
        e, mean, second, bound, slack = 1.0, 1.0, 1.0, 0.0, []
        for t in range(1, 12):
            bound += (second - mean) / (2 * (NN - 1))
            v = T @ v
            e = g * g * f * f * e * (1 + 2 * g * e) / 3
            slack.append(bound - abs(v[1] - e))
            var = second - mean ** 2
            var, mean = var * (5 / 3) ** 2 + mean * 2 / 9, mean * 5 / 3
            second = var + mean ** 2
        assert min(slack) > -1e-12, (NN, r, rm, slack)
print('bound of Theorem 4.1 holds for all cases tried')
