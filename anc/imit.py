"""State-vector simulation, with Pauli noise, of the published N=16, d=12 mirror circuits."""
import math, json, sys
import numpy as np
from multiprocessing import Pool
sys.argv = ['r14b.py', 'random-circuit-sampling-b108bb9555ad01520f6543c10aee4e477f218fa4', 'unused.json', '1']
from r14b import parse, load, R2Q, EMEM, P_SPAM

N, d, NT = 16, 12, 200
f = 1 - 4 / 3 * R2Q
g = 1 - 2 * EMEM[('N_scan_depth12', 16)][0]
Q2 = 15 * (1 - f) / 16      # probability of a non-identity two-qubit Pauli
Q1 = 3 * (1 - g) / 4        # probability of a non-identity one-qubit Pauli
IDX = np.arange(2 ** N)
BITS = ((IDX[:, None] >> (N - 1 - np.arange(N))) & 1).astype(np.int8)


def one_q(psi, q, U):
    a = psi.reshape(2 ** q, 2, -1)
    x, y = a[:, 0, :].copy(), a[:, 1, :]
    a[:, 0, :] = U[0, 0] * x + U[0, 1] * y
    a[:, 1, :] = U[1, 0] * x + U[1, 1] * y


def pauli(psi, q, k):       # k = 1, 2, 3 for X, Y, Z (global phases dropped)
    a = psi.reshape(2 ** q, 2, -1)
    if k != 3:
        a[:] = a[:, ::-1, :].copy()
    if k != 1:
        a[:, 1, :] *= -1


def run(job):
    ci, seq, ideal = job
    rng = np.random.default_rng([14, ci])
    z = 1 - 2 * BITS[:, :, None] if False else None
    signs = (1 - 2 * BITS.astype(float)) * (1 - 2 * ideal.astype(float))
    h = (BITS != ideal).sum(1)
    wF = (1 - P_SPAM) ** (N - h) * P_SPAM ** h
    zz = {}
    out = []
    for t in range(NT):
        psi = np.zeros(2 ** N, complex)
        psi[0] = 1
        nxt_mem = True
        for i, (kind, gates) in enumerate(seq):
            if kind == 'RZZ':
                for q in range(N):
                    if rng.random() < Q1:
                        pauli(psi, q, int(rng.integers(1, 4)))
            for q, a in gates:
                if kind == 'U1q':
                    th, ph = a
                    c, s = math.cos(th / 2), math.sin(th / 2)
                    one_q(psi, q[0], np.array([[c, -1j * np.exp(-1j * ph) * s], [-1j * np.exp(1j * ph) * s, c]]))
                elif kind == 'rz':
                    one_q(psi, q[0], np.array([[np.exp(-.5j * a[0]), 0], [0, np.exp(.5j * a[0])]]))
                else:
                    key = tuple(sorted(q))
                    if key not in zz:
                        zz[key] = (BITS[:, q[0]] == BITS[:, q[1]])
                    psi *= np.where(zz[key], np.exp(-.5j * a[0]), np.exp(.5j * a[0]))
                    if rng.random() < Q2:
                        k = int(rng.integers(1, 16))
                        for qq, kk in ((q[0], k // 4), (q[1], k % 4)):
                            if kk:
                                pauli(psi, qq, kk)
        p = np.abs(psi) ** 2
        out.append(((1 - 2 * P_SPAM) * float(p @ signs.mean(1)), float(p @ wF)))
    a = np.array(out)
    return a.mean(0).tolist(), (a.std(0, ddof=1) / math.sqrt(NT)).tolist()


if __name__ == '__main__':
    circs = load('N_scan_depth12', N, d)
    jobs = [(i, parse(c['qasm']), c['ideal']) for i, c in enumerate(circs)]
    nblocks = [sum(k == 'RZZ' for k, _ in j[1]) for j in jobs]
    with Pool(7) as P:
        res = P.map(run, jobs, chunksize=1)
    m = np.array([r[0] for r in res]); se = np.array([r[1] for r in res])
    tot = se ** 2
    print('circuits', len(res), 'RZZ blocks', sorted(set(nblocks)), 'traj', NT)
    for i, o in enumerate(('Z1', 'F')):
        print(o, 'mean', float(m[:, i].mean()), 'traj_se', float(np.sqrt(tot[:, i].sum()) / len(res)))
    json.dump(dict(res=res), open('imit.json', 'w'))
    print('IMITDONE')
