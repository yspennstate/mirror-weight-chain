"""Data for the figures, from r14b.json and the public files. Writes fig.json."""
import math, json, sys
import numpy as np
sys.argv = ['r14b.py', 'random-circuit-sampling-b108bb9555ad01520f6543c10aee4e477f218fa4', 'unused.json', '1']
from r14b import parse, load, paths, chain_mats, exact_obs, R2Q, EMEM, P_SPAM
out = {}
R = json.load(open('r14b.json'))['rows']
i1 = R[0]['lams'].index(1.0)
out['rules'] = [dict(folder=r['folder'], N=r['N'], d=r['d'], **{k: r['rules'][k][i1] for k in r['rules']}) for r in R]

# per-circuit prediction for the N=16, d=12 circuits (given pairings)
rng = np.random.default_rng(16)
f = 1 - 4 / 3 * R2Q; g = 1 - 2 * EMEM[('N_scan_depth12', 16)][0]; s = 1 - 2 * P_SPAM
per = []
for c in load('N_scan_depth12', 16, 12):
    two = [x for k, x in parse(c['qasm']) if k == 'RZZ']
    layers = [np.array([p for p, _ in lay]) for lay in two[:6]]
    row = []
    for o, ns in (('Z1', 4000), ('F', 60000)):
        occ = np.repeat(np.eye(16, dtype=bool), ns, axis=0) if o == 'Z1' else rng.random((ns, 16)) < .5
        size = occ.sum(1).astype(float)
        M, Qin, Qout, k0, kl = paths(layers, occ, rng)
        row.append(float(np.mean(s ** size * f ** (2 * M) * g ** (Qin + Qout))))
    per.append(row)
out['per16'] = per

# weight distribution of the undamped chain, N = 56, after l layers
mats = chain_mats(56, 2 / 3, 4 / 9)
k, j, kp, pr = mats
P = np.zeros(57); P[1] = 1; wd = []
for l in range(1, 15):
    P = np.bincount(kp, weights=pr * P[k], minlength=57)
    wd.append([float(x) for x in P])
out['wdist'] = wd

# echo against depth at N = 56: chain, branching, limit profile
rm = EMEM[('N56_depths', 56)][0]
g = 1 - 2 * rm
N = 56
al, be = -N * math.log(f), -N * math.log(g)
out['chain56'] = [float(s * exact_obs(mats, N, L, f, g, 'full')[1]) for L in range(1, 17)]
e = 1.0; br = []
for L in range(1, 17):
    e = f * f * g * g * e * (1 + 2 * g * e) / 3
    br.append(s * e)
out['branch56'] = br
r2 = np.random.default_rng(7)
M = 200000
kk = np.ones(M, dtype=np.int64)
for _ in range(34):
    kk = kk + r2.binomial(kk, 2 / 3)
W = kk * 0.6 ** 34
def G(x): return 5 * x / 3 - 8 * x * x / 9
def psi(y, n=60):
    x = y * 0.6 ** n
    for _ in range(n):
        x = G(x)
    return x
def limit(theta, a, b):
    expo = np.zeros(M); y = psi(theta * W)
    for r in range(1, 41):
        yn = psi(theta * W * 0.6 ** r)
        expo += 2 * a * (yn - yn * yn / 2) + b * (yn + y)
        y = yn
    return float(np.exp(-expo).mean())
Ls = [1 + 0.25 * i for i in range(61)]
out['limit56'] = dict(L=Ls, v=[s * limit((5 / 3) ** L / N, al, be) for L in Ls], alpha=al, beta=be)
th = [0.02 * 1.25 ** i for i in range(30)]
out['profile'] = dict(theta=th, v=[limit(t, 1.0, 0.25) for t in th])
pts = {}
for Nn in (56, 128, 256):
    ff, gg = math.exp(-1.0 / Nn), math.exp(-0.25 / Nn)
    m2 = mats if Nn == 56 else chain_mats(Nn, 2 / 3, 4 / 9)
    row = []
    for L in range(3, 20):
        t = (5 / 3) ** L / Nn
        if t > th[-1] or t < th[0]:
            continue
        row.append((t, float(exact_obs(m2, Nn, L, ff, gg, 'full')[1])))
    pts[Nn] = row
out['profile_pts'] = pts
json.dump(out, open('fig.json', 'w'), separators=(',', ':'))
