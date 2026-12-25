"""Independent rerun of the H2 mirror-circuit comparison from the public repository files.
usage: python r14b.py <repo dir> <out.json> <nworkers>"""
import sys, json, re, os, glob, math, hashlib, time
import numpy as np
from multiprocessing import Pool

ROOT, OUT, NW = sys.argv[1], sys.argv[2], int(sys.argv[3])
SETS = [('N56_depths', 56, d) for d in (8, 10, 12, 14, 16, 18, 20, 24)] + \
       [('N_scan_depth12', N, 12) for N in (16, 24, 32, 40, 48)] + \
       [('N40_verification', 40, d) for d in (8, 10, 12, 14, 16, 18, 20)]
R2Q, R2Qse = 1.568e-3, 3.84e-5
P_SPAM, P_SPAMse = 1.47e-3, 9e-5
# transport 1qRB, Table A1 of the source paper
EMEM = {('N_scan_depth12', 16): (1.5e-4, .4e-4), ('N_scan_depth12', 24): (2.5e-4, .4e-4), ('N_scan_depth12', 32): (4.2e-4, .4e-4),
        ('N_scan_depth12', 40): (4.1e-4, .5e-4), ('N_scan_depth12', 48): (4.1e-4, .4e-4), ('N_scan_depth12', 56): (4.0e-4, .4e-4),
        ('N56_depths', 56): (4.0e-4, .4e-4), ('N40_verification', 40): (4.6e-4, .5e-4)}
DELTA_GC = 1.117519963783798   # depth shift used in the authors' notebook


R2Q, R2Qse = 0.0015683174182306303, 3.839853996330395e-05
EMEM = {
    ('N_scan_depth12', 16): (0.00015295514529617416, 3.77219014767538e-05),
    ('N_scan_depth12', 24): (0.00025050769588425004, 4.219158094210991e-05),
    ('N_scan_depth12', 32): (0.00041927811200637155, 4.524717359572045e-05),
    ('N_scan_depth12', 40): (0.00040940808827810704, 4.91149972738065e-05),
    ('N_scan_depth12', 48): (0.0004099216281647222, 4.715065256816085e-05),
    ('N_scan_depth12', 56): (0.0003967355897122604, 2.7996916192990104e-05),
    ('N56_depths', 56): (0.0003967355897122604, 2.6826190401627835e-05),
    ('N40_verification', 40): (0.00046328203483159136, 5.1051650815156286e-05),
}

def angle(s):
    s = s.strip()
    if s == 'pi':
        return math.pi
    if s.endswith('*pi'):
        return float(s[:-3]) * math.pi
    return float(s)


GATE = re.compile(r'^(U1q|RZZ|rz)\(([^)]*)\) (.*);$')


def parse(path):
    seq = []   # list of [kind, {..}]
    for line in open(path, encoding='utf-8'):
        m = GATE.match(line.strip())
        if not m:
            continue
        k, a, q = m.group(1), [angle(x) for x in m.group(2).split(',')], [int(x) for x in re.findall(r'q\[(\d+)\]', m.group(3))]
        if not seq or seq[-1][0] != k:
            seq.append([k, []])
        seq[-1][1].append((tuple(q), a))
    return seq


def load(folder, N, d):
    out = []
    pre = f'{ROOT}/results/{folder}/N{N}_d{d}_MB/'
    for f in sorted(glob.glob(pre + '*_counts.json')):
        base = os.path.basename(f)[:-len('_counts.json')]
        counts = json.load(open(f))
        ideal = np.array(json.load(open(pre + base + '_ideal_bitstring.json')), dtype=np.int8)
        rows = []
        for k, v in counts.items():
            b = [int(c) for c in re.findall('[01]', k)]
            assert len(b) == N
            rows += [b] * v
        out.append(dict(name=base, err=(np.array(rows, dtype=np.int8) ^ ideal), ideal=ideal,
                        qasm=f'{ROOT}/circuits/{folder}/N{N}_d{d}_MB/{base}.qasm'))
    return out


def kraw(N, m):
    return np.array([sum((-1) ** i * math.comb(h, i) * math.comb(N - h, m - i) for i in range(min(h, m) + 1)) / math.comb(N, m) for h in range(N + 1)])


def statevector(seq, N):
    psi = np.zeros((2,) * N, complex)
    psi[(0,) * N] = 1
    for kind, gates in seq:
        for q, a in gates:
            if kind == 'U1q':
                th, ph = a
                c, s = math.cos(th / 2), math.sin(th / 2)
                U = np.array([[c, -1j * np.exp(-1j * ph) * s], [-1j * np.exp(1j * ph) * s, c]])
                psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q[0]])), 0, q[0])
            else:
                if kind == 'rz':
                    ph = np.array([np.exp(-.5j * a[0]), np.exp(.5j * a[0])])
                    sh = [1] * N; sh[q[0]] = 2
                    psi = psi * ph.reshape(sh)
                else:
                    z = np.array([1, -1])
                    sh = [1] * N; sh[q[0]] = 2
                    sh2 = [1] * N; sh2[q[1]] = 2
                    psi = psi * np.exp(-.5j * a[0] * z.reshape(sh) * z.reshape(sh2))
    p = np.abs(psi.ravel()) ** 2
    i = int(p.argmax())
    return np.array([(i >> (N - 1 - q)) & 1 for q in range(N)]), float(p[i])


# ---------- exact ensemble chain ----------
def chain_T(N, ps, pd):
    """P[k, k'] split by j (pairs doubly occupied): list of (k, j, k', prob)"""
    n = N // 2
    out = []
    for k in range(N + 1):
        for j in range(max(0, k - n), k // 2 + 1):
            s = k - 2 * j
            pj = math.comb(n, j) * math.comb(n - j, s) * 2 ** s / math.comb(N, k)
            if pj == 0:
                continue
            a = np.array([math.comb(s, i) * ps ** i * (1 - ps) ** (s - i) for i in range(s + 1)])
            b = np.array([math.comb(j, i) * pd ** i * (1 - pd) ** (j - i) for i in range(j + 1)])
            conv = np.convolve(a, b[::-1])            # index = a - b + j
            for t, pr in enumerate(conv):
                out.append((k, j, k + t - j, pj * pr))
    return out


def chain_mats(N, ps, pd):
    A = np.array(chain_T(N, ps, pd))
    return A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2].astype(int), A[:, 3]


def exact_obs(mats, N, L, f, g, variant):
    """vector (T_1 ... T_L 1)_k ; variant: 'full', 'nomid', 'nomid_nofirst', 'mirrored' """
    k, j, kp, pr = mats
    v = np.ones(N + 1)
    for t in range(L, 0, -1):
        e_in, e_out = k.astype(float), kp.astype(float)
        if variant == 'mirrored':
            e = 2 * e_in
        else:
            if variant in ('nomid', 'nomid_nofirst') and t == L:
                e_out = 0 * e_out
            if variant == 'nomid_nofirst' and t == 1:
                e_in = 0 * e_in
            e = e_in + e_out
        w = pr * f ** (2 * (k - j)) * g ** e
        v = np.bincount(k, weights=w * v[kp], minlength=N + 1)
    return v


def observables(mats, N, L, f, g, p_spam, variant):
    s = 1 - 2 * p_spam
    v = exact_obs(mats, N, L, f, g, variant)
    F = sum(math.comb(N, m) * s ** m * v[m] for m in range(N + 1)) / 2 ** N
    return {'Z1': float(s * v[1]), 'F': float(F), 'Z16': float(s ** 16 * v[16])}


# ---------- per-circuit path sampling ----------
def paths(layers, occ, rng):
    S, N = occ.shape
    M = np.zeros(S); k0 = occ.sum(1).astype(float); Qin = np.zeros(S); Qout = np.zeros(S)
    klast = k0
    for t, pairs in enumerate(layers):
        a, b = pairs[:, 0], pairs[:, 1]
        x, y = occ[:, a], occ[:, b]
        M += (x | y).sum(1)
        kin = occ.sum(1)
        Qin += kin
        u = rng.random(x.shape, dtype=np.float32)
        single = x ^ y; both = x & y
        spread = single & (u < 2 / 3)
        dx = both & (u < 2 / 9); dy = both & (u >= 2 / 9) & (u < 4 / 9)
        occ[:, a] = (x | spread) & ~dx
        occ[:, b] = (y | spread) & ~dy
        klast = occ.sum(1)
        Qout += klast
    return M, Qin, Qout, k0, klast.astype(float)


def one_point(spec):
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(OUT)), 'STOP')):
        raise SystemExit('STOP file')
    folder, N, d = spec
    t0 = time.time()
    rng = np.random.default_rng([N, d, len(folder)])
    L = d // 2
    circs = load(folder, N, d)
    rm, rmse = EMEM[(folder, N)]
    f, g = 1 - 4 / 3 * R2Q, 1 - 2 * rm
    s = 1 - 2 * P_SPAM
    K16 = kraw(N, 16)
    obs = {'Z1': [], 'F': [], 'Z16': []}
    shots = []
    struct = dict(circuits=len(circs), bad=[], theta=[], phi=[], mirror_cos_max=0.0, sv_checked=0, sv_bad=0, sv_minprob=1.0, one_q_layers=set())
    V = ('full', 'nomid', 'nomid_nofirst', 'mirrored')
    pred = {v: {'Z1': [], 'F': [], 'Z16': []} for v in V}
    grad = {o: [] for o in obs}   # d/dr2q, d/drmem, d/dpspam for variant 'full'
    for c in circs:
        e = c['err']
        h = e.sum(1)
        shots.append(len(h))
        obs['Z1'].append(float(1 - 2 * e.mean()))
        obs['F'].append(float((h == 0).mean()))
        obs['Z16'].append(float(K16[h].mean()))
        seq = parse(c['qasm'])
        two = [g_ for k_, g_ in seq if k_ == 'RZZ']
        ok = len(two) == d
        for lay in two:
            qs = sorted(q for pair, a in lay for q in pair)
            ok &= qs == list(range(N)) and all(abs(a[0] - math.pi / 2) < 1e-9 for _, a in lay)
        for i in range(len(two) // 2):
            ok &= {frozenset(p) for p, _ in two[i]} == {frozenset(p) for p, _ in two[d - 1 - i]}
        if not ok:
            struct['bad'].append(c['name'])
        # one-qubit layers before each forward 2q layer, and mirrored ones after each backward one
        before, after, last1 = [], [], None
        for idx, (kind, gates) in enumerate(seq):
            if kind == 'RZZ':
                before.append(seq[idx - 1]); after.append(seq[idx + 1])
        for i in range(L):
            assert before[i][0] == 'U1q' and after[d - 1 - i][0] == 'U1q'
            th_f = {q[0]: a for q, a in before[i][1]}
            th_b = {q[0]: a for q, a in after[d - 1 - i][1]}
            for q in th_f:
                th, ph = th_f[q]
                t = th % (2 * math.pi)
                if t > math.pi:
                    t = 2 * math.pi - t; ph += math.pi
                struct['theta'].append(math.cos(t)); struct['phi'].append((ph % (2 * math.pi)) / (2 * math.pi))
                struct['mirror_cos_max'] = max(struct['mirror_cos_max'], abs(math.cos(th) - math.cos(th_b[q][0])))
        struct['one_q_layers'].add(sum(1 for k_, _ in seq if k_ == 'U1q'))
        if N == 16 or (N <= 24 and struct['sv_checked'] < 3):
            bits, p = statevector(seq, N)
            struct['sv_checked'] += 1
            struct['sv_bad'] += int(not np.array_equal(bits, c['ideal']))
            struct['sv_minprob'] = min(struct['sv_minprob'], p)
        layers = [np.array([p for p, _ in lay]) for lay in two[:L]]
        # sampling: Z1 (all start qubits), F (uniform subsets), Z16 (random 16-sets)
        for o, ns in (('Z1', 200), ('F', 6000), ('Z16', 4000)):
            if o == 'Z1':
                occ = np.repeat(np.eye(N, dtype=bool), ns, axis=0)
            elif o == 'F':
                occ = rng.random((ns, N)) < .5
            else:
                occ = np.zeros((ns, N), bool)
                np.put_along_axis(occ, np.argsort(rng.random((ns, N)), 1)[:, :16], True, 1)
            size = occ.sum(1).astype(float)
            M, Qin, Qout, k0, klast = paths(layers, occ, rng)
            base = s ** size * f ** (2 * M)
            Q = {'full': Qin + Qout, 'nomid': Qin + Qout - klast, 'nomid_nofirst': Qin + Qout - klast - k0, 'mirrored': 2 * Qin}
            for v in V:
                pred[v][o].append(float(np.mean(base * g ** Q[v])))
            w = base * g ** Q['full']
            grad[o].append((float(np.mean(w * 2 * M)) * (-4 / 3) / f, float(np.mean(w * Q['full'])) * (-2) / g,
                            float(np.mean(w * size)) * (-2) / s))
    res = dict(folder=folder, N=N, d=d, shots=sorted(set(shots)), seconds=round(time.time() - t0, 1))
    for o in obs:
        a = np.array(obs[o])
        res['obs_' + o] = float(a.mean()); res['se_' + o] = float(a.std(ddof=1) / len(a) ** .5)
        gm = np.array(grad[o]).mean(0)
        res['cal_' + o] = float(np.sqrt((gm[0] * R2Qse) ** 2 + (gm[1] * rmse) ** 2))
        res['spam_' + o] = float(abs(gm[2]) * P_SPAMse)
        for v in V:
            x = np.array(pred[v][o])
            res[f'circ_{v}_{o}'] = float(x.mean())
            res[f'mcse_{v}_{o}'] = float(np.std(a - x, ddof=1) / len(a) ** .5)   # se of the paired difference
    th = np.sort((1 - np.array(struct.pop('theta'))) / 2)
    ph = np.sort(struct.pop('phi'))
    for nm, x in (('theta', th), ('phi', ph)):
        n = len(x)
        res['ks_' + nm] = [float(np.max(np.abs(x - (np.arange(n) + .5) / n))), n, float(x.mean()), float((x ** 2).mean())]
    struct['one_q_layers'] = sorted(struct['one_q_layers'])
    res['struct'] = struct
    # exact ensemble chain, variants and alternative pair rules
    mats = chain_mats(N, 2 / 3, 4 / 9)
    for v in V:
        for o, x in observables(mats, N, L, f, g, P_SPAM, v).items():
            res[f'ens_{v}_{o}'] = x
    eps = 1.25 * R2Q + 3 * rm
    for nm, dl in (('gc', DELTA_GC), ('gc0', 0.0)):
        res[nm + '_F'] = float((1 - eps) ** (N * (d - dl) / 2) * (1 - P_SPAM) ** N)
    res['gc_cal_F'] = float(res['gc_F'] * math.hypot(N * (d - DELTA_GC) / 2 * math.hypot(1.25 * R2Qse, 3 * rmse) / (1 - eps), N * P_SPAMse))
    # other counting rules (Z1 only) at overall rate scale lam
    lams = [round(x, 2) for x in np.arange(.02, 2.5001, .01)] + [round(x, 1) for x in np.arange(2.6, 8.01, .1)]
    rules = {}
    for nm, (ps, pdd) in (('support', (2 / 3, 4 / 9)), ('design2', (3 / 5, 2 / 5)), ('cone', (1.0, 0.0))):
        mm = chain_mats(N, ps, pdd)
        rules[nm] = [float(s * exact_obs(mm, N, L, 1 - 4 / 3 * R2Q * lam, 1 - 2 * rm * lam, 'full')[1]) for lam in lams]
    rules['own'] = [float(s * ((1 - 4 / 3 * R2Q * lam) * (1 - 2 * rm * lam)) ** (2 * L)) for lam in lams]
    rules['all'] = [float(s * (1 - 4 / 3 * R2Q * lam) ** (2 * L * (N // 2)) * (1 - 2 * rm * lam) ** (2 * L * N)) for lam in lams]
    res['lams'] = lams; res['rules'] = rules
    print(spec, 'done in', res['seconds'], 's', flush=True)
    return res


def calibration():
    from scipy.optimize import curve_fit
    out = {}
    pool = {}
    for f in glob.glob(f'{ROOT}/system_benchmarking/data/2q_cliff_rb_H2-1-N56_*.json'):
        d = json.load(open(f))
        for q, v in d['survival'].items():
            for m, seqs in v.items():
                pool.setdefault(int(m), []).extend(x / d['shots'] for x in seqs.values())
    ms = np.array(sorted(pool))
    (A, p), _ = curve_fit(lambda m, A, p: A * p ** m + .25, ms, [np.mean(pool[m]) for m in ms], p0=[.75, .997])
    out['r2q'] = float(.75 * (1 - p ** (1 / 1.5)))
    for folder, N in EMEM:
        ds, ys = [], []
        for d in (4, 16, 32, 48, 64, 96):
            vals = []
            for f in glob.glob(f'{ROOT}/results/{folder}/N{N}_d{d}_Transport_1QRB/*_counts.json'):
                c = json.load(open(f))
                i = json.load(open(f.replace('_counts', '_ideal_bitstring')))
                tot = sum(c.values())
                vals.append(sum(v * np.mean([int(a) == b for a, b in zip(re.findall('[01]', k), i)]) for k, v in c.items()) / tot)
            if vals:
                ds.append(d); ys.append(np.mean(vals))
        if ds:
            (A, p), _ = curve_fit(lambda d, A, p: A * p ** d + .5, ds, ys, p0=[.5, .999])
            out[f'{folder}_{N}'] = float((1 - p) / 2)
    return out


if __name__ == '__main__':
    cal = calibration()
    print('calibration', cal, flush=True)
    with Pool(NW) as P:
        rows = P.map(one_point, SETS, chunksize=1)
    json.dump(dict(calibration=cal, rows=rows), open(OUT, 'w'))
    print('ALLDONE')
