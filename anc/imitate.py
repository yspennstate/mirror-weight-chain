"""State-vector imitation of the mirror-circuit experiment with the calibrated noise model.

noise = stoch : two-qubit depolarising after each RZZ (avg infidelity r2), one-qubit depolarising memory
                once per qubit per two-qubit layer (avg infidelity rm), readout flips.
noise = coh   : RZZ(pi/2 + delta) with 4/5 sin^2(delta/2) = r2 in place of the two-qubit depolarising.
source = data : the published QASM circuits.   source = synth : random circuits of the same ensemble.
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from common import ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(f'{HERE}/calibration.json', encoding='utf-8'))
P_SPAM = 1.47e-3
C64 = np.complex64
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
PAULI = [I2, X, Y, Z]

def u1q(t, p):
    a = np.cos(p)*X + np.sin(p)*Y
    return np.cos(t/2)*I2 - 1j*np.sin(t/2)*a

def parse(path):
    num = lambda s: float(s.replace('*pi', ''))*np.pi
    ops = []
    for line in open(path, encoding='utf-8'):
        if m := re.match(r'U1q\(([^,]+),([^)]+)\) q\[(\d+)\];', line):
            ops.append(('u', int(m[3]), u1q(num(m[1]), num(m[2]))))
        elif m := re.match(r'rz\(([^)]+)\) q\[(\d+)\];', line):
            t = num(m[1]); ops.append(('u', int(m[2]), np.diag(np.exp([-0.5j*t, 0.5j*t]))))
        elif m := re.match(r'RZZ\(([^)]+)\) q\[(\d+)\],q\[(\d+)\];', line):
            ops.append(('zz', int(m[2]), int(m[3]), num(m[1])))
        elif re.match(r'(OPENQASM|include|qreg|creg|measure|barrier)|\s*$', line) is None:
            raise ValueError('unknown line ' + line[:60])
    return ops

def synth(N, d, rng):
    def haar():
        q, r = np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))
        return q*(np.diag(r)/abs(np.diag(r)))
    fwd = []
    for _ in range(d//2):
        us = [('u', q, haar()) for q in range(N)]
        pairs = rng.permutation(N).reshape(-1, 2)
        fwd.append((us, [('zz', int(a), int(b), np.pi/2) for a, b in pairs]))
    ops = []
    for us, zz in fwd:
        ops += us + zz
    for us, zz in fwd[::-1]:
        for _, a, b, t in zz:       # physical gate RZZ(pi/2), then Z x Z turns it into the inverse
            ops += [('zz', a, b, t), ('u', a, Z.astype(complex)), ('u', b, Z.astype(complex))]
        ops += [('u', q, u.conj().T) for _, q, u in us]
    return ops

def layer_starts(ops):
    """indices of the first RZZ of each two-qubit layer (a layer ends when a qubit is reused)."""
    starts, used = [], None
    for i, op in enumerate(ops):
        if op[0] == 'zz':
            if used is None or op[1] in used or op[2] in used:
                starts.append(i); used = set()
            used.update(op[1:3])
    return set(starts)

def ap1(psi, U, q):
    v = psi.reshape(-1, 2, 1 << q)
    a, b = v[:, 0].copy(), v[:, 1]
    U = U.astype(C64)
    v[:, 0] = U[0, 0]*a + U[0, 1]*b
    b *= U[1, 1]; b += U[1, 0]*a

def apzz(psi, a, b, t):
    if a > b: a, b = b, a
    v = psi.reshape(-1, 2, 1 << (b-a-1), 2, 1 << a)
    same, diff = C64(np.exp(-0.5j*t)), C64(np.exp(0.5j*t))
    v[:, 0, :, 0] *= same; v[:, 1, :, 1] *= same
    v[:, 0, :, 1] *= diff; v[:, 1, :, 0] *= diff

def run(ops, N, starts, errs, delta, ideal_index=None):
    psi = np.zeros(1 << N, C64); psi[0] = 1
    for i, op in enumerate(ops):
        if i in starts:
            for q, P in errs.get(('m', i), ()):
                ap1(psi, PAULI[P], q)
        if op[0] == 'u':
            ap1(psi, op[2], op[1])
        else:
            apzz(psi, op[1], op[2], op[3] + delta)
            for q, P in errs.get(('g', i), ()):
                ap1(psi, PAULI[P], q)
    pr = (psi.real**2 + psi.imag**2)
    return pr/pr.sum()

def stats(pr, N, ideal):
    z = np.empty(N)
    for q in range(N):
        s = pr.reshape(-1, 2, 1 << q).sum(axis=(0, 2))
        z[q] = (s[0]-s[1])*(1-2*ideal[q])
    idx = sum(int(b) << q for q, b in enumerate(ideal))
    return z, float(pr[idx])

def circuit_job(job):
    source, N, d, noise, c, ntraj, path, ideal = job
    rng = np.random.default_rng([N, d, c, 7 if noise == 'stoch' else 8])
    if source == 'data':
        ops = parse(path)
    else:
        ops = synth(N, d, np.random.default_rng([N, d, c]))
        ideal = [0]*N
    starts = layer_starts(ops)
    r2 = CAL['r2q'][0]
    key = f'N_scan_depth12_{N}' if f'N_scan_depth12_{N}' in CAL else 'N_scan_depth12_24'
    rm = CAL['N56_depths_56' if N == 56 else key][0]
    delta = 2*np.arcsin(np.sqrt(1.25*r2)) if noise == 'coh' else 0.0
    p2 = 0.0 if noise == 'coh' else 1.25*r2
    p1 = 1.5*rm                               # eigenvalue 1-2rm  ->  error probability (3/4)(2rm)
    sites = [('g', i) for i, o in enumerate(ops) if o[0] == 'zz' and p2 > 0]
    msites = [('m', i, q) for i in sorted(starts) for q in range(N)]
    probs = np.array([p2]*len(sites) + [p1]*len(msites))
    P0 = float(np.prod(1-probs))
    base = stats(run(ops, N, starts, {}, delta), N, ideal)
    zs, Fs = [], []
    for _ in range(ntraj):
        while True:                              # conditioned on at least one Pauli error
            hit = np.nonzero(rng.random(len(probs)) < probs)[0]
            if len(hit): break
        errs = {}
        for h in hit:
            if h < len(sites):
                i = sites[h][1]; P = int(rng.integers(1, 16))
                errs[('g', i)] = [(ops[i][1], P % 4), (ops[i][2], P//4)]
            else:
                _, i, q = msites[h-len(sites)]
                errs.setdefault(('m', i), []).append((q, int(rng.integers(1, 4))))
        z, F = stats(run(ops, N, starts, errs, delta), N, ideal)
        zs.append(z); Fs.append(F)
    zs, Fs = np.array(zs), np.array(Fs)
    z = P0*base[0] + (1-P0)*zs.mean(0)
    F = P0*base[1] + (1-P0)*Fs.mean()
    se = (1-P0)*zs.mean(1).std(ddof=1)/np.sqrt(ntraj) if ntraj > 1 else float('nan')
    return dict(c=c, zj=((1-2*P_SPAM)*z).tolist(), F=F*(1-P_SPAM)**N, se=float(se), P0=P0,
                noiseless_min=float(base[0].min()) if noise == 'stoch' else None)

def main():
    source, N, d, noise, ncirc, ntraj, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], \
        int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
    out = f'{HERE}/results/imit_{source}_N{N}_d{d}_{noise}.json'
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if source == 'data':
        from common import load
        res = load('N_scan_depth12', N, d)[:ncirc]
        jobs = [(source, N, d, noise, x['r'], ntraj, x['qasm'],
                 json.load(open(x['qasm'].replace('/circuits/', '/results/').replace('.qasm', '_ideal_bitstring.json'),
                                encoding='utf-8'))) for x in res]
    else:
        jobs = [(source, N, d, noise, c, ntraj, None, None) for c in range(ncirc)]
    with Pool(nproc) as pool:
        rows = pool.map(circuit_job, jobs, chunksize=1)
    json.dump(rows, open(out, 'w'))
    zbar = np.array([np.mean(r['zj']) for r in rows])
    print(source, N, d, noise, 'Z1 %.4f +- %.4f  F %.4f' % (zbar.mean(), zbar.std(ddof=1)/len(zbar)**.5,
          np.mean([r['F'] for r in rows])), 'min noiseless <Z>',
          min((r['noiseless_min'] for r in rows if r['noiseless_min'] is not None), default=None), flush=True)

if __name__ == '__main__':
    main()
