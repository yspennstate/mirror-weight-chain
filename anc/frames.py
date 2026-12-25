"""Coherent over-rotation in mirror circuits: how the Pauli frame of the mirrored gate decides whether errors add.
same   : mirrored gate = RZZ(pi/2) then Z x Z   (over-rotation keeps its sign)
flip   : mirrored gate = X_a RZZ(pi/2) X_a      (over-rotation changes sign)
random : one of the two, by a fair coin, gate by gate. N = 10, d = 12; 'stoch' is the depolarising model."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imitate
from imitate import circuit_job, X, Z, HERE

base = imitate.synth
def variant(mode):
    def synth(N, d, rng):
        ops = base(N, d, rng)
        half = (d//2)*(N + N//2)
        coin = np.random.default_rng(int(abs(ops[0][2][0, 0].real)*1e9))
        out, i = ops[:half], half
        while i < len(ops):
            if ops[i][0] == 'zz':           # zz, Z, Z
                _, a, b, t = ops[i]
                if mode == 'flip' or (mode == 'random' and coin.random() < 0.5):
                    out += [('u', a, X.astype(complex)), ('zz', a, b, t), ('u', a, X.astype(complex))]
                else:
                    out += ops[i:i+3]
                i += 3
            else:
                out.append(ops[i]); i += 1
        return out
    return synth

MODES = [tuple(a.split(':')) for a in sys.argv[1:]] or [('stoch', 'same'), ('coh', 'same'), ('coh', 'flip'), ('coh', 'random')]
res = {}
if os.path.exists(f'{HERE}/results/frames_N10_d12.json'):
    res = json.load(open(f'{HERE}/results/frames_N10_d12.json'))
for noise, mode in MODES:
    imitate.synth = variant(mode)
    rows = [circuit_job(('synth', 10, 12, noise, c, 60, None, None)) for c in range(24)]
    z = np.array([np.mean(r['zj']) for r in rows])
    res[f'{noise}_{mode}'] = [float(z.mean()), float(z.std(ddof=1)/len(z)**.5), float(np.mean([r['F'] for r in rows]))]
    print(noise, mode, 'Z1 %.4f +- %.4f  F %.4f' % tuple(res[f'{noise}_{mode}']), flush=True)
json.dump(res, open(f'{HERE}/results/frames_N10_d12.json', 'w'), indent=1)
