"""Loader for the public files; they are looked for next to this program (see get_data.py)."""
import json, re, glob, os, numpy as np
ROOT = (glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'random-circuit-sampling-*')) or [''])[0]
RZZ = re.compile(r'RZZ\(([^)]*)\) q\[(\d+)\],q\[(\d+)\];')
def layers(path):
    """list of 2q layers, each a list of pairs; a new layer starts after any 1q gate"""
    out, cur, ang = [], [], set()
    for line in open(path, encoding='utf-8'):
        m = RZZ.match(line)
        if m:
            ang.add(m.group(1)); cur.append((int(m.group(2)), int(m.group(3))))
        elif cur:
            out.append(cur); cur = []
    if cur: out.append(cur)
    return out, ang
def load(folder, N, d, kind='MB'):
    res = []
    for r in range(200):
        base = f'{folder}/N{N}_d{d}_{kind}/N{N}_d{d}_r{r}_{kind}'
        c = f'{ROOT}/results/{base}_counts.json'
        if not os.path.exists(c): continue
        counts = json.load(open(c, encoding='utf-8'))
        ideal = np.array(json.load(open(f'{ROOT}/results/{base}_ideal_bitstring.json', encoding='utf-8')), dtype=np.int8)
        bits = np.array([[int(x) for x in re.findall(r'[01]', k)] for k, v in counts.items() for _ in range(v)], dtype=np.int8)
        res.append(dict(r=r, err=(bits ^ ideal).astype(np.int8), qasm=f'{ROOT}/circuits/{base}.qasm'))
    return res
