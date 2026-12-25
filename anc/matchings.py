"""Are the forward matchings of each mirror circuit edge-disjoint?  usage: python matchings.py <repo dir>"""
import sys, re, glob, math, itertools
root = sys.argv[1]
RZZ = re.compile(r'^RZZ\(([^)]*)\) q\[(\d+)\],q\[(\d+)\];')
ONE = re.compile(r'^(U1q|rz)\(')


def layers(path):
    out, cur = [], []
    for line in open(path, encoding='utf-8'):
        m = RZZ.match(line.strip())
        if m:
            cur.append((int(m.group(2)), int(m.group(3))))
        elif ONE.match(line.strip()) and cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


for folder in sorted(glob.glob(root + '/circuits/*/*_MB')):
    files = glob.glob(folder + '/*.qasm')
    rep = tot = 0
    exp = 0.0
    same_full = 0
    lens = set()
    for f in files:
        ls = layers(f)
        lens.add(len(ls))
        d = len(ls); L = d // 2
        N = 2 * len(ls[0])
        fw = [frozenset(frozenset(p) for p in l) for l in ls[:L]]
        rep += sum(len(a & b) for a, b in itertools.combinations(fw, 2))
        exp += math.comb(L, 2) * (N // 2) / (N - 1)
        mir = all(fw[i] == frozenset(frozenset(p) for p in ls[d - 1 - i]) for i in range(L))
        same_full += mir
    print(folder.split('circuits')[1], 'n', len(files), 'layers', lens, 'repeated pairs', rep, 'expected if independent', round(exp, 1), 'mirrored', same_full)
