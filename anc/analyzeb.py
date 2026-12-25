"""chi^2 tables from r14b.json. usage: python analyzeb.py r14b.json anb.json"""
import sys, json, math, os
import numpy as np
src, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.argv = ['r14b', '.', 'x', '1']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r14b as r14

D = json.load(open(src))
rows, cal = D['rows'], D['calibration']
rows.sort(key=lambda r: (r['folder'], r['N'], r['d']))
R2Q, R2Qse, PS, PSse = r14.R2Q, r14.R2Qse, r14.P_SPAM, r14.P_SPAMse
keys = sorted({(r['folder'], r['N']) for r in rows})
mats = {}


def ens(r, r2q, rm, ps, variant='full'):
    N = r['N']
    if N not in mats:
        mats[N] = r14.chain_mats(N, 2 / 3, 4 / 9)
    return r14.observables(mats[N], N, r['d'] // 2, 1 - 4 / 3 * r2q, 1 - 2 * rm, ps, variant)


# gradients of the exact chain in (r2q, rmem of each calibration set, p_spam)
sig = [R2Qse, PSse] + [r14.EMEM[k][1] for k in keys]
J = {o: np.zeros((len(rows), len(sig))) for o in ('Z1', 'F', 'Z16')}
for i, r in enumerate(rows):
    k = (r['folder'], r['N']); rm = r14.EMEM[k][0]
    for col, args in ((0, (1e-6, 0, 0)), (1, (0, 0, 1e-6)), (2 + keys.index(k), (0, 1e-6, 0))):
        h = max(args)
        a = ens(r, R2Q + args[0], rm + args[1], PS + args[2]); b = ens(r, R2Q - args[0], rm - args[1], PS - args[2])
        for o in J:
            J[o][i, col] = (a[o] - b[o]) / (2 * h)
S2 = np.diag(np.array(sig) ** 2)


def stats(o, pred, se):
    obs = np.array([r['obs_' + o] for r in rows])
    d = obs - pred
    Cj = J[o] @ S2 @ J[o].T
    diag = se ** 2 + np.diag(Cj)
    diag_nospam = diag - (J[o][:, 1] * PSse) ** 2
    cov = np.diag(se ** 2) + Cj
    return dict(chi2_nospam=float(np.sum(d ** 2 / diag_nospam)), chi2_diag=float(np.sum(d ** 2 / diag)),
                chi2_gls=float(d @ np.linalg.solve(cov, d)), chi2_stat_only=float(np.sum(d ** 2 / se ** 2)),
                meanz=float(np.mean(d / np.sqrt(diag))), rms=float(np.sqrt(np.mean(d ** 2))),
                maxabs=float(np.abs(d).max()), n_over2=int(np.sum(np.abs(d / np.sqrt(diag)) > 2)),
                z=[round(float(x), 2) for x in d / np.sqrt(diag)])


out = dict(calibration_refit=cal, table={})
for o in ('Z1', 'F', 'Z16'):
    se_obs = np.array([r['se_' + o] for r in rows])
    for v in ('full', 'nomid', 'nomid_nofirst', 'mirrored'):
        out['table'][f'ens_{v}_{o}'] = stats(o, np.array([r[f'ens_{v}_{o}'] for r in rows]), se_obs)
        out['table'][f'circ_{v}_{o}'] = stats(o, np.array([r[f'circ_{v}_{o}'] for r in rows]), np.array([r[f'mcse_{v}_{o}'] for r in rows]))
for nm in ('gc', 'gc0'):
    obs = np.array([r['obs_F'] for r in rows]); se = np.array([r['se_F'] for r in rows])
    p = np.array([r[nm + '_F'] for r in rows]); c = np.array([r['gc_cal_F'] for r in rows])
    d = obs - p
    out['table'][nm + '_F'] = dict(chi2_diag=float(np.sum(d ** 2 / (se ** 2 + c ** 2))), chi2_stat_only=float(np.sum(d ** 2 / se ** 2)),
                                    meanz=float(np.mean(d / np.hypot(se, c))), rms=float(np.sqrt(np.mean(d ** 2))))

# counting rules, Z1, exact chain
obs = np.array([r['obs_Z1'] for r in rows]); se = np.array([r['se_Z1'] for r in rows]); calz = np.array([r['cal_Z1'] for r in rows])
lams = np.array(rows[0]['lams'])
rules = {}
for nm in rows[0]['rules']:
    P = np.array([r['rules'][nm] for r in rows])
    chi = ((obs[:, None] - P) ** 2 / (se ** 2 + calz ** 2)[:, None]).sum(0)
    i1 = int(np.argmin(np.abs(lams - 1))); ib = int(np.argmin(chi))
    rules[nm] = dict(chi2_at_1=float(chi[i1]), best_scale=float(lams[ib]), chi2_best=float(chi[ib]))
out['rules'] = rules

# Theorems 2 and 4
rng = np.random.default_rng(1)
Z = np.ones(200000, np.int64)
for t in range(24):
    Z += rng.binomial(Z, 2 / 3)
W = Z * 0.6 ** 24
ly = np.linspace(math.log(1e-10), math.log(1e6), 40001)
n0 = np.ceil((ly - math.log(1e-7)) / math.log(5 / 3)).clip(0)
x = np.exp(ly) * 0.6 ** n0
for n in range(int(n0.max())):
    x = np.where(n < n0, 5 * x / 3 - 8 * x * x / 9, x)
psi = lambda y: np.interp(np.log(np.maximum(y, 1e-300)), ly, x, left=0.0)
th2, th4, e4se = [], [], []
for r in rows:
    N, L = r['N'], r['d'] // 2
    rm = r14.EMEM[(r['folder'], N)][0]
    f, g = 1 - 4 / 3 * R2Q, 1 - 2 * rm
    e = 1.0
    for t in range(L):
        e = (g * f) ** 2 * e * (1 + 2 * g * e) / 3
    th2.append((1 - 2 * PS) * e)
    al, be, theta = -N * math.log(f), -N * math.log(g), (5 / 3) ** L / N
    ex = np.zeros_like(W)
    yprev = psi(theta * W)
    for k in range(1, 70):
        y = psi(theta * W * 0.6 ** k)
        ex += 2 * al * (y - y * y / 2) + be * (y + yprev)
        yprev = y
    v = np.exp(-ex)
    th4.append((1 - 2 * PS) * v.mean()); e4se.append(v.std() / len(v) ** .5)
th2, th4 = np.array(th2), np.array(th4)
full = np.array([r['ens_full_Z1'] for r in rows])
out['th2'] = dict(stats('Z1', th2, se), maxgap_chain=float(np.abs(th2 - full).max()), values=[float(v) for v in th2])
out['th4'] = dict(stats('Z1', th4, se), maxgap_chain=float(np.abs(th4 - full).max()), mcse=float(max(e4se)), values=[float(v) for v in th4])
out['points'] = [[r['folder'], r['N'], r['d']] for r in rows]
json.dump(out, open(dst, 'w'))

print('refit', {k: float('%.4g' % v) for k, v in cal.items()})
for k, v in out['table'].items():
    print('%-22s ' % k + ' '.join('%s=%.4g' % (a, b) for a, b in v.items() if a != 'z'))
for k, v in rules.items():
    print(k, v)
for k in ('th2', 'th4'):
    print(k, ' '.join('%s=%.4g' % (a, b) for a, b in out[k].items() if a not in ('z', 'values')))
for r, a, b in zip(rows, th2, th4):
    print(r['folder'], r['N'], r['d'], 'shots', r['shots'], 'Z1 %.4f(%.0f) chain %.4f circ %.4f nomid %.4f th4 %.4f | F %.4f(%.0f) circ %.4f gc %.4f' % (
        r['obs_Z1'], 1e4 * r['se_Z1'], r['ens_full_Z1'], r['circ_full_Z1'], r['circ_nomid_Z1'], b, r['obs_F'], 1e4 * r['se_F'], r['circ_full_F'], r['gc_F']))
ks = np.array([r['ks_theta'][0] * r['ks_theta'][1] ** .5 for r in rows]); kp = np.array([r['ks_phi'][0] * r['ks_phi'][1] ** .5 for r in rows])
print('KS sqrt(n)D theta max %.2f phi max %.2f' % (ks.max(), kp.max()), 'u mean', np.mean([r['ks_theta'][2] for r in rows]), 'u2', np.mean([r['ks_theta'][3] for r in rows]))
print('bad', sum(len(r['struct']['bad']) for r in rows), 'circuits', sum(r['struct']['circuits'] for r in rows),
      'mirrorcos', max(r['struct']['mirror_cos_max'] for r in rows), 'sv', sum(r['struct']['sv_checked'] for r in rows),
      'svbad', sum(r['struct']['sv_bad'] for r in rows), 'svminp', min(r['struct']['sv_minprob'] for r in rows))
