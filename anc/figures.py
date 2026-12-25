"""Figures for the paper.  usage: python figures.py   (reads data/points.json, writes ../figures/)"""
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'data', 'points.json')))
FIGS = os.path.join(HERE, '..', 'figures')
os.makedirs(FIGS, exist_ok=True)

BLUE, ORANGE, AQUA, PURPLE, INK, GRID = '#257de0', '#f47230', '#00a383', '#8e54c9', '#191919', '#dddddd'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': .6, 'legend.frameon': False, 'mathtext.fontset': 'cm',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
PTS = D['points']
P_SPAM = 1.47e-3


def pick(folder, N=None):
    return [p for p in PTS if p['folder'] == folder and (N is None or p['N'] == N)]


def col(rows, key):
    return np.array([r[key] for r in rows], float)


def err(rows, o):
    return np.hypot(col(rows, 'se_' + o), col(rows, 'cal_' + o))


def data(ax, x, rows, o, **kw):
    ax.errorbar(x, col(rows, 'obs_' + o), err(rows, o), fmt='o', ms=4, color=INK, capsize=2, lw=1, zorder=5,
                label=kw.pop('label', 'device'), **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


# 1. the limit profile and the finite chain; the weight distribution
def fig_profile():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={'wspace': .3})
    pr = D['profile']
    a.plot(pr['theta'], pr['v'], color=INK, lw=1.4, label='limit of Theorem 1.2')
    for (N, c, m) in (('56', BLUE, 'o'), ('128', ORANGE, 's'), ('256', AQUA, '^')):
        t, v = zip(*D['profile_pts'][N])
        a.plot(t, v, m, color=c, ms=4.5, label=r'$N=%s$' % N)
    a.set_xscale('log')
    a.set_xlabel(r'$\theta=(5/3)^L/N$')
    a.set_ylabel(r'$(T^L\mathbf{1})_1$')
    a.legend(fontsize=8)
    W = np.array(D['wdist'])          # layers 1..14, weights 0..56
    im = b.imshow(np.clip(W.T, 1e-4, None), origin='lower', aspect='auto', cmap='viridis',
                  norm=LogNorm(1e-4, 1), extent=(.5, W.shape[0] + .5, -.5, 56.5))
    b.grid(False)
    b.axhline(42, color='white', lw=.8, ls='--')
    b.set_xlabel(r'layer')
    b.set_ylabel(r'weight $k$')
    fig.colorbar(im, ax=b, label='probability', pad=.02)
    save(fig, 'fig_profile')


# 2. single-qubit echo against depth
def fig_depth():
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 3.9), sharex='col', sharey='row',
                           gridspec_kw={'height_ratios': [2.4, 1], 'hspace': .06, 'wspace': .06})
    for c, (folder, N, title) in enumerate((('N56_depths', 56, r'$N=56$'), ('N40_verification', 40, r'$N=40$'))):
        rows = pick(folder, N)
        d = col(rows, 'd')
        a, r = ax[0, c], ax[1, c]
        data(a, d, rows, 'Z1')
        a.plot(d, col(rows, 'circ_full_Z1'), 'x', color=BLUE, ms=6, mew=1.5, label='given pairings', zorder=6)
        a.plot(d, col(rows, 'ens_full_Z1'), color=BLUE, lw=1.2, label='average over pairings')
        if N == 56:
            lim = D['limit56']
            a.plot(2 * np.array(lim['L']), lim['v'], color=ORANGE, lw=1.1, ls='--', label='limit profile')
            a.plot(2 * np.arange(1, 17), D['branch56'], color=AQUA, lw=1.1, ls=':', label='branching')
        a.set_title(title, fontsize=9)
        a.set_xlim(7, 25 if N == 56 else 21)
        a.set_ylim(0, 1.0)
        a.set_xticks([8, 12, 16, 20, 24] if N == 56 else [8, 12, 16, 20])
        res = col(rows, 'obs_Z1') - col(rows, 'circ_full_Z1')
        r.axhline(0, color=BLUE, lw=1)
        r.errorbar(d, res, np.hypot(col(rows, 'mcse_full_Z1'), col(rows, 'cal_Z1')), fmt='o', ms=4, color=INK, capsize=2, lw=1)
        r.set_ylim(-.06, .06)
        r.set_xlabel(r'two-qubit depth $d$')
    ax[0, 0].set_ylabel(r'echo $Z_1$')
    ax[1, 0].set_ylabel('data minus\ngiven pairings')
    ax[0, 0].legend(fontsize=7.5, loc='lower left')
    save(fig, 'fig_depth')


# 3. return probability and 16-body parity
def fig_obs():
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.3), sharex='col', sharey='row',
                           gridspec_kw={'hspace': .08, 'wspace': .06})
    for c, (folder, N, title) in enumerate((('N56_depths', 56, r'$N=56$'), ('N40_verification', 40, r'$N=40$'))):
        rows = pick(folder, N)
        d = col(rows, 'd')
        for k, o in enumerate(('F', 'Z16')):
            a = ax[k, c]
            data(a, d, rows, o)
            a.plot(d, col(rows, 'circ_full_' + o), 'x', color=BLUE, ms=6, mew=1.5, label='given pairings', zorder=6)
            a.plot(d, col(rows, 'ens_full_' + o), color=BLUE, lw=1.2, label='average over pairings')
            if o == 'F':
                a.plot(d, col(rows, 'gc_F'), color=ORANGE, lw=1.1, ls='--', label='gate counting formula')
            a.set_xlim(7, 25 if N == 56 else 21)
            a.set_xticks([8, 12, 16, 20, 24] if N == 56 else [8, 12, 16, 20])
        ax[0, c].set_title(title, fontsize=9)
        ax[1, c].set_xlabel(r'two-qubit depth $d$')
    ax[0, 0].set_ylabel(r'return probability $F$')
    ax[1, 0].set_ylabel(r'parity $Z_{16}$')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=7.5,
               bbox_to_anchor=(.5, .93))
    save(fig, 'fig_obs')


# 4. size dependence at depth 12
def fig_size():
    rows = pick('N_scan_depth12') + [p for p in pick('N56_depths') if p['d'] == 12]
    N = col(rows, 'N')
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.2), gridspec_kw={'wspace': .38})
    for a, (o, lab) in zip(ax, (('Z1', r'$Z_1$'), ('F', r'$F$'), ('Z16', r'$Z_{16}$'))):
        data(a, N, rows, o)
        a.plot(N, col(rows, 'circ_full_' + o), 'x', color=BLUE, ms=6, mew=1.5, label='given pairings', zorder=6)
        a.plot(N, col(rows, 'ens_full_' + o), color=BLUE, lw=1.2, label='average over pairings')
        a.set_xlabel(r'qubits $N$')
        a.set_title(lab, fontsize=9)
        a.set_xticks([16, 24, 32, 40, 48, 56])
    ax[1].legend(fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.28))
    save(fig, 'fig_size')


# 5. standardised residuals, both placements of the memory noise
def fig_resid():
    idx = {(p['folder'], p['N'], p['d']): i for i, p in enumerate(PTS)}
    order = pick('N56_depths') + pick('N40_verification') + pick('N_scan_depth12')
    # the arrays in D['z'] are stored in (folder, N, d) order, not in the order of PTS
    zkeys = sorted(idx)
    perm = [zkeys.index((p['folder'], p['N'], p['d'])) for p in order]
    x = np.arange(len(order))
    lab = ['%d,%d' % (p['N'], p['d']) for p in order]
    fig, ax = plt.subplots(3, 1, figsize=(6.3, 4.4), sharex=True, gridspec_kw={'hspace': .12})
    for a, (o, name) in zip(ax, (('Z1', r'$Z_1$'), ('F', r'$F$'), ('Z16', r'$Z_{16}$'))):
        a.axhspan(-2, 2, color=GRID, alpha=.5, lw=0)
        a.axhline(0, color=INK, lw=.7)
        a.plot(x - .12, np.array(D['z']['full_' + o])[perm], 'o', color=BLUE, ms=4,
               label='memory noise before every layer')
        a.plot(x + .12, np.array(D['z']['nomid_' + o])[perm], 's', color=ORANGE, ms=3.5,
               mfc='none', label='middle step omitted')
        for v in (7.5, 14.5):
            a.axvline(v, color=INK, lw=.6, ls=':')
        a.set_ylabel(name)
        a.set_ylim(-4, 4)
    ax[0].legend(fontsize=7.5, ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.0))
    ax[2].set_xticks(x, lab, rotation=90, fontsize=7.5)
    ax[2].set_xlabel(r'$N,d$')
    save(fig, 'fig_resid')


# 6. five ways of counting the damped sites
def fig_rules():
    order = pick('N56_depths') + pick('N40_verification') + pick('N_scan_depth12')
    R = {(r['folder'], r['N'], r['d']): r for r in D['rules']}
    obs = col(order, 'obs_Z1')
    e = err(order, 'Z1')
    fig, a = plt.subplots(figsize=(4.3, 3.9))
    a.plot([0, 1], [0, 1], color=INK, lw=.8)
    for key, lab, c, m in (('support', 'support chain', BLUE, 'o'), ('design2', '2-design chain', AQUA, '^'),
                           ('cone', 'light cone', ORANGE, 's'), ('own', 'gates on the qubit', PURPLE, 'D'),
                           ('all', 'all gates', '#b03a48', 'v')):
        pred = np.array([R[(p['folder'], p['N'], p['d'])][key] for p in order])
        a.errorbar(pred, obs, e, fmt=m, ms=4, color=c, lw=.8, label=lab, mfc='none')
    a.set_xlim(0, 1)
    a.set_ylim(.3, 1)
    a.set_xlabel(r'predicted $Z_1$')
    a.set_ylabel(r'measured $Z_1$')
    a.legend(fontsize=7.5, loc='lower right')
    save(fig, 'fig_rules')


for f in (fig_profile, fig_depth, fig_obs, fig_size, fig_resid, fig_rules):
    f()
    print(f.__name__, 'ok')
