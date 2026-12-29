"""
chao_baseline.py — the method of Chao, Rekhi, Mittal & Tabor (2023, Mol Syst Des Eng 8:1146) reimplemented from the paper
and trained on our labels and splits, as a benchmark for the ISMB paper. Their code carries no license and no trained
weights, so neither is used.

Features: bag of amino-acid interactions (BAAI), counts of non-adjacent residue pairs (|i - j| >= 2) of each of the 210
unordered amino-acid pair types, each pair weighted by |i - j|^-0.5. Network: two hidden layers of 100 units with swish
(SiLU) activation, Adam at learning rate 1e-4, early stopping on 10 percent of the training clusters. Three seeds.

  (a) as published: BAAI plus temperature as one input, trained on the plain CALVADOS-2 ln Rg at 278-320 K (the only
      force field with plain sizes at several temperatures); the response at 300 K is the slope of the predicted ln Rg,
      100 d ln Rg / dT by central difference over +-5 K, the plain-force-field response the method can learn.
  (b) their features with our target: BAAI alone predicting the calibrated total response, per force field.
Splits: the viral holdout of train.py (test on every viral chain; train on non-viral chains outside the viral clusters).
Measured series: predictions for every construct, scored on the rows of benchmarks/experiment_table.csv.

  python chao_baseline.py
Output: analysis/ml_stage2/benchmarks/chao_viral.csv, chao_constructs.csv, chao_experiment.csv, chao_summary.txt
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.dont_write_bytecode = True
BM = os.environ['BENDER_MT_ROOT']
DATA = f'{BM}/analysis/ml_stage2'
OUT = f'{DATA}/benchmarks'
FASTAS = [f'{BM}/gaivi_staging/GAIVI_AMEND5/calvados/forms.fasta', f'{BM}/gaivi_staging/GAIVI_AMEND5S/calvados/forms.fasta']
AA = 'ACDEFGHIKLMNPQRSTVWY'
PAIRS = {p: k for k, p in enumerate(itertools.combinations_with_replacement(AA, 2))}
TEMPS = [278, 288, 300, 310, 320]
SEEDS = (0, 1, 2)


def baai(seq):
    x = np.zeros(len(PAIRS))
    s = [a for a in seq if a in AA]
    idx = np.array([AA.index(a) for a in s])
    n = len(idx)
    for i in range(n - 2):
        j = np.arange(i + 2, n)
        w = (j - i) ** -0.5
        for jj, ww in zip(j, w):
            a, b = sorted((s[i], s[jj]))
            x[PAIRS[(a, b)]] += ww
    return x


def read_fasta(p):
    out, k = {}, None
    for line in open(p):
        line = line.strip()
        if line.startswith('>'):
            k = line[1:]
            out[k] = ''
        elif k:
            out[k] += line
    return out


def fit(X, y, groups, seed, max_epochs=400, patience=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    va_g = set(rng.choice(ug, max(1, len(ug) // 10), replace=False))
    va = np.isin(groups, list(va_g))
    mu, sd = X[~va].mean(0), X[~va].std(0) + 1e-8
    ym, ys = y[~va].mean(), y[~va].std()
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y - ym) / ys, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 100), nn.SiLU(), nn.Linear(100, 100), nn.SiLU(), nn.Linear(100, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    tr = np.where(~va)[0]
    best, best_state, wait = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            opt.zero_grad()
            loss = ((net(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xt[va]).squeeze(1) - yt[va]) ** 2).mean())
        if v < best - 1e-5:
            best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(Xn):
        with torch.no_grad():
            return net(torch.tensor((Xn - mu) / sd, dtype=torch.float32)).squeeze(1).numpy() * ys + ym
    return predict


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    L = pd.read_csv(f'{DATA}/labels.csv')
    seqs = {i: s for i, s in zip(L.id, L.sequence)}
    F = {i: baai(s) for i, s in seqs.items()}
    cons = {}
    for f in FASTAS:
        cons.update(read_fasta(f))
    FC = {k: baai(s) for k, s in cons.items()}
    vg = set(L.group[L.kingdom == 'Viruses'])
    rows, crow = [], []
    # (a) as published: BAAI + T on plain CALVADOS-2 ln Rg
    d = L[L.ff == 'C'].reset_index(drop=True)
    tr = d[~d.group.isin(vg)]
    te = d[d.kingdom == 'Viruses']
    Xa = np.vstack([np.r_[F[i], (t - 300) / 50.0] for i in tr.id for t in TEMPS])
    ya = np.concatenate([[r[f'lnRg_{t}'] for t in TEMPS] for _, r in tr.iterrows()])
    ga = np.repeat(tr.group.values, len(TEMPS))
    ok = np.isfinite(ya)
    chi_te, chi_c = [], []
    for s in SEEDS:
        pr = fit(Xa[ok], ya[ok], ga[ok], s)

        def slope(feats):
            hi = pr(np.c_[feats, np.full(len(feats), 5 / 50.0)])
            lo = pr(np.c_[feats, np.full(len(feats), -5 / 50.0)])
            return 100 * (hi - lo) / 10.0
        chi_te.append(slope(np.vstack([F[i] for i in te.id])))
        chi_c.append(slope(np.vstack(list(FC.values()))))
    pa = np.mean(chi_te, 0)
    rows.append({'model': 'Chao et al. method, BAAI + T on plain sizes', 'ff': 'CALVADOS-2', 'target': 'total',
                 'R2': r2(te.total.values, pa)})
    rows.append({'model': 'Chao et al. method, BAAI + T on plain sizes', 'ff': 'CALVADOS-2', 'target': 'plain chi300',
                 'R2': r2(te.chi_300.values, pa)})
    crow += [{'set': k, 'ff': 'C', 'model': 'Chao et al. method (plain sizes)', 'pred': v}
             for k, v in zip(FC, np.mean(chi_c, 0))]
    # (b) their features, our target
    for ff, name in (('C', 'CALVADOS-2'), ('R', 'Mpipi-Recharged')):
        d = L[L.ff == ff].reset_index(drop=True)
        tr = d[~d.group.isin(vg) & d.total.notna()]
        te = d[(d.kingdom == 'Viruses') & d.total.notna()]
        Xtr, Xte = np.vstack([F[i] for i in tr.id]), np.vstack([F[i] for i in te.id])
        P, PC = [], []
        for s in SEEDS:
            pr = fit(Xtr, tr.total.values, tr.group.values, s)
            P.append(pr(Xte))
            PC.append(pr(np.vstack(list(FC.values()))))
        rows.append({'model': 'Chao et al. features, calibrated total', 'ff': name, 'target': 'total',
                     'R2': r2(te.total.values, np.mean(P, 0))})
        crow += [{'set': k, 'ff': ff, 'model': 'Chao et al. features (calibrated total)', 'pred': v}
                 for k, v in zip(FC, np.mean(PC, 0))]
    V, C = pd.DataFrame(rows), pd.DataFrame(crow)
    V.to_csv(f'{OUT}/chao_viral.csv', index=False)
    C.to_csv(f'{OUT}/chao_constructs.csv', index=False)
    E = pd.read_csv(f'{OUT}/experiment_table.csv')
    for m in C.model.unique():
        sub = C[C.model == m].set_index(['set', 'ff']).pred
        E[m] = [sub.get((s, f), np.nan) for s, f in zip(E.set, E.ff)]
    E.to_csv(f'{OUT}/chao_experiment.csv', index=False)
    summ = []
    for subset, sel in (('CALVADOS-2 rows', E.ff == 'C'), ('all rows', E.ff.notna())):
        e = E[sel]
        comp = e.measured < -2 * e.measured_se.fillna(0)
        for m in ['ResponseNet', 'plain ResponseNet', 'calibrated simulations', 'plain simulations'] + list(C.model.unique()):
            if e[m].notna().sum() == 0:
                continue
            ee = e[e[m].notna()]
            cc = comp[e[m].notna()]
            summ.append({'subset': subset, 'model': m, 'n': len(ee), 'MAE': float((ee[m] - ee.measured).abs().mean()),
                         'sign_right_where_compacting': float((ee[m][cc] < 0).mean())})
    S = pd.DataFrame(summ)
    txt = 'Viral holdout\n' + V.round(3).to_string(index=False) + '\n\nMeasured series\n' + S.round(3).to_string(index=False)
    open(f'{OUT}/chao_summary.txt', 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
