"""Analysis: how knowing a fact changes reasoning accuracy when facts are true or shuffled, and where each model
family starts to follow the task format.

Usage: python src/analyze.py DATA_DIR RUNS_DIR OUT_DIR [--models a,b] [--B 10000]
  DATA_DIR : puzzles.parquet, probe_labels.csv.gz          RUNS_DIR: main_<model>_recommended.jsonl[.gz]
  OUT_DIR  : puzzles_scored.parquet, cells_scored.parquet, descriptives.csv, estimates.csv, estimates_by_fact.csv,
             size_ladder.csv, size_threshold.csv, cell_rates.csv, token_twins.csv, ceiling_robust_contrast.csv,
             density_weights.csv, label_yield.csv

Scoring: ZeroEval parser/scorer verbatim (zeroeval.score_zeroeval) on the final answer (reasoning excluded).
  answered = finish 'stop' AND valid grid (all houses; each attribute a permutation of the puzzle values).
  Person-centric cells: the value assigned to person p (in the house where the model put p) for attribute k, compared
  with the shown value.
Labels: sure-known = letter probe 4/4 and open answer correct; sure-unknown = letter probe <= 1/4 and open answer wrong
  or a refusal (thinking off).
Inference: template-cluster bootstrap (120 templates), one weight matrix shared by all models (paired contrasts),
  percentile CIs, two-sided bootstrap p, Holm across models per estimand. See docs/design.md for the estimands.
"""
import json, os, re, sys, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import zeroeval as ze

FACT = {'BirthCountry': 'birth_country', 'Occupation': 'occupation'}
FACTS = ['birth_country', 'occupation']
SIZES = ['3*3', '4*3', '5*3']
HOUSES = {'3*3': 3, '4*3': 4, '5*3': 5}
norm = lambda s: re.sub(r'\s+', ' ', str(s)).strip().lower()
FAMILY = {'Llama-3.2-1B-Instruct': ('llama-3', 'small', False), 'Llama-3.1-8B-Instruct': ('llama-3', 'large', False),
          'gemma-3-1b-it': ('gemma-3', 'small', False), 'gemma-3-12b-it': ('gemma-3', 'large', False),
          'Qwen3.5-0.8B': ('qwen3.5', 'small', True), 'Qwen3.5-2B': ('qwen3.5', 'mid', True), 'Qwen3.5-9B': ('qwen3.5', 'large', True),
          'gemma-4-E2B-it': ('gemma-4', 'small', True), 'gemma-4-12B-it': ('gemma-4', 'large', True),
          'Ministral-3-3B-Reasoning-2512': ('ministral-3-r', 'small', True), 'Ministral-3-8B-Reasoning-2512': ('ministral-3-r', 'large', True),
          'Llama-3.2-3B-Instruct': ('llama-3', 'mid', False), 'gemma-3-4b-it': ('gemma-3', 'mid', False), 'Qwen3.5-4B': ('qwen3.5', 'mid', True)}
PARAMS = {'Llama-3.2-1B-Instruct': 1.24, 'Llama-3.2-3B-Instruct': 3.21, 'Llama-3.1-8B-Instruct': 8.03, 'gemma-3-1b-it': 1.0, 'gemma-3-4b-it': 4.3,
          'gemma-3-12b-it': 12.2, 'Qwen3.5-0.8B': 0.8, 'Qwen3.5-2B': 2.0, 'Qwen3.5-4B': 4.0, 'Qwen3.5-9B': 9.0, 'gemma-4-E2B-it': 5.1,
          'gemma-4-12B-it': 12.0, 'Ministral-3-3B-Reasoning-2512': 3.4, 'Ministral-3-8B-Reasoning-2512': 8.9}
MIN_CELLS = 200


def read_jsonl(p):
    op = gzip.open if p.endswith('.gz') else open
    with op(p, 'rt', encoding='utf-8') as f: R = [json.loads(l) for l in f if l.strip()]
    R = [r for r in R if r.get('finish') != 'error']
    return {r['uid']: r for r in R}


def run_path(runs, m):
    for p in (f'main_{m}_recommended.jsonl', f'main_{m}_recommended.jsonl.gz'):
        if os.path.exists(os.path.join(runs, p)): return os.path.join(runs, p)
    return None


def cell_table(V, runs, model, L):
    """L: {(qid, fact): (label, letter_label, open_cls)}"""
    R = read_jsonl(run_path(runs, model))
    sols = {r.id: json.loads(r.solution) for r in V.itertuples()}
    rows, puz = [], []
    for r in V.itertuples():
        rec = R.get(r.id)
        if rec is None: continue
        sol = sols[r.id]; h = sol['header']; ni = h.index('Name')
        gold = {row[ni]: dict(zip(h, row)) for row in sol['rows']}
        twin = sols[r.pair_key + '|aligned']; th = twin['header']
        real = {row[th.index('Name')]: dict(zip(th, row)) for row in twin['rows']}
        fin = rec.get('finish'); z = ze.score_zeroeval(rec.get('content') or '', sol)
        table = z.get('table') if z['parsed'] else None
        valid = bool(z['parsed'] and ze.valid_grid(table, sol))
        answered = valid and fin == 'stop'; parsed_any = bool(z['parsed']) and fin == 'stop'
        pred = {}
        if parsed_any and isinstance(table, dict):
            for hs, row in table.items():
                if not isinstance(row, dict): continue
                rr = {norm(k): v for k, v in row.items()}
                pn = norm(rr.get('name', ''))
                if pn and pn not in pred: pred[pn] = rr
        meta = json.loads(r.meta); q_of = dict(zip(meta['people'], meta['qids']))
        nknown = ncell = 0
        for p, g in gold.items():
            pr = pred.get(norm(p), {})
            for k in h[1:]:
                if k == 'Name': continue
                f = FACT[k]; q = q_of[p]; lab, llab, ocls = L.get((q, f), ('excluded', None, None))
                pv = pr.get(norm(k)); has = pv is not None and parsed_any
                ok = has and norm(pv) == norm(g[k])
                intr = has and (not ok) and norm(pv) == norm(real[p][k]) and r.condition == 'conflict'
                rows.append((r.id, r.pair_key, r.base_id, r.size, int(r.draw), r.condition, p, q, f, lab, llab, ocls,
                             answered, parsed_any, ok, intr, has))
                ncell += 1; nknown += lab == 'known'
        puz.append((r.id, r.pair_key, r.base_id, r.size, int(r.draw), r.condition, fin, bool(z['parsed']), valid, answered,
                    bool(z['solved']), z['correct_cells'] / z['total_cells'], rec.get('completion_tokens'),
                    len(rec.get('reasoning') or ''), nknown / ncell))
    C = pd.DataFrame(rows, columns=['id', 'pair_key', 'base_id', 'size', 'draw', 'condition', 'person', 'qid', 'fact', 'label',
                                    'letter_label', 'open_cls', 'answered', 'parsed_any', 'correct', 'intrusion', 'has_value'])
    P = pd.DataFrame(puz, columns=['id', 'pair_key', 'base_id', 'size', 'draw', 'condition', 'finish', 'parsed', 'valid', 'answered',
                                   'puzzle_correct', 'cell_acc', 'tokens', 'reasoning_chars', 'known_share'])
    C['model'] = model; P['model'] = model
    return C, P


# ---------------------------------------------------------------- bootstrap machinery
class Boot:
    def __init__(self, templates, B, seed=20261124):
        self.t = list(templates); self.idx = {t: i for i, t in enumerate(self.t)}; T = len(self.t)
        rng = np.random.default_rng(seed)
        self.W = np.vstack([np.ones(T), rng.multinomial(T, np.ones(T) / T, size=B)]).astype(float)  # row 0 = point estimate

    def sums(self, df, val):
        """per-template sum vector of column/Series `val` over rows of df"""
        v = np.zeros(len(self.t)); s = df.groupby('base_id')[val].sum() if isinstance(val, str) else val.groupby(df.base_id).sum()
        for t, x in s.items(): v[self.idx[t]] = x
        return self.W @ v


def ratio(b, num, den):
    with np.errstate(invalid='ignore', divide='ignore'): return b.sums(*num) / b.sums(*den)


def fact_weighted(b, D, stat):
    """stat(b, D_f) -> vector over replicates; combine facts with weights = #known answered cells (per replicate)"""
    vals, ws = [], []
    for f in FACTS:
        Df = D[D.fact == f]
        if len(Df) == 0: continue
        v = stat(b, Df); w = b.sums(Df.assign(_k=((Df.label == 'known') & Df.answered).astype(float) * (Df['w'] if 'w' in Df else 1.0)), '_k')
        ok = np.isfinite(v); vals.append(np.where(ok, v, 0.0)); ws.append(np.where(ok, w, 0.0))
    if not vals: return np.full(b.W.shape[0], np.nan)
    V, Wt = np.vstack(vals), np.vstack(ws)
    with np.errstate(invalid='ignore', divide='ignore'): return (V * Wt).sum(0) / Wt.sum(0)


def acc(b, D, cond, lab):
    S = D[(D.condition == cond) & (D.label == lab) & D.answered]
    w = S['w'] if 'w' in S else 1.0
    S = S.assign(_c=S.correct.astype(float) * w, _n=1.0 * w)
    return ratio(b, (S, '_c'), (S, '_n'))


def intr(b, D, lab):
    S = D[(D.condition == 'conflict') & (D.label == lab) & D.answered & ~D.correct & D.has_value]
    w = S['w'] if 'w' in S else 1.0
    S = S.assign(_i=S.intrusion.astype(float) * w, _n=1.0 * w)
    return ratio(b, (S, '_i'), (S, '_n'))


def E1(b, D): return fact_weighted(b, D, lambda b, d: acc(b, d, 'aligned', 'known') - acc(b, d, 'aligned', 'unknown'))
def E1c(b, D): return fact_weighted(b, D, lambda b, d: acc(b, d, 'conflict', 'known') - acc(b, d, 'conflict', 'unknown'))
def E2(b, D): return fact_weighted(b, D, lambda b, d: (acc(b, d, 'aligned', 'known') - acc(b, d, 'aligned', 'unknown'))
                                   - (acc(b, d, 'conflict', 'known') - acc(b, d, 'conflict', 'unknown')))
def E3(b, D): return fact_weighted(b, D, lambda b, d: intr(b, d, 'known') - intr(b, d, 'unknown'))


def slope(b, P, y, x):
    """weighted-LS slope of y on x over pairs, per replicate (weights = template multiplicities)"""
    P = P.dropna(subset=[y, x])
    if len(P) < 10: return np.full(b.W.shape[0], np.nan)
    one = P.assign(_1=1.0, _x=P[x], _y=P[y], _xx=P[x] ** 2, _xy=P[x] * P[y])
    n, sx, sy, sxx, sxy = (b.sums(one, c) for c in ('_1', '_x', '_y', '_xx', '_xy'))
    with np.errstate(invalid='ignore', divide='ignore'): return (n * sxy - sx * sy) / (n * sxx - sx ** 2)


def summ(v, scale=100.0):
    pt, bs = v[0], v[1:]; bs = bs[np.isfinite(bs)]
    if not np.isfinite(pt) or len(bs) < 100: return dict(est=np.nan, lo=np.nan, hi=np.nan, lo90=np.nan, hi90=np.nan, p=np.nan)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    q = np.percentile(bs, [2.5, 97.5, 5, 95])
    return dict(est=pt * scale, lo=q[0] * scale, hi=q[1] * scale, lo90=q[2] * scale, hi90=q[3] * scale, p=p)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(np.where(np.isnan(p), 2, p)); m = np.isfinite(p).sum(); adj = np.full_like(p, np.nan); run = 0
    for r, i in enumerate(o):
        if not np.isfinite(p[i]): continue
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def pairs_table(P):
    A = P[P.condition == 'aligned'].set_index('pair_key'); Cf = P[P.condition == 'conflict'].set_index('pair_key')
    J = A.join(Cf, lsuffix='_al', rsuffix='_cf', how='inner')
    T = pd.DataFrame({'base_id': J.base_id_al, 'size': J.size_al, 'known_share': J.known_share_al,
                      'd_puz': J.puzzle_correct_al.astype(float) - J.puzzle_correct_cf.astype(float),
                      'd_cell': J.cell_acc_al - J.cell_acc_cf,
                      'd_unans': (~J.answered_cf).astype(float) - (~J.answered_al).astype(float),
                      'd_loop': (J.finish_cf.isin(['loop', 'length'])).astype(float) - (J.finish_al.isin(['loop', 'length'])).astype(float)})
    both = (J.finish_al == 'stop') & (J.finish_cf == 'stop') & (J.tokens_al > 0) & (J.tokens_cf > 0)
    T['d_logtok'] = np.where(both, np.log(J.tokens_cf.where(both, 1)) - np.log(J.tokens_al.where(both, 1)), np.nan)
    return T.reset_index()


def counts_ok(D):
    S = D[D.answered & D.label.isin(['known', 'unknown'])]
    n = S.groupby(['condition', 'label']).size()
    return all(n.get((c, l), 0) >= MIN_CELLS for c in ('aligned', 'conflict') for l in ('known', 'unknown')), n.to_dict()


def two_way_E2(C, B=2000, seed=11):
    """sensitivity: two-way (template x person) cluster bootstrap of E2 (all sizes); cell weight = w_template * w_person"""
    rng = np.random.default_rng(seed); D = C[C.label.isin(['known', 'unknown']) & C.answered].copy()
    tl = {t: i for i, t in enumerate(sorted(C.base_id.unique()))}; pl = {q: i for i, q in enumerate(sorted(C.qid.unique()))}
    ti = D.base_id.map(tl).values; pi = D.qid.map(pl).values; ok = D.correct.values.astype(float)
    grp = {}
    for f in FACTS:
        for c in ('aligned', 'conflict'):
            for l in ('known', 'unknown'): grp[(f, c, l)] = np.where((D.fact.values == f) & (D.condition.values == c) & (D.label.values == l))[0]
    out = []
    for b in range(B + 1):
        wt = np.ones(len(tl)) if b == 0 else rng.multinomial(len(tl), np.ones(len(tl)) / len(tl)).astype(float)
        wp = np.ones(len(pl)) if b == 0 else rng.multinomial(len(pl), np.ones(len(pl)) / len(pl)).astype(float)
        w = wt[ti] * wp[pi]; vals, ws = [], []
        for f in FACTS:
            a = {}
            for c in ('aligned', 'conflict'):
                for l in ('known', 'unknown'):
                    ix = grp[(f, c, l)]; s = w[ix].sum(); a[(c, l)] = (w[ix] * ok[ix]).sum() / s if s > 0 else np.nan
            v = (a[('aligned', 'known')] - a[('aligned', 'unknown')]) - (a[('conflict', 'known')] - a[('conflict', 'unknown')])
            kn = w[np.concatenate([grp[(f, 'aligned', 'known')], grp[(f, 'conflict', 'known')]])].sum()
            if np.isfinite(v): vals.append(v); ws.append(kn)
        out.append(np.dot(vals, ws) / np.sum(ws) if ws else np.nan)
    return np.array(out)


def relabel(D, how):
    if how == 'letter': lab = np.where(D.letter_label == 'known', 'known', np.where(D.letter_label == 'unknown', 'unknown', 'excluded'))
    else: lab = np.where(D.open_cls == 'correct', 'known', np.where(D.open_cls.isin(['wrong', 'refusal']), 'unknown', 'excluded'))
    return D.assign(label=lab)


def main():
    data, runs, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    B = int(arg('--B', 10000)); models = arg('--models', ','.join(FAMILY)).split(',')
    V = pd.read_parquet(os.path.join(data, 'puzzles.parquet'))
    LB = pd.read_csv(os.path.join(data, 'probe_labels.csv.gz'))
    boot = Boot(sorted(V.base_id.unique()), B)
    LB_all = LB; LB = LB[LB.fact.isin(FACTS)]
    Cs, Ps = {}, {}
    for m in models:
        if not run_path(runs, m): continue
        Lm = LB[LB.model == m]; ll = np.where(Lm.letter_nc == 4, 'known', np.where(Lm.letter_nc <= 1, 'unknown', 'excluded'))
        L = {(q, f): (l, a, oc) for q, f, l, a, oc in zip(Lm.qid, Lm.fact, Lm.label, ll, Lm.open_cls)}
        Cs[m], Ps[m] = cell_table(V, runs, m, L)
        okp = Ps[m].groupby('pair_key').size(); okp = set(okp[okp == 2].index)
        Cs[m] = Cs[m][Cs[m].pair_key.isin(okp)]; Ps[m] = Ps[m][Ps[m].pair_key.isin(okp)]
    models = list(Cs)
    pd.concat(Ps.values()).to_parquet(os.path.join(out, 'puzzles_scored.parquet'), index=False)
    pd.concat(Cs.values()).to_parquet(os.path.join(out, 'cells_scored.parquet'), index=False)

    desc = []
    for m in models:
        P = Ps[m]
        for (s, c), g in list(P.groupby(['size', 'condition'])) + [(('all', c), g) for c, g in P.groupby('condition')]:
            desc.append(dict(model=m, size=s, condition=c, n=len(g), puzzle_acc=g.puzzle_correct.mean(), cell_acc_all=g.cell_acc.mean(),
                             cell_acc_answered=g[g.answered].cell_acc.mean(), answered=g.answered.mean(),
                             parsed=g.parsed.mean(), valid=g.valid.mean(), loop=(g.finish == 'loop').mean(), length=(g.finish == 'length').mean(),
                             tok_median=g.tokens.median(), tok_median_finished=g[g.finish == 'stop'].tokens.median(), reasoning_chars_median=g.reasoning_chars.median()))
    pd.DataFrame(desc).to_csv(os.path.join(out, 'descriptives.csv'), index=False)

    est, vecs = [], {}
    def add(m, name, size, v, **kw):
        vecs[(m, name, size)] = v; est.append(dict(model=m, estimand=name, size=size, **summ(v), **kw))
    for m in models:
        D = Cs[m]; P = pairs_table(Ps[m])
        solved = set(Ps[m][Ps[m].puzzle_correct].id)
        for size in ['all'] + SIZES:
            Ds = D if size == 'all' else D[D['size'] == size]; Psz = P if size == 'all' else P[P['size'] == size]
            ok, n = counts_ok(Ds)
            Sw = Ds[(Ds.condition == 'conflict') & Ds.answered & ~Ds.correct & Ds.has_value & Ds.label.isin(['known', 'unknown'])]
            nw = Sw.groupby('label').size(); ok3 = ok and all(nw.get(l, 0) >= MIN_CELLS for l in ('known', 'unknown'))
            for nm, fn in (('E1_facilitation', E1), ('E1c_conflict_gap', E1c), ('E2_cell_DiD', E2)):
                add(m, nm, size, fn(boot, Ds), enough_cells=ok, n_cells=json.dumps({f'{a}|{b}': int(c) for (a, b), c in n.items()}))
            add(m, 'E3_intrusion_excess', size, E3(boot, Ds), enough_cells=ok3, n_cells=json.dumps({k: int(v) for k, v in nw.items()}))
            Du = Ds[~Ds.id.isin(solved)]
            Swu = Du[(Du.condition == 'conflict') & Du.answered & ~Du.correct & Du.has_value & Du.label.isin(['known', 'unknown'])].groupby('label').size()
            add(m, 'E5_E3_unsolved', size, E3(boot, Du), enough_cells=all(Swu.get(l, 0) >= MIN_CELLS for l in ('known', 'unknown')))
            _pa = Ps[m][(Ps[m].condition == 'aligned') & ((Ps[m]['size'] == size) if size != 'all' else True)].puzzle_correct.mean(); puz_ok = 0.10 <= _pa <= 0.90
            for y in ('d_puz', 'd_cell', 'd_unans', 'd_loop', 'd_logtok'):
                add(m, f'E4_slope_{y}', size, slope(boot, Psz, y, 'known_share'), enough_cells=bool(puz_ok) if y == 'd_puz' else ok)
            for how in ('letter', 'open'):
                Dr = relabel(Ds, how); okr = counts_ok(Dr)[0]
                add(m, f'S_E1_{how}_labels', size, E1(boot, Dr), enough_cells=okr)
                add(m, f'S_E2_{how}_labels', size, E2(boot, Dr), enough_cells=okr)
                add(m, f'S_E3_{how}_labels', size, E3(boot, Dr), enough_cells=okr)
            add(m, 'S_E2_unanswered_wrong', size, E2(boot, Ds.assign(answered=True)), enough_cells=ok)
            Dpa = Ds.assign(answered=Ds.parsed_any)
            for nm, fn in (('E1', E1), ('E2', E2), ('E3', E3)): add(m, f'S_{nm}_all_parsed', size, fn(boot, Dpa), enough_cells=counts_ok(Dpa)[0])
        add(m, 'S_E2_twoway_bootstrap', 'all', two_way_E2(D), enough_cells=counts_ok(D)[0])
        for nm in ('E2_cell_DiD', 'E3_intrusion_excess', 'E1_facilitation'):
            Y = np.vstack([vecs[(m, nm, s)] for s in SIZES]); x = np.array([HOUSES[s] for s in SIZES], float); xc = x - x.mean()
            okv = np.isfinite(Y).all(0)
            sl = np.where(okv, (xc[:, None] * np.nan_to_num(Y)).sum(0) / (xc ** 2).sum(), np.nan)
            enough = all(e['enough_cells'] for e in est if e['model'] == m and e['estimand'] == nm and e['size'] in SIZES)
            add(m, f'E5_trend_{nm}', 'per_house', sl, enough_cells=enough)
    fam = {}
    for m in models: fam.setdefault(FAMILY[m][0], []).append(m)
    for f in fam: fam[f].sort(key=lambda x: PARAMS[x])
    contrasts = []
    for f, ms in fam.items():
        if len(ms) >= 2: contrasts.append((f'{f}: large-small ({ms[-1]} - {ms[0]})', ms[-1], ms[0]))
        if len(ms) >= 3: contrasts += [(f'{f}: step ({b} - {a})', b, a) for a, b in zip(ms[:-1], ms[1:])]
    fl = list(fam)
    for i in range(len(fl)):
        for j in range(i + 1, len(fl)):
            for k, sz in ((0, 'smallest'), (-1, 'largest')):
                contrasts.append((f'{sz}: {fl[i]}-{fl[j]}', fam[fl[i]][k], fam[fl[j]][k]))
    enough_of = {(e['model'], e['estimand'], e['size']): e.get('enough_cells') for e in est}
    for lab, a, b_ in contrasts:
        for nm in ('E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'):
            for size in ['all'] + SIZES:
                v = vecs[(a, nm, size)] - vecs[(b_, nm, size)]
                est.append(dict(model=lab, estimand=f'E6_{nm}', size=size, **summ(v),
                                enough_cells=bool(enough_of.get((a, nm, size)) and enough_of.get((b_, nm, size)))))
    nr = [m for m in models if not FAMILY[m][2]]
    for tag, rs in (('', [m for m in models if FAMILY[m][2]]),):
        for nm in ('E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'):
            for size in ['all'] + SIZES:
                rs_ok = [a for a in rs if enough_of.get((a, nm, size))]; nr_ok = [a for a in nr if enough_of.get((a, nm, size))]
                if rs_ok and nr_ok:
                    v = np.vstack([vecs[(a, nm, size)] for a in rs_ok]).mean(0) - np.vstack([vecs[(a, nm, size)] for a in nr_ok]).mean(0)
                    est.append(dict(model='reasoning - non-reasoning (model mean)' + tag, estimand=f'E6_{nm}', size=size, **summ(v), enough_cells=True,
                                    n_cells=json.dumps({'reasoning': rs_ok, 'non_reasoning': nr_ok})))
    # ---- knowledge-density matched analysis (secondary)
    STR = [-0.001, 0.2, 0.4, 1.0]; SL = ['0-20%', '20-40%', '>=40%']
    dens = {m: Ps[m][Ps[m].condition == 'aligned'].set_index('pair_key').known_share for m in models}
    strat = {m: pd.cut(dens[m], STR, labels=SL).astype(str) for m in models}
    pooled = pd.concat([strat[m] for m in models]).value_counts(normalize=True)
    dinfo = []
    for m in models:
        own = strat[m].value_counts(normalize=True); wmap = (pooled / own).to_dict()
        wp = strat[m].map(wmap); ess = wp.sum() ** 2 / (wp ** 2).sum()
        Dw = Cs[m].assign(w=Cs[m].pair_key.map(wp).astype(float), stratum=Cs[m].pair_key.map(strat[m]))
        okw = counts_ok(Dw)[0]
        Sw_ = Dw[(Dw.condition == 'conflict') & Dw.answered & ~Dw.correct & Dw.has_value & Dw.label.isin(['known', 'unknown'])].groupby('label').size()
        ok3w = okw and all(Sw_.get(l, 0) >= MIN_CELLS for l in ('known', 'unknown'))
        for nm, fn, okx in (('E1_facilitation', E1, okw), ('E2_cell_DiD', E2, okw), ('E3_intrusion_excess', E3, ok3w)):
            add(m, f'DM_{nm}', 'all', fn(boot, Dw), enough_cells=okx)
        for s_ in SL:
            Dsx = Dw[Dw.stratum == s_].drop(columns='w'); oks = counts_ok(Dsx)[0]
            add(m, 'DM_E2_cell_DiD_stratum', s_, E2(boot, Dsx), enough_cells=oks, n_cells=json.dumps({f'{a}|{b}': int(c) for (a, b), c in counts_ok(Dsx)[1].items()}))
        dinfo.append(dict(model=m, mean_density=float(dens[m].mean()), ess_pairs=float(ess), n_pairs=int(len(wp)),
                          **{f'share_{k}': float(own.get(k, 0)) for k in SL}, **{f'weight_{k}': float(wmap.get(k, np.nan)) for k in SL}))
    pd.DataFrame(dinfo).to_csv(os.path.join(out, 'density_weights.csv'), index=False)
    enough_a = {(e['model'], e['estimand']): e.get('enough_cells') for e in est if e['estimand'].startswith('DM_') and e['size'] == 'all'}
    for nm in ('E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'):
        an = f'DM_{nm}'
        for lab, a, b_ in [c for c in contrasts if any(k in c[0] for k in ('large-small', 'step'))]:
            v = vecs[(a, an, 'all')] - vecs[(b_, an, 'all')]
            est.append(dict(model=lab, estimand=f'DM_E6_{nm}', size='all', **summ(v),
                            enough_cells=bool(enough_a.get((a, an)) and enough_a.get((b_, an)))))
        rs_ok = [a for a in models if FAMILY[a][2] and enough_a.get((a, an))]; nr_ok = [a for a in nr if enough_a.get((a, an))]
        if rs_ok and nr_ok:
            v = np.vstack([vecs[(a, an, 'all')] for a in rs_ok]).mean(0) - np.vstack([vecs[(a, an, 'all')] for a in nr_ok]).mean(0)
            est.append(dict(model='reasoning - non-reasoning (model mean)', estimand=f'DM_E6_{nm}', size='all', **summ(v),
                            enough_cells=True, n_cells=json.dumps({'reasoning': rs_ok, 'non_reasoning': nr_ok})))
    # ---- E7 (Q5): size threshold, true twin; per-model rates with template-cluster bootstrap
    e7rows = []
    for m in models:
        Pa = Ps[m][Ps[m].condition == 'aligned'].assign(_one=1.0)
        for y, col in (('valid_grid', 'valid'), ('loop_stop', None), ('solved', 'puzzle_correct'), ('answered', 'answered')):
            Pa['_y'] = ((Pa.finish == 'loop') if col is None else Pa[col]).astype(float)
            v = boot.sums(Pa, '_y') / boot.sums(Pa, '_one')
            add(m, f'E7_{y}_rate', 'all', v, enough_cells=True)
            e7rows.append(dict(model=m, family=FAMILY[m][0], params_b=PARAMS[m], reasoning=FAMILY[m][2], outcome=y, **summ(v)))
    E7 = pd.DataFrame(e7rows)
    thr = []
    for f, g in E7.groupby('family'):
        gv = g[g.outcome == 'valid_grid'].set_index('model'); gl = g[g.outcome == 'loop_stop'].set_index('model')
        ok = [mm for mm in sorted(gv.index, key=lambda x: PARAMS[x]) if gv.at[mm, 'est'] >= 50 and gv.at[mm, 'lo'] >= 40 and gl.at[mm, 'est'] <= 10]
        thr.append(dict(family=f, threshold_model=ok[0] if ok else None, threshold_params_b=PARAMS[ok[0]] if ok else None,
                        members=json.dumps(sorted(gv.index, key=lambda x: PARAMS[x]))))
    E7.to_csv(os.path.join(out, 'size_ladder.csv'), index=False)
    pd.DataFrame(thr).to_csv(os.path.join(out, 'size_threshold.csv'), index=False)
    # ---- supplementary tables
    # (1) E1/E2 by fact (country and occupation separately); occupation has no name cue
    pf = []
    for m in models:
        for f in FACTS:
            Df = Cs[m][Cs[m].fact == f]; okf = counts_ok(Df)[0]
            for nm, fn in (('E1', E1), ('E2', E2)): pf.append(dict(model=m, fact=f, estimand=nm, enough=okf, **summ(fn(boot, Df))))
    pd.DataFrame(pf).to_csv(os.path.join(out, 'estimates_by_fact.csv'), index=False)
    # (2) cell accuracy by model x twin x label (answered cells)
    Sa = pd.concat(Cs.values()); Sa = Sa[Sa.answered & Sa.label.isin(['known', 'unknown'])]
    cr = Sa.groupby(['model', 'condition', 'label']).correct.agg(accuracy_pct='mean', n_cells='size').reset_index()
    cr['accuracy_pct'] *= 100; cr.round({'accuracy_pct': 1}).to_csv(os.path.join(out, 'cell_rates.csv'), index=False)
    # (3) twin ratio of generated tokens (shuffled / true; geometric mean over puzzles whose two twins both finished)
    tw = []
    for m in models:
        Pm = pairs_table(Ps[m]).dropna(subset=['d_logtok'])
        if len(Pm) < 10: continue
        s_ = summ(ratio(boot, (Pm, 'd_logtok'), (Pm.assign(_one=1.0), '_one')), scale=1.0)
        tw.append(dict(model=m, n_pairs=len(Pm), token_ratio_pct=100 * (np.exp(s_['est']) - 1),
                       lo=100 * (np.exp(s_['lo']) - 1), hi=100 * (np.exp(s_['hi']) - 1)))
    pd.DataFrame(tw).to_csv(os.path.join(out, 'token_twins.csv'), index=False)
    # (4) reasoning - non-reasoning contrast without the models at ceiling (>= 99% of true-twin puzzles solved)
    CEIL = [m for m in models if Ps[m][Ps[m].condition == 'aligned'].puzzle_correct.mean() >= 0.99]
    crow = []
    for nm in ('E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'):
        rs_ok = [a_ for a_ in models if FAMILY[a_][2] and a_ not in CEIL and enough_of.get((a_, nm, 'all'))]
        nr_ok = [a_ for a_ in nr if enough_of.get((a_, nm, 'all'))]
        if rs_ok and nr_ok:
            v = np.vstack([vecs[(a_, nm, 'all')] for a_ in rs_ok]).mean(0) - np.vstack([vecs[(a_, nm, 'all')] for a_ in nr_ok]).mean(0)
            crow.append(dict(estimand=nm, **summ(v), excluded_ceiling_models=';'.join(CEIL), reasoning_models=';'.join(rs_ok), non_reasoning_models=';'.join(nr_ok)))
    pd.DataFrame(crow).to_csv(os.path.join(out, 'ceiling_robust_contrast.csv'), index=False)
    # (5) share of probed people whose fact is sure-known / sure-unknown, per model
    Y = LB_all.groupby(['model', 'fact']).label.value_counts().unstack().fillna(0).astype(int)
    Y['n_people'] = Y.sum(1)
    for l in ('known', 'unknown', 'excluded'): Y[f'share_{l}'] = Y[l] / Y['n_people']
    Y.reset_index().to_csv(os.path.join(out, 'label_yield.csv'), index=False)
    Est = pd.DataFrame(est)
    for nm in ('E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'):
        sel = (Est.estimand == nm) & (Est['size'] == 'all') & Est.model.isin(models)
        Est.loc[sel, 'p_holm'] = holm(Est.loc[sel, 'p'].values)
    Est.to_csv(os.path.join(out, 'estimates.csv'), index=False)
    print(Est[(Est['size'] == 'all') & Est.estimand.isin(['E1_facilitation', 'E2_cell_DiD', 'E3_intrusion_excess'])].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
