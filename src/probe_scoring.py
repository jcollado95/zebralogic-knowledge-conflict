"""Turn raw probe outputs into per-model knowledge labels.

For every model x person x fact:
  letter : predicted letter = highest-ranked top-20 first-token candidate that, stripped of spaces/'*'/'('/')'/'.'/':',
           is one of A-D; none in the top 20 -> unparsed (counts as wrong). letter_nc = number of correct rotations (0-4).
  cloze  : rank of the true option among the 4 (1 = best; ties are broken against the true option); option score =
           summed option-token log-probability / option length in characters.
  label  : known   = letter_nc == 4 AND cloze rank == 1
           unknown = letter_nc <= 1 AND cloze rank >= 3
           excluded otherwise.

Usage: python src/probe_scoring.py data/probe_key.parquet data/probe_questions.parquet RUNS_DIR OUT.csv.gz [--models a,b]
  RUNS_DIR holds probe_<model>_greedy.jsonl[.gz] written by run_models.py --probe
"""
import sys, os, json, gzip, math
import numpy as np, pandas as pd

L = 'ABCD'


def letter(top):
    for tok, lp in top or []:
        t = tok.strip().strip('*().:').upper()
        if t in L and len(t) == 1: return t
    return None


def letter_mass(top): return sum(math.exp(lp) for tok, lp in (top or []) if tok.strip().strip('*().:').upper() in set(L))


def label(nc, rank):
    if pd.isna(nc) or pd.isna(rank): return 'excluded'
    if nc == 4 and rank == 1: return 'known'
    if nc <= 1 and rank >= 3: return 'unknown'
    return 'excluded'


def load(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f: return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def score_model(R, key, reqs, model):
    R = R[R.finish != 'error'].drop_duplicates('uid', keep='last')
    lt = R[R.uid.str.startswith('probe|')].copy()
    lt['pred'] = lt.top.map(letter); lt['mass'] = lt.top.map(letter_mass)
    X = key.merge(lt[['uid', 'pred', 'mass']], on='uid', how='left'); X['correct'] = X.pred == X.answer
    F = X.groupby(['qid', 'person', 'fact']).agg(letter_nc=('correct', 'sum'), n_rot=('pred', 'size'),
                                                 n_parsed=('pred', lambda s: s.notna().sum()), mass=('mass', 'mean')).reset_index()
    rows = []
    for r in R[R.finish == 'cloze'].itertuples():
        q = reqs[r.uid]; sc = np.array([lp / max(len(o), 1) for lp, o in zip(r.lps, q['options'])])
        t = q['answer_idx']; rank = 1 + int((np.delete(sc, t) >= sc[t]).sum())
        _, qid, fact = r.uid.split('|')
        rows.append(dict(qid=qid, fact=fact, cloze_rank=rank, cloze_margin=float(sc[t] - np.delete(sc, t).max())))
    F = F.merge(pd.DataFrame(rows) if rows else pd.DataFrame(columns=['qid', 'fact', 'cloze_rank', 'cloze_margin']), on=['qid', 'fact'], how='left')
    F['label'] = [label(a, b) for a, b in zip(F.letter_nc, F.cloze_rank)]
    F.insert(0, 'model', model)
    return F


if __name__ == '__main__':
    keyp, qp, runs, out = sys.argv[1:5]
    models = sys.argv[sys.argv.index('--models') + 1].split(',') if '--models' in sys.argv else None
    key = pd.read_parquet(keyp); Q = pd.read_parquet(qp)
    reqd = {f"cloze|{q.qid}|{q.fact}": dict(options=json.loads(q.options), answer_idx=L.index(q.answer)) for q in Q.itertuples()}
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs', 'models.json')))
    Fs = []
    for m in models or [x['name'] for x in cfg['models']]:
        p = next((os.path.join(runs, f) for f in (f'probe_{m}_greedy.jsonl', f'probe_{m}_greedy.jsonl.gz') if os.path.exists(os.path.join(runs, f))), None)
        if p: Fs.append(score_model(load(p), key, reqd, m))
    pd.concat(Fs).drop_duplicates(['model', 'qid', 'fact']).to_csv(out, index=False)
    print(f'{out}: {len(Fs)} models')
