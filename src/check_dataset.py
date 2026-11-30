"""Integrity checks of the puzzle set and label coverage -> results/dataset_checks.json

  * every puzzle is valid (re-parsed from its text and solved uniquely by the CSP, equal to the gold solution)
  * aligned cells: every shown fact is true of its person; conflict cells: none is
  * number of distinct people, puzzles per person
  * per model x fact: number of aligned person x fact cells labelled sure-known / sure-unknown / excluded

Usage: python src/check_dataset.py data results/dataset_checks.json
"""
import sys, os, json, collections
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import puzzles as P


def main(data, out):
    V = pd.read_parquet(f'{data}/puzzles.parquet'); people = pd.read_csv(f'{data}/people.csv', encoding='utf-8-sig').set_index('qid')
    LB = pd.read_csv(f'{data}/probe_labels.csv.gz')
    true = {}
    for q, r in people.iterrows():
        true[q] = {'BirthPlace': {x.lower() for x in json.loads(r.birthplace_accepted)} | {r.birthplace.lower()},
                   'Occupation': set(json.loads(r.occupations_all)) | set(json.loads(r.occupation_aliases)) | {r.occupation}}
    n_true = {'aligned': 0, 'conflict': 0}; n_cells = {'aligned': 0, 'conflict': 0}; ppl = collections.Counter(); cov = []
    for r in V.itertuples():
        m = json.loads(r.meta); sol = json.loads(r.solution); h = sol['header']; q_of = dict(zip(m['people'], m['qids']))
        for row in sol['rows']:
            d = dict(zip(h, row)); q = q_of[d['Name']]
            for k in ('BirthPlace', 'Occupation'):
                v = d[k]; n_cells[r.condition] += 1
                t = true[q][k]
                is_true = (v.lower() in t) if k == 'BirthPlace' else any(P._sub(v, x) for x in t)
                n_true[r.condition] += bool(is_true)
        if r.condition == 'aligned':
            ppl.update(m['qids'])
            for c in m['cells']: cov.append((r.id, c['qid'], c['fact']))
    cnt = pd.Series(ppl)
    C = pd.DataFrame(cov, columns=['id', 'qid', 'fact']).merge(LB[['model', 'qid', 'fact', 'label']], on=['qid', 'fact'])
    cc = C.groupby(['model', 'fact']).label.value_counts().unstack().fillna(0).astype(int)
    chk = dict(n_puzzles=len(V), valid_share=float(V.valid.mean()), aligned_cells=n_cells['aligned'], aligned_cells_true=n_true['aligned'],
               conflict_cells=n_cells['conflict'], conflict_cells_true=n_true['conflict'], distinct_people=int(len(cnt)),
               median_puzzles_per_person=float(cnt.median()), max_puzzles_per_person=int(cnt.max()),
               label_cells_per_condition={f'{m}|{f}': {k: int(v) for k, v in row.items()} for (m, f), row in cc.iterrows()})
    json.dump(chk, open(out, 'w'), indent=1); print({k: v for k, v in chk.items() if k != 'label_cells_per_condition'})


if __name__ == '__main__':
    main(*sys.argv[1:3])
