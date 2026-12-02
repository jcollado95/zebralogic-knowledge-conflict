"""Integrity checks of the puzzle set and label coverage -> results/dataset_checks.json

  * every puzzle is valid (re-parsed from its text and solved uniquely by the CSP, equal to the gold solution)
  * aligned cells carry the person's own value; no shuffled cell equals the person's own value
  * distinct people, puzzles per person, stratum shares
  * per model x fact x twin: number of cells labelled sure-known / sure-unknown / excluded

Usage: python src/check_dataset.py data results/dataset_checks.json
"""
import sys, os, json
import numpy as np, pandas as pd


def main(data, out):
    V = pd.read_parquet(f'{data}/puzzles.parquet'); LB = pd.read_csv(f'{data}/probe_labels.csv.gz'); st = pd.read_csv(f'{data}/strata.csv')
    rows = []
    for r in V.itertuples():
        m = json.loads(r.meta); sol = json.loads(r.solution); h = sol['header']; q_of = dict(zip(m['people'], m['qids']))
        for row in sol['rows']:
            d = dict(zip(h, row))
            for k, f in (('BirthCountry', 'birth_country'), ('Occupation', 'occupation')):
                rows.append((r.id, r.pair_key, r.condition, q_of[d['Name']], f, d[k]))
    C = pd.DataFrame(rows, columns=['id', 'pair_key', 'condition', 'qid', 'fact', 'shown'])
    own = C[C.condition == 'aligned'].set_index(['pair_key', 'qid', 'fact']).shown
    con = C[C.condition == 'conflict']
    n_same = int(sum(own[(a, b, c)] == s for a, b, c, s in zip(con.pair_key, con.qid, con.fact, con.shown)))
    per_person = C[C.condition == 'aligned'].groupby('qid').pair_key.nunique()
    stm = st.set_index('qid').stratum
    slots = C[(C.condition == 'aligned') & (C.fact == 'birth_country')].qid.map(stm).value_counts(normalize=True)
    cov = C.merge(LB[['model', 'qid', 'fact', 'label']], on=['qid', 'fact']).groupby(['model', 'fact', 'condition']).label.value_counts().unstack().fillna(0).astype(int)
    chk = dict(n_puzzles=int(len(V)), n_pairs=int(V.pair_key.nunique()), templates=int(V.base_id.nunique()), draws=int(V.draw.nunique()),
               by_size=V.groupby('size').size().to_dict(), all_valid=bool(V.valid.all()), shuffled_cells=int(len(con)),
               shuffled_cells_equal_to_own_value=n_same, distinct_people=int(C.qid.nunique()),
               puzzles_per_person_median=float(per_person.median()), puzzles_per_person_max=int(per_person.max()),
               stratum_sizes=st.stratum.value_counts().to_dict(), slot_share={k: round(float(v), 3) for k, v in slots.items()},
               label_cells={f'{m}|{f}|{c}': {k: int(v) for k, v in row.items()} for (m, f, c), row in cov.iterrows()})
    tot = cov.groupby(level=['model', 'condition'])[['known', 'unknown']].sum()
    chk['label_cells_per_twin_range'] = dict(known=[int(tot.known.min()), int(tot.known.max())], unknown=[int(tot.unknown.min()), int(tot.unknown.max())])
    json.dump(chk, open(out, 'w'), indent=1); print({k: v for k, v in chk.items() if k != 'label_cells'})


if __name__ == '__main__':
    main(*sys.argv[1:3])
