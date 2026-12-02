"""Pool checks: composition of the person pool and the pre-set floor on label yield -> results/pool_check.json,
results/pool_summary.csv

Floor rule (fixed before the puzzles were generated): every model should have >= 10% sure-known and >= 10% sure-unknown
people per fact over the pool; if not, one top-up batch of extra people is added and probed. The check reports the yield
of the first two batches ("before top-up"), of the full pool, the models that still miss the floor, and how strongly
sure-unknown birth-country labels cluster on the same people across models (observed vs expected if models failed
independently).

Usage: python src/check_pool.py data results/pool_check.json results/pool_summary.csv
"""
import sys, json
import numpy as np, pandas as pd


def yield_table(LB):
    return LB.groupby(['model', 'fact']).label.value_counts(normalize=True).unstack().fillna(0).mul(100)


def main(data, out_json, out_csv):
    pool = pd.read_csv(f'{data}/people.csv'); LB = pd.read_csv(f'{data}/probe_labels.csv.gz')
    first = set(pool[~pool.source.str.contains('topup')].qid)
    y_all = yield_table(LB).round(1); y_first = yield_table(LB[LB.qid.isin(first)]).round(1)
    fl = y_all.reset_index(); fl['known_ok'] = fl.known >= 10; fl['unknown_ok'] = fl.unknown >= 10
    fl1 = y_first.reset_index(); fl1['ok'] = (fl1.known >= 10) & (fl1.unknown >= 10)
    bc = LB[LB.fact == 'birth_country']; p = bc.groupby('model').label.apply(lambda s: (s == 'unknown').mean())
    Uc = bc[bc.label == 'unknown'].groupby('qid').model.nunique(); n = bc.qid.nunique(); nm = LB.model.nunique()
    dist = np.array([1.0])
    for q in p.values: dist = np.convolve(dist, [1 - q, q])
    obs = Uc.value_counts().reindex(range(1, nm + 1), fill_value=0)
    dec = dict(pool_size=int(len(pool)), batches=pool.source.value_counts().to_dict(),
               floor_rule='>=10% sure-known and >=10% sure-unknown per fact per model over the pool; one top-up batch allowed',
               floor_failures_before_topup=fl1[~fl1.ok][['model', 'fact', 'known', 'unknown']].to_dict('records'),
               floor_failures_after_topup=fl[~(fl.known_ok & fl.unknown_ok)][['model', 'fact', 'known', 'unknown']].to_dict('records'),
               change_vs_before_topup_pp=(y_all - y_first)[['known', 'unknown']].round(1).reset_index().to_dict('records'),
               country_unknown_clustering=dict(observed_by_n_models={int(k): int(v) for k, v in obs.items()},
                                               expected_independent={int(k): round(float(dist[k] * n), 1) for k in range(1, nm + 1)}))
    json.dump(dec, open(out_json, 'w'), indent=1, default=str)
    bands = pd.cut(pool.sitelinks, [2, 10, 25, 69, 10 ** 7], labels=['3-10', '11-25', '26-69', '70+'])
    rows = [('batch', k, int(v)) for k, v in pool.source.value_counts().items()]
    rows += [('sitelinks band (sampling only)', str(k), int(v)) for k, v in bands.value_counts().sort_index().items()]
    country = json.load(open(f'{data}/countries.json', encoding='utf-8'))
    rows += [('top countries', country[k]['label'], int(v)) for k, v in pool.birth_country.value_counts().head(15).items()]
    rows += [('top occupations', k, int(v)) for k, v in pool.occupation.value_counts().head(15).items()]
    rows += [('occupation source', k, int(v)) for k, v in pool.occupation_source.value_counts().items()]
    pd.DataFrame(rows, columns=['table', 'value', 'n']).to_csv(out_csv, index=False); print(len(pool), 'people;', len(dec['floor_failures_after_topup']), 'floor failures after top-up')


if __name__ == '__main__':
    main(*sys.argv[1:4])
