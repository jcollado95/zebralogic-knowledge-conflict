"""Present-day country labels for the birth-country probe (Wikidata API) -> data/country_labels.csv.

For every country QID in people.csv (`birth_country`): English label and aliases, and whether the entity is a usable
present-day country. A country is NOT usable if it has a dissolution date (P576; e.g. USSR, Yugoslavia), has no English
label, or is one of two non-country entities that appear as P17 values ('Roman Asia Minor', 'Ohio'). The label
"People's Republic of China" is shortened to "China" for display. 57 people born in non-usable entities are left out
of the country probe only.

Usage: python src/country_labels.py data/people.csv data/country_labels.csv
"""
import sys, json, time
import pandas as pd, requests

H = {'User-Agent': 'zebralogic-knowledge-study/0.1 (research)'}
W = 'https://www.wikidata.org/w/api.php'


def getc(q, p):
    for k in range(8):
        rr = requests.get(W, params={'action': 'wbgetclaims', 'entity': q, 'property': p, 'format': 'json'}, headers=H, timeout=60)
        if rr.ok and rr.text.startswith('{'): return rr.json()
        time.sleep(int(rr.headers.get('Retry-After', 10)) + 5 * k)
    raise RuntimeError((q, p, rr.status_code))


def main(people, out):
    cand = pd.read_csv(people, encoding='utf-8-sig')
    qids = sorted(set(cand.birth_country.dropna().astype(str).str.split('|').explode())); lab = {}
    for i in range(0, len(qids), 50):
        r = requests.get(W, params={'action': 'wbgetentities', 'ids': '|'.join(qids[i:i + 50]), 'props': 'labels|aliases', 'languages': 'en', 'format': 'json'}, headers=H, timeout=60).json()
        for q, e in r['entities'].items():
            lab[q] = {'label': e.get('labels', {}).get('en', {}).get('value'), 'aliases': [a['value'] for a in e.get('aliases', {}).get('en', [])]}
    for q in qids:
        b = getc(q, 'P576'); time.sleep(0.2)
        lab[q]['dissolved'] = [c['mainsnak']['datavalue']['value']['time'] for c in b.get('claims', {}).get('P576', []) if 'datavalue' in c['mainsnak']]
    vc = cand.birth_country.value_counts(); rows = []
    for q in qids:
        v = lab[q]; bad = bool(v['dissolved']) or v['label'] is None or v['label'] in ('Roman Asia Minor', 'Ohio')
        lbl = {"People's Republic of China": 'China'}.get(v['label'], v['label'])
        rows.append(dict(country_qid=q, wikidata_label=v['label'], country=lbl, aliases=json.dumps(v['aliases'], ensure_ascii=False),
                         dissolved=';'.join(v['dissolved']), usable=not bad, n_people=int(vc.get(q, 0))))
    pd.DataFrame(rows).sort_values('n_people', ascending=False).to_csv(out, index=False)


if __name__ == '__main__':
    main(*sys.argv[1:3])
