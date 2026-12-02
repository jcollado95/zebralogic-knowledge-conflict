"""Present-day countries -> data/countries.json (Wikidata API).

The 147 countries are the distinct `birth_country` QIDs of data/people.csv: present-day countries (no dissolution date
P576, an English label) that occur as the country (P17) of a birthplace. For every country: English label (the label
"People's Republic of China" is shortened to "China"), the Wikidata label, English aliases, and English demonyms
(P1549). Aliases and demonyms are used to match free answers of the open-cloze probe and to decide which shown values
are true of a person.

Usage: python src/build_countries.py data/people.csv data/countries.json
"""
import sys, json, time
import pandas as pd, requests

H = {'User-Agent': 'zebralogic-knowledge-study/0.1 (research)'}
W = 'https://www.wikidata.org/w/api.php'


def main(people, out):
    qids = sorted(pd.read_csv(people).birth_country.dropna().unique()); res = {}
    for i in range(0, len(qids), 50):
        r = requests.get(W, params={'action': 'wbgetentities', 'ids': '|'.join(qids[i:i + 50]), 'props': 'labels|aliases|claims', 'languages': 'en', 'format': 'json'}, headers=H, timeout=60).json()
        for q, e in r['entities'].items():
            lab = e.get('labels', {}).get('en', {}).get('value')
            dem = [c['mainsnak']['datavalue']['value']['text'] for c in e.get('claims', {}).get('P1549', [])
                   if 'datavalue' in c['mainsnak'] and c['mainsnak']['datavalue']['value'].get('language') == 'en']
            res[q] = dict(label={"People's Republic of China": 'China'}.get(lab, lab), wikidata_label=lab,
                          aliases=[a['value'] for a in e.get('aliases', {}).get('en', [])], demonyms=sorted(set(dem)))
        time.sleep(0.5)
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=0); print(len(res), 'countries')


if __name__ == '__main__':
    main(*sys.argv[1:3])
