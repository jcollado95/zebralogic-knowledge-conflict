"""Person pool (Wikidata, QLever endpoint) -> data/people.csv and data/occupations.json.

The pool has 15,587 people in four batches (column `source` of people.csv):
  band_sample          4,445  sampled per number of Wikipedia sitelinks: the first n people in MD5(QID) order in each of
                              six bands (0-4: 600, 5-9: 600, 10-19: 800, 20-49: 1000, 50-99: 1000, >= 100: 1000; see
                              sample_band_batch), queried 2026-11-04, then filtered (one-word names, conflicting birth
                              years, several birthplaces, non-settlement birthplaces, duplicate names) and restricted to
                              people born in a present-day country. Those filters are not re-implemented here: the
                              members of this batch are the `band_sample` rows of an existing people.csv and only their
                              facts are re-fetched.
  recent_sample        7,841  people born >= 1900 with 3-25 sitelinks
  topup_high_sitelinks 1,475  people born >= 1900 with >= 70 sitelinks   } added in one top-up batch after the
  topup_low_sitelinks  1,826  people born >= 1900 with 3-10 sitelinks    } pre-set label-yield floor failed (check_pool.py)
Sitelink counts are used only to sample people; they are not an analysis variable.

Population of the three later batches: humans (P31 = Q5) with a date of birth (P569) from 1900 on, at least one occupation
(P106) and exactly one place of birth (P19) located in exactly one of the 147 present-day countries of
data/countries.json (P17). Within a batch people are taken in MD5(QID) order, at most 12% of a batch (25% for the
high-sitelink top-up) from one country. Per person: English label and description, all occupations (P106 labels), and the
*shown occupation*:
  1. an occupation whose label occurs as a whole word in the English description (the longest such label);
  2. else an occupation with an alias (> 3 characters) occurring in the description;
  3. else the person's occupation that is most frequent in the pool.
Excluded: labels containing digits, brackets, quotes, '/', ',', ';', ':', ' and ', ' is ', ending in '.', or longer than 40
characters (they break the clue grammar), unlabelled entities, and people sharing a name with another pool member.
Occupation vocabulary (data/occupations.json): label, English aliases and one-hop parents (P279) of every occupation used.

Note: Wikidata changes over time, so a rerun gives a different pool. The snapshot used in the study (first batch queried
2026-11-04, the other batches in late November 2026) is data/people.csv. This script was reconstructed from the code that
produced that snapshot and has not been re-run against the live endpoint since.
Usage: python src/build_pool.py data/countries.json data/people.csv OUT_DIR
"""
import os, re, sys, json, time
import pandas as pd, requests

UA = {'User-Agent': 'zebralogic-knowledge-study/0.1 (Wikidata research script)', 'Accept': 'application/sparql-results+json'}
URL = 'https://qlever.dev/api/wikidata'
PRE = ('PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> '
       'PREFIX wikibase: <http://wikiba.se/ontology#> PREFIX schema: <http://schema.org/> '
       'PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n')


def ql(q, timeout=900, tries=8):
    for i in range(tries):
        try: r = requests.post(URL, data={'query': q}, headers=UA, timeout=timeout)
        except requests.RequestException: time.sleep(10 * (i + 1)); continue
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(10 * (i + 1)); continue
        r.raise_for_status()
        return pd.DataFrame([{k: v['value'] for k, v in b.items()} for b in r.json()['results']['bindings']])
    raise RuntimeError(f'failed after {tries} tries')


qid_of = lambda s: s.rsplit('/', 1)[-1]
bad_lab = lambda s: (not isinstance(s, str)) or ' and ' in s or ' is ' in s or s.endswith('.') or bool(re.search(r'[\d()\[\]"/,;:]', s)) or len(s) > 40
wb = lambda t, s: re.search(r'(?<![\w])' + re.escape(t.lower()) + r'(?![\w])', s.lower()) is not None


BANDS = [('f_100+', 100, 100000, 1000), ('e_50-99', 50, 100, 1000), ('d_20-49', 20, 50, 1000),
         ('c_10-19', 10, 20, 800), ('b_5-9', 5, 10, 600), ('a_0-4', 0, 5, 600)]


def sample_band_batch():
    """Candidate people of the first batch (before the filters listed in the module docstring)."""
    out = []
    for name, lo, hi, n in BANDS:
        d = ql(PRE + 'SELECT DISTINCT ?p ?sl WHERE { ?p wdt:P31 wd:Q5 ; wdt:P19 ?b ; wdt:P106 ?o ; wdt:P569 ?d ; wikibase:sitelinks ?sl . '
               'FILTER(?sl >= %d && ?sl < %d) BIND(MD5(STR(?p)) AS ?h) } ORDER BY ?h LIMIT %d' % (lo, hi, n))
        d['qid'] = d.p.map(qid_of); d['band'] = name; out.append(d[['qid', 'sl', 'band']]); time.sleep(3)
    return pd.concat(out).drop_duplicates('qid')


def sample(country_qids, flt, limit):
    """people with one birthplace in one listed country; ordered by MD5(QID)"""
    vals = ' '.join('wd:' + q for q in country_qids)
    d = ql(PRE + """SELECT ?p (SAMPLE(?sl) AS ?s) (COUNT(DISTINCT ?c) AS ?nc) (SAMPLE(?c) AS ?cc) (COUNT(DISTINCT ?pl) AS ?npl) WHERE {
 VALUES ?c { %s }
 ?p wdt:P31 wd:Q5 ; wdt:P19 ?pl ; wdt:P569 ?dob ; wikibase:sitelinks ?sl . ?pl wdt:P17 ?c .
 FILTER EXISTS { ?p wdt:P106 ?o } FILTER(%s) FILTER(YEAR(?dob)>=1900) }
GROUP BY ?p ORDER BY MD5(STR(?p)) LIMIT %d""" % (vals, flt, limit))
    d['qid'] = d.p.map(qid_of); d['cc'] = d.cc.map(qid_of)
    for c in ('s', 'nc', 'npl'): d[c] = d[c].astype(int)
    return d[(d.nc == 1) & (d.npl == 1)]


def capped(d, n, cap_frac, country_of):
    cap, cnt, out = int(cap_frac * n), {}, []
    for r in d.itertuples():
        c = country_of[r.cc]
        if cnt.get(c, 0) >= cap: continue
        cnt[c] = cnt.get(c, 0) + 1; out.append(r.qid)
        if len(out) >= n: break
    return out


def fetch_facts(qids):
    """English labels/descriptions and occupations (P106, English labels) of people"""
    L, O = [], []
    for i in range(0, len(qids), 600):
        v = ' '.join('wd:' + x for x in qids[i:i + 600])
        L.append(ql(PRE + 'SELECT ?p ?lab ?desc WHERE { VALUES ?p { %s } ?p rdfs:label ?lab FILTER(LANG(?lab)="en") OPTIONAL { ?p schema:description ?desc FILTER(LANG(?desc)="en") } }' % v)); time.sleep(3)
        O.append(ql(PRE + 'SELECT ?p ?o ?olab WHERE { VALUES ?p { %s } ?p wdt:P106 ?o . ?o rdfs:label ?olab FILTER(LANG(?olab)="en") }' % v)); time.sleep(3)
    lab, occ = pd.concat(L), pd.concat(O)
    for d in (lab, occ): d['qid'] = d.p.map(qid_of)
    occ['oqid'] = occ.o.map(qid_of)
    return lab.drop_duplicates('qid').set_index('qid'), occ


def fetch_occupation_terms(oqids):
    A, Pa = [], []
    for i in range(0, len(oqids), 800):
        v = ' '.join('wd:' + x for x in oqids[i:i + 800])
        A.append(ql(PRE + 'SELECT ?o ?al WHERE { VALUES ?o { %s } ?o skos:altLabel ?al FILTER(LANG(?al)="en") }' % v)); time.sleep(3)
        Pa.append(ql(PRE + 'SELECT ?o ?par ?plab WHERE { VALUES ?o { %s } ?o wdt:P279 ?par . ?par rdfs:label ?plab FILTER(LANG(?plab)="en") }' % v)); time.sleep(3)
    al, pa = pd.concat(A), pd.concat(Pa)
    for d, cols in ((al, ['o']), (pa, ['o', 'par'])):
        for c in cols: d[c] = d[c].map(qid_of)
    alias = al.groupby('o').al.apply(lambda s: sorted(set(s))).to_dict()
    par = {o: list(zip(d.par, d.plab)) for o, d in pa.groupby('o')}
    return alias, par


def build_people(sel, meta, labd, occ, olab, alias, freq, source_of):
    po = occ.groupby('qid').oqid.apply(lambda s: sorted(set(s))).to_dict(); rows = []
    for q in sel:
        if q not in labd.index or q not in po: continue
        name = labd.at[q, 'lab']; desc = labd.at[q, 'desc'] if isinstance(labd.at[q, 'desc'], str) else ''
        if bad_lab(name) or re.fullmatch(r'Q\d+', name): continue
        ocs = [o for o in po[q] if olab.get(o) and not bad_lab(olab[o])]
        if not ocs: continue
        hit = [o for o in ocs if desc and wb(olab[o], desc)]; src = 'description'
        if not hit:
            hit = [o for o in ocs if desc and any(wb(a, desc) for a in alias.get(o, []) if len(a) > 3)]; src = 'description (synonym)'
        if hit: shown = max(hit, key=lambda o: len(olab[o]))
        else: shown = max(ocs, key=lambda o: freq.get(o, 0)); src = 'most frequent'
        rows.append(dict(qid=q, person=name, sitelinks=int(meta.at[q, 's']), birth_country=meta.at[q, 'cc'], occupation=olab[shown], occupation_qid=shown,
                         occupations_all=json.dumps(sorted(olab[o] for o in po[q] if olab.get(o))), occupation_qids_all=json.dumps(po[q]),
                         occupation_source=src, description=desc, source=source_of[q]))
    return pd.DataFrame(rows)


def main(countries_json, existing_people_csv, out):
    os.makedirs(out, exist_ok=True)
    CA = json.load(open(countries_json, encoding='utf-8')); cq = list(CA); country_of = {q: v['label'] for q, v in CA.items()}
    old = pd.read_csv(existing_people_csv); band = list(old[old.source == 'band_sample'].qid)
    S = sample(cq, '?sl>=3 && ?sl<=25', 40000)
    recent = capped(S[~S.qid.isin(band)], 8000, 0.12, country_of)
    meta_band = ql(PRE + 'SELECT ?p (SAMPLE(?sl) AS ?s) (SAMPLE(?c) AS ?cc) WHERE { VALUES ?p { %s } ?p wikibase:sitelinks ?sl ; wdt:P19 ?pl . ?pl wdt:P17 ?c } GROUP BY ?p' % ' '.join('wd:' + q for q in band))
    meta_band['qid'] = meta_band.p.map(qid_of); meta_band['cc'] = meta_band.cc.map(qid_of); meta_band['s'] = meta_band.s.astype(int)
    meta = pd.concat([S.set_index('qid')[['s', 'cc']], meta_band.set_index('qid')[['s', 'cc']]])
    meta = meta[~meta.index.duplicated()]
    labd, occ = fetch_facts(band + recent); alias, par = fetch_occupation_terms(sorted(set(occ.oqid)))
    olab = occ.drop_duplicates('oqid').set_index('oqid').olab.to_dict(); freq = occ[['qid', 'oqid']].drop_duplicates().oqid.value_counts()
    src = {q: 'band_sample' for q in band} | {q: 'recent_sample' for q in recent}
    pool = build_people(band + recent, meta, labd, occ, olab, alias, freq, src)
    pool = pool[~pool.person.duplicated(keep=False) & pool.birth_country.isin(cq)]
    # top-up batch (added after the label-yield floor check failed for some models)
    hi = sample(cq, '?sl>=70', 12000); hi = hi[~hi.qid.isin(set(pool.qid) | set(S.qid))]
    lo = sample(cq, '?sl>=3 && ?sl<=10', 40000); lo = lo[~lo.qid.isin(set(pool.qid) | set(S.qid))]
    sel_hi, sel_lo = capped(hi, len(hi), 0.25, country_of), capped(lo, 2000, 0.12, country_of)
    meta2 = pd.concat([hi, lo]).drop_duplicates('qid').set_index('qid')[['s', 'cc']]
    labT, occT = fetch_facts(sel_hi + sel_lo)
    newo = sorted(set(occT.oqid) - set(occ.oqid)); aliasT, parT = fetch_occupation_terms(newo)
    olab.update(occT.drop_duplicates('oqid').set_index('oqid').olab.to_dict()); alias.update(aliasT); par.update(parT)
    prev = pool.assign(oqid=pool.occupation_qids_all.map(json.loads)).explode('oqid')[['qid', 'oqid']]
    freq2 = pd.concat([prev, occT[['qid', 'oqid']]]).drop_duplicates().oqid.value_counts()
    srcT = {q: 'topup_high_sitelinks' for q in sel_hi} | {q: 'topup_low_sitelinks' for q in sel_lo}
    extra = build_people(sel_hi + sel_lo, meta2, labT, occT, olab, alias, freq2, srcT)
    extra = extra[~extra.person.isin(pool.person) & ~extra.person.duplicated(keep=False)]
    allp = pd.concat([pool, extra], ignore_index=True); assert allp.qid.is_unique and allp.person.is_unique
    allp['country'] = allp.birth_country.map(country_of); allp.to_csv(f'{out}/people.csv', index=False)
    used = {q for s in allp.occupation_qids_all for q in json.loads(s)} | set(allp.occupation_qid)
    oa = {o: dict(label=olab.get(o), aliases=alias.get(o, []), parents=[p for p, _ in par.get(o, [])], parent_labels=[l for _, l in par.get(o, [])]) for o in sorted(used)}
    json.dump(oa, open(f'{out}/occupations.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0); print(len(allp), 'people', len(oa), 'occupations')


if __name__ == '__main__':
    main(*sys.argv[1:4])
