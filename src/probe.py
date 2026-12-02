"""Closed-book knowledge probes: which facts does each model know about each person of the pool?

Facts probed: birth_country (present-day country of the birthplace) and occupation (the occupation shown in puzzles).
Per person x fact, two probes (both with an `Answer:` assistant prefill, thinking off where a switch exists):

  * multiple choice (letter probe): "In which country was X born?" / "What is the main occupation of X?" with 4
    options (1 true + 3 distractors) and the instruction "Answer with the letter of the correct option only.".
    The 4 cyclic rotations of the options are asked, so each option appears in each position once. The prediction is
    the highest-ranked first-token candidate (top-20 log-probabilities) that is one of A-D.
  * open cloze: the same question without options plus "Answer with the name of the country only." / "Answer with
    the occupation only."; up to 16 greedy tokens, matched against Wikidata terms (probe_scoring.py).

Distractors are never true of the person:
  country   : other present-day countries, sampled by their frequency among the people of the first two batches of the
              pool (the top-up batch, if any, does not change the frequencies);
  occupation: other occupations sampled by frequency, excluding every occupation of the person and all their
              one-hop relatives in the Wikidata subclass-of (P279) hierarchy.
The position of the true option is a hash of (person, fact) mod 4; all draws are seeded by hashes of (person, fact).

Usage:  python src/probe.py data/people.csv data/countries.json data/occupations.json OUT_DIR
writes  OUT_DIR/probe_questions.parquet, probe_key.parquet, requests_probe.jsonl (5 requests per person x fact: 4 letter rotations + 1 open cloze)
"""
import sys, os, json, hashlib
import numpy as np
import pandas as pd

QTXT = {'birth_country': 'In which country was {p} born?', 'occupation': 'What is the main occupation of {p}?'}
OPEN = {'birth_country': 'Answer with the name of the country only.', 'occupation': 'Answer with the occupation only.'}
LETTER_INSTR = 'Answer with the letter of the correct option only.'
FACTS = ['birth_country', 'occupation']


def _h(s): return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


def _distract(seed, freq, excl, n=3):
    rng = np.random.default_rng(seed)
    c = freq[~freq.index.isin(excl)]
    return list(rng.choice(c.index, size=n, replace=False, p=(c / c.sum()).values))


def build_all(pool, CA, OA):
    """pool: people table; CA: countries.json; OA: occupations.json. Returns (questions, key, requests)."""
    first = pool[~pool.source.str.contains('topup')]                       # frequencies come from the first two batches
    cfreq = first.birth_country.value_counts(); ofreq = first.occupation_qid.value_counts()
    vocab_first = set(first.occupation_qid) | {q for s in first.occupation_qids_all for q in json.loads(s)}

    def relatives(vocab):
        par = {o: set(OA[o]['parents']) for o in vocab}; chi = {}
        for o, ps in par.items():
            for p in ps: chi.setdefault(p, set()).add(o)
        return lambda o: {o} | par.get(o, set()) | chi.get(o, set())
    rel_first, rel_all = relatives(vocab_first), relatives(set(OA))
    qrows, req, key = [], [], []
    for r in pool.itertuples():
        rel = rel_all if 'topup' in r.source else rel_first
        own = set(json.loads(r.occupation_qids_all)) | {r.occupation_qid}
        excl_o = set().union(*[rel(o) for o in own])
        for fact in FACTS:
            if fact == 'birth_country':
                true = r.birth_country; ds = _distract(_h(r.qid + fact), cfreq, {true}); lab = lambda x: CA[x]['label']
            else:
                true = r.occupation_qid; ds = _distract(_h(r.qid + fact), ofreq, excl_o); lab = lambda x: OA[x]['label']
            pos = _h(r.qid + fact + 'pos') % 4
            base = ds[:pos] + [true] + ds[pos:]; texts = [lab(x) for x in base]
            qrows.append(dict(qid=r.qid, person=r.person, fact=fact, true_qid=true, true_label=lab(true), option_qids=json.dumps(base),
                              options=json.dumps(texts), answer_idx0=pos))
            qt = QTXT[fact].format(p=r.person)
            for k in range(4):                                             # 4 cyclic rotations of the options
                o = texts[k:] + texts[:k]; ai = (pos - k) % 4; uid = f'probe|{r.qid}|{fact}|r{k}'
                req.append(dict(uid=uid, prompt=qt + '\n' + '\n'.join(f'{"ABCD"[i]}. {t}' for i, t in enumerate(o)) + '\n' + LETTER_INSTR,
                                prefill='Answer:', max_tokens=1, top_logprobs=20))
                key.append(dict(uid=uid, answer='ABCD'[ai]))
            req.append(dict(uid=f'open|{r.qid}|{fact}', prompt=qt + ' ' + OPEN[fact], prefill='Answer:', max_tokens=16))
    return pd.DataFrame(qrows), pd.DataFrame(key), req


if __name__ == '__main__':
    people, countries, occupations, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
    pool = pd.read_csv(people); CA = json.load(open(countries, encoding='utf-8')); OA = json.load(open(occupations, encoding='utf-8'))
    Q, K, reqs = build_all(pool, CA, OA)
    Q.to_parquet(f'{out}/probe_questions.parquet', index=False); K.to_parquet(f'{out}/probe_key.parquet', index=False)
    with open(f'{out}/requests_probe.jsonl', 'w', encoding='utf-8') as f:
        for r in reqs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(Q)} questions, {len(reqs)} requests')
