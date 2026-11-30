"""Closed-book knowledge probes: which facts does each model know about each person?

Facts probed: birthplace, occupation (the two facts shown in the puzzles) and birth_country (used only for the
attribute-selection test, see location_decision.py).

Two probes per person x fact, both multiple choice with 4 options (1 true + 3 distractors that are never true of the
person; distractor rules in build_questions / build_country_questions):
  * letter probe: the question is shown with options A-D and the assistant turn is prefilled with "Answer:"; the
    prediction is the highest-ranked first-token candidate (top-20 log-probabilities) that is one of A-D. The options
    are shown in 4 cyclic rotations so that each option appears in each position once.
  * cloze probe: the question is shown without options; each option text is scored as the assistant's free-text
    answer (summed token log-probability divided by option length in characters).
Labels (probe_scoring.py): sure-known = letter probe right in 4/4 rotations AND true option ranked 1st by the cloze
probe; sure-unknown = letter probe right in at most 1/4 rotations AND true option ranked 3rd or 4th.

Usage:  python src/probe.py data/people.csv data/country_labels.csv OUT_DIR
writes  OUT_DIR/probe_questions.parquet, probe_key.parquet, requests_probe.jsonl
"""
import sys, os, json, re, random, hashlib, unicodedata, collections
import numpy as np
import pandas as pd

LETTERS = 'ABCD'
TOP, BOTTOM = 70, 25       # people probed: the two sitelink groups used for puzzle sampling
FACTS = {'birthplace': 'Where was {p} born?', 'occupation': 'What is the main occupation of {p}?',
         'birth_country': 'In which country was {p} born?'}
CLOZE = {'birthplace': 'Answer with the name of the place only.', 'occupation': 'Answer with the occupation only.',
         'birth_country': 'Answer with the name of the country only.'}
LETTER_INSTR = 'Answer with the letter of the correct option only.'


def _h(*parts): return int(hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()[:12], 16)
def norm(s): return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()).split())


def related(a, b):
    """equal, or one contains the other as a whole-word sequence"""
    a, b = norm(a), norm(b)
    if not a or not b: return a == b
    return a == b or re.search(rf'(^| ){re.escape(a)}( |$)', b) is not None or re.search(rf'(^| ){re.escape(b)}( |$)', a) is not None


def _pick(pool, k, truths, chosen=()):
    out = list(chosen); seen = set()
    for v in pool:
        if len(out) >= k: break
        if v in seen: continue
        seen.add(v)
        if any(related(v, t) for t in truths) or any(related(v, o) for o in out): continue
        out.append(v)
    return out


def build_questions(cand, seed=0):
    """birthplace and occupation questions, one per person.
    birthplace: distractors are other people's birthplaces from the same country (P17) when >= 3 are available, else
                from anywhere; never equal to or word-contained in any accepted name of the true birthplace.
    occupation: distractors are other people's displayed occupations sampled by frequency; never equal to or
                word-contained in any of the person's occupation labels or aliases.
    The correct option's position (A-D) is exactly balanced per fact (round-robin over a hash order)."""
    C = cand.reset_index(drop=True)
    bp_by_country = {c: g.birthplace.unique().tolist() for c, g in C.groupby('birth_country')}
    all_bp = C.birthplace.unique().tolist()
    occ_counts = collections.Counter(C.occupation); occ_vals, occ_w = list(occ_counts), [occ_counts[o] for o in occ_counts]
    Q = []
    for fact in ('birthplace', 'occupation'):
        order = sorted(C.qid, key=lambda q: _h(seed, fact, q)); pos = {q: i % 4 for i, q in enumerate(order)}
        for r in C.itertuples():
            rng = random.Random(_h(seed, fact, r.qid, 'opts'))
            if fact == 'birthplace':
                truths = json.loads(r.birthplace_accepted) + [r.birthplace]; true = r.birthplace
                same = [b for b in bp_by_country.get(r.birth_country, []) if b != true]; rng.shuffle(same)
                d = _pick(same, 3, truths)
                if len(d) < 3:
                    rest = list(all_bp); rng.shuffle(rest); d = _pick(rest, 3, truths, d)
                src = 'same country' if len(_pick(same, 3, truths)) >= 3 else 'mixed'
            else:
                truths = json.loads(r.occupations_all) + json.loads(r.occupation_aliases) + [r.occupation]; true = r.occupation
                d = _pick(rng.choices(occ_vals, weights=occ_w, k=400), 3, truths); src = 'frequency'
            if len(d) < 3: continue
            rng.shuffle(d); k = pos[r.qid]; opts = d[:k] + [true] + d[k:]
            Q.append(dict(qid=r.qid, person=r.person, fact=fact, options=opts, answer=LETTERS[k], distractor_source=src))
    return Q


def build_country_questions(pool, cand, CL, seed=0):
    """birth-country questions for the people of `pool` whose country is usable (see country_labels.py).
    Distractors: other present-day countries sampled by their frequency among the people of the population."""
    cmap = CL.set_index('country_qid'); usable = set(CL[CL.usable].country_qid)
    pc = pool[pool.birth_country.isin(usable)]
    cnt = collections.Counter(cand[cand.birth_country.isin(usable)].birth_country)
    cvals = [cmap.loc[q, 'country'] for q in cnt]; cw = [cnt[q] for q in cnt]
    order = sorted(pc.qid, key=lambda q: _h(seed, 'birth_country', q)); posd = {q: i % 4 for i, q in enumerate(order)}
    Q = []
    for r in pc.itertuples():
        rng = random.Random(_h(seed, 'birth_country', r.qid, 'opts'))
        true = cmap.loc[r.birth_country, 'country']
        truths = [true, cmap.loc[r.birth_country, 'wikidata_label']] + json.loads(cmap.loc[r.birth_country, 'aliases'])
        d = _pick(rng.choices(cvals, weights=cw, k=400), 3, truths); assert len(d) == 3
        rng.shuffle(d); k = posd[r.qid]; opts = d[:k] + [true] + d[k:]
        Q.append(dict(qid=r.qid, person=r.person, fact='birth_country', options=opts, answer=LETTERS[k], distractor_source='frequency'))
    return Q


def probe_pool(cand):
    return cand[(cand.sitelinks >= TOP) | (cand.sitelinks <= BOTTOM)].copy()


def letter_prompt(q):
    return FACTS[q['fact']].format(p=q['person']) + '\n' + '\n'.join(f'{L}. {o}' for L, o in zip(LETTERS, q['options'])) + '\n' + LETTER_INSTR


def build_all(cand, CL):
    pool = probe_pool(cand); pq = set(pool.qid)
    Q = [q for q in build_questions(cand) if q['qid'] in pq] + build_country_questions(pool, cand, CL)
    reqs, key = [], []
    for q in Q:
        k0 = LETTERS.index(q['answer'])
        for r in range(4):                                   # 4 cyclic rotations of the options
            opts = q['options'][r:] + q['options'][:r]; ans = LETTERS[(k0 - r) % 4]
            uid = f"probe|{q['qid']}|{q['fact']}|r{r}"
            reqs.append(dict(uid=uid, prompt=letter_prompt(dict(q, options=opts, answer=ans)), prefill='Answer:', max_tokens=1, top_logprobs=20))
            key.append(dict(uid=uid, qid=q['qid'], person=q['person'], fact=q['fact'], rot=r, answer=ans, options=opts))
        reqs.append(dict(uid=f"cloze|{q['qid']}|{q['fact']}", prompt=FACTS[q['fact']].format(p=q['person']) + ' ' + CLOZE[q['fact']],
                         options=list(q['options']), answer_idx=k0, cloze=True, max_tokens=1))
    return Q, key, reqs


if __name__ == '__main__':
    people, countries, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    cand = pd.read_csv(people, encoding='utf-8-sig'); CL = pd.read_csv(countries)
    Q, key, reqs = build_all(cand, CL)
    pd.DataFrame(Q).assign(options=lambda d: d.options.map(json.dumps)).to_parquet(f'{out}/probe_questions.parquet', index=False)
    pd.DataFrame(key).assign(options=lambda d: d.options.map(json.dumps)).to_parquet(f'{out}/probe_key.parquet', index=False)
    with open(f'{out}/requests_probe.jsonl', 'w', encoding='utf-8') as f:
        for r in reqs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(Q)} questions, {len(reqs)} requests')
