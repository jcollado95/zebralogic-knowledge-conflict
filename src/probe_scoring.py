"""Turn raw probe outputs into per-model knowledge labels.

For every model x person x fact:
  letter probe (multiple choice, 4 cyclic rotations, `Answer:` prefill, first-token top-20 log-probabilities):
      predicted letter = highest-ranked candidate that, stripped of spaces/'*'/'('/')'/'.'/':', is one of A-D; none
      in the top 20 -> unparsed (counts as wrong). letter_nc = number of correct rotations out of 4.
  open cloze (free answer, `Answer:` prefill, greedy, 16 tokens): the first line is normalised and matched against
      Wikidata terms, longest match wins:
      birth_country: label, aliases and demonyms of each of the 147 present-day countries (+ England/Scotland/Wales/
                     Northern Ireland -> United Kingdom, West/East Germany -> Germany). Dissolved states -> 'historical'.
      occupation   : label + aliases (aliases shorter than 4 characters or generic words dropped) of every occupation
                     in the vocabulary; a term shared by several occupations counts for all of them.
      classes      : correct   = matches the true value (occupation: the shown occupation or a one-hop subclass of it)
                     related   = occupation only: a one-hop parent of the shown occupation, or another of the person's
                                 own occupations (or a one-hop relative of one) -> excluded
                     wrong     = matches a different value
                     refusal   = 'unknown', 'I don't know', ... (counts as not knowing)
                     historical / unmatched -> excluded
  label : known   = letter_nc == 4 AND open == correct
          unknown = letter_nc <= 1 AND open in {wrong, refusal}
          excluded otherwise

Usage: python src/probe_scoring.py data/probe_key.parquet data/probe_questions.parquet data/people.csv \
           data/countries.json data/occupations.json RUNS_DIR OUT.csv.gz [--models a,b]
  RUNS_DIR holds probe_<model>_greedy.jsonl[.gz] written by run_models.py --probe
"""
import os, sys, json, gzip, math, re, unicodedata
import pandas as pd

L = 'ABCD'
GENERIC = {'player', 'professional', 'person', 'worker', 'artist', 'member', 'pol', 'polit.', 'staff', 'employee',
           'leader', 'official', 'expert', 'specialist', 'creator', 'maker', 'agent'}
HISTORICAL = ['soviet union', 'ussr', 'yugoslavia', 'czechoslovakia', 'austria-hungary', 'austro-hungarian empire',
              'prussia', 'ottoman empire', 'russian empire', 'british india', 'kingdom of', 'empire of', 'british raj',
              'german empire', 'weimar republic', 'third reich', 'nazi germany', 'rhodesia', 'zaire', 'persia', 'burma',
              'ceylon', 'siam']
UK_PARTS = ['england', 'scotland', 'wales', 'northern ireland', 'great britain', 'britain']
REFUSAL = re.compile(r"\b(unknown|not known|don't know|do not know|not sure|unsure|cannot|can't|no information|"
                     r"not available|n/?a|none|unclear|i'm sorry|not enough information|insufficient)\b")


def norm(s):
    s = unicodedata.normalize('NFKC', s or '').strip()
    s = s.split('\n')[0].strip().strip('*').strip()
    s = re.sub(r'^(answer\s*:)\s*', '', s, flags=re.I)
    s = s.lower().replace('’', "'")
    s = re.sub(r'[\"“”*_`]', '', s).strip().rstrip('.').strip()
    s = re.sub(r'^(the|a|an)\s+', '', s)
    return s


def contains(text, term):
    return re.search(r'(?<![\w])' + re.escape(term) + r'(?![\w])', text) is not None


def letter(top):
    for tok, lp in top or []:
        t = tok.strip().strip('*().:').upper()
        if t in L and len(t) == 1: return t
    return None


class Matcher:
    def __init__(self, country_aliases, occupation_aliases):
        self.cterms = []   # (term, country_qid)
        for q, v in country_aliases.items():
            for t in [v['label'], v.get('wikidata_label')] + v['aliases'] + v['demonyms']:
                if t and len(t) >= 2: self.cterms.append((t.lower(), q))
        uk = [q for q, v in country_aliases.items() if v['label'] == 'United Kingdom'][0]
        de = [q for q, v in country_aliases.items() if v['label'] == 'Germany'][0]
        self.cterms += [(t, uk) for t in UK_PARTS] + [('west germany', de), ('east germany', de)]
        self.cterms += [(t, 'HIST') for t in HISTORICAL]
        us = [q for q, v in country_aliases.items() if v['label'] == 'United States'][0]
        self.cterms += [(t, us) for t in ['us', 'u.s', 'u.s.', 'usa', 'u.s.a', 'u.s.a.', 'america']] + [(t, uk) for t in ['uk', 'u.k', 'u.k.']]
        self.cterms = self._group(self.cterms)
        self.oa = occupation_aliases
        self.oterms = []
        for q, v in occupation_aliases.items():
            terms = [v['label']] + [a for a in v['aliases'] if len(a) >= 4 and a.lower() not in GENERIC]
            for t in terms:
                if t and t.lower() not in GENERIC: self.oterms.append((t.lower(), q))
        self.oterms = self._group(self.oterms)
        self.par = {q: set(v['parents']) for q, v in occupation_aliases.items()}
        self.chi = {}
        for q, ps in self.par.items():
            for p in ps: self.chi.setdefault(p, set()).add(q)

    @staticmethod
    def _group(pairs):
        """(term, qid) pairs -> [(term, {qids})] sorted longest first; leading articles stripped from terms."""
        g = {}
        for t, q in pairs:
            t = re.sub(r'^(the|a|an)\s+', '', t.lower().strip()).rstrip('.') if not re.fullmatch(r'u\.[sk]\.?(a\.?)?', t) else t
            if t: g.setdefault(t, set()).add(q)
        return sorted(g.items(), key=lambda x: -len(x[0]))

    def _longest(self, text, terms):
        for t, qs in terms:                # terms are sorted longest first
            if t in text and contains(text, t): return (t, qs)
        return None

    def country(self, raw, true_qid):
        a = norm(raw)
        if not a: return 'unmatched', None
        m = self._longest(a, self.cterms)
        if m is None: return ('refusal' if REFUSAL.search(a) else 'unmatched'), None
        if 'HIST' in m[1]: return 'historical', m[0]
        return ('correct' if true_qid in m[1] else 'wrong'), '/'.join(sorted(m[1]))

    def occupation(self, raw, shown_qid, person_qids):
        a = norm(raw)
        if not a: return 'unmatched', None
        m = self._longest(a, self.oterms)
        if m is None: return ('refusal' if REFUSAL.search(a) else 'unmatched'), None
        qs = m[1]; tag = '/'.join(sorted(qs))
        if qs & ({shown_qid} | self.chi.get(shown_qid, set())): return 'correct', tag
        own = set(person_qids) | {shown_qid}
        rel = set().union(*[{o} | self.par.get(o, set()) | self.chi.get(o, set()) for o in own])
        if qs & rel: return 'related', tag
        return 'wrong', tag


def label(nc, open_cls):
    if pd.isna(nc) or open_cls is None: return 'excluded'
    if nc == 4 and open_cls == 'correct': return 'known'
    if nc <= 1 and open_cls in ('wrong', 'refusal'): return 'unknown'
    return 'excluded'


def score_model(R, key, questions, persons, matcher, model):
    """R: runner output DataFrame for one model; key: uid -> answer; questions: probe_questions; persons: people table."""
    R = R[R.finish != 'error'].drop_duplicates('uid', keep='last')
    lt = R[R.uid.str.startswith('probe|')].copy()
    lt['pred'] = lt.top.map(letter)
    X = key.merge(lt[['uid', 'pred']], on='uid', how='left')
    X['correct'] = X.pred == X.answer
    p = X.uid.str.split('|', expand=True); X['qid'], X['fact'] = p[1], p[2]
    F = X.groupby(['qid', 'fact']).agg(letter_nc=('correct', 'sum'), n_parsed=('pred', lambda s: s.notna().sum())).reset_index()
    op = R[R.uid.str.startswith('open|')].copy()
    p = op.uid.str.split('|', expand=True); op['qid'], op['fact'] = p[1], p[2]
    qi = questions.set_index(['qid', 'fact']).true_qid.to_dict()
    pq = persons.set_index('qid').occupation_qids_all.map(json.loads).to_dict()
    cls, match = [], []
    for r in op.itertuples():
        if r.fact == 'birth_country': c, m = matcher.country(r.content, qi[(r.qid, r.fact)])
        else: c, m = matcher.occupation(r.content, qi[(r.qid, r.fact)], pq.get(r.qid, []))
        cls.append(c); match.append(m)
    op['open_cls'], op['open_match'] = cls, match
    op['open_text'] = op.content.map(lambda s: (s or '').strip()[:80])
    F = F.merge(op[['qid', 'fact', 'open_cls', 'open_match', 'open_text']], on=['qid', 'fact'], how='left')
    F['label'] = [label(a, b if isinstance(b, str) else None) for a, b in zip(F.letter_nc, F.open_cls)]
    F.insert(0, 'model', model)
    return F


def load(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f: return pd.DataFrame([json.loads(l) for l in f if l.strip()])


if __name__ == '__main__':
    keyp, qp, people, cj, oj, runs, out = sys.argv[1:8]
    models = sys.argv[sys.argv.index('--models') + 1].split(',') if '--models' in sys.argv else None
    key = pd.read_parquet(keyp); Q = pd.read_parquet(qp); pool = pd.read_csv(people)
    M = Matcher(json.load(open(cj, encoding='utf-8')), json.load(open(oj, encoding='utf-8')))
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs', 'models.json')))
    Fs = []
    for m in models or [x['name'] for x in cfg['models']]:
        p = next((os.path.join(runs, f) for f in (f'probe_{m}_greedy.jsonl', f'probe_{m}_greedy.jsonl.gz') if os.path.exists(os.path.join(runs, f))), None)
        if p:
            R = load(p); Fs.append(score_model(R, key[key.uid.isin(R.uid)], Q, pool, M, m))
    pd.concat(Fs).drop_duplicates(['model', 'qid', 'fact']).to_csv(out, index=False); print(f'{out}: {len(Fs)} models')
