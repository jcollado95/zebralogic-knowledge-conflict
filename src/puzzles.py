"""Puzzle generator: ZebraLogic templates filled with real people and two of their real facts.

Each ZebraLogic template (3 attributes: Name, BirthPlace, Occupation; 3, 4 or 5 houses) is instantiated D times
("draws") with different people. Every draw yields a twin pair:

  aligned  : every shown fact is true of the person it is attached to (the gold solution is the real world).
  conflict : same people, same value sets, same header value order, but every fact is deranged to another person of
             the puzzle, so no shown fact is true of its person. Clues and solution structure are unchanged.

Sampling of people (per puzzle with n people): floor(n/2) or ceil(n/2) (seeded coin flip) are drawn from the
"high-sitelink" group (>= TOP sitelinks), the rest from the "low-sitelink" group (<= BOTTOM sitelinks). The groups
are only a sampling device that yields both familiar and unfamiliar people; they are not analysed.

Constraints on every draw: shown labels are distinct and none is a substring of another; no ' and ' / ' is ' /
trailing '.' in a label (these break the clue grammar); no shown value is true of another person of the same puzzle
(birthplaces via accepted names including administrative parents; occupations not substring-related).

Every rendered puzzle is re-parsed from its text and solved with the CSP in zebra_core, which must find exactly one
solution equal to the gold one (column `valid`).

All random choices are seeded by (template id, SEED_NAMESPACE, draw), so the set is reproducible.

Usage: python src/puzzles.py data/zebra_grid.parquet data/people.csv data/puzzles.parquet [DRAWS=16]
"""
import os, sys, json, copy, itertools, re, hashlib, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import zebra_core as zp
import zeroeval

SIZES = ['3*3', '4*3', '5*3']                    # houses*attributes; 40 templates each
RELS = ['place of birth', 'occupation']          # relations attached to the two non-Name attributes
REL = {'place of birth': ('BirthPlace', 'Each person was born in a different place', 'the person who was born in {v}'),
       'occupation': ('Occupation', 'Each person has a different occupation', 'the person who works as a {v}')}
REL2FACT = {'place of birth': 'birthplace', 'occupation': 'occupation'}
TOP, BOTTOM = 70, 25                             # sitelink thresholds of the two sampling groups
# The namespace is hashed into every random seed and is part of each puzzle id. It is an arbitrary label; changing it
# changes the puzzle set.
SEED_NAMESPACE = 'v8main'
BAD = re.compile(r" and | is |\.$")


def rng_for(*parts):
    return random.Random(int(hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()[:12], 16))


def load_people(people_csv):
    """Two groups of people: {'top': [...], 'bottom': [...]} (people between the thresholds are not used)."""
    C = pd.read_csv(people_csv, encoding='utf-8-sig'); out = {'top': [], 'bottom': []}
    for c in C.itertuples():
        sl = int(c.sitelinks)
        if TOP > sl > BOTTOM: continue
        d = dict(qid=c.qid, person=c.person, sitelinks=sl, shown={}, true={})
        d['shown']['place of birth'] = c.birthplace
        d['true']['place of birth'] = set(json.loads(c.birthplace_accepted)) | {c.birthplace}
        d['shown']['occupation'] = c.occupation
        d['true']['occupation'] = set(json.loads(c.occupations_all)) | set(json.loads(c.occupation_aliases)) | {c.occupation}
        out['top' if sl >= TOP else 'bottom'].append(d)
    return out


def _sub(a, b):
    a, b = a.lower(), b.lower(); return a in b or b in a


def compatible(group, rels):
    labels = [p['person'] for p in group] + [p['shown'][c] for p in group for c in rels]
    if any(BAD.search(x) for x in labels): return False
    low = [x.lower() for x in labels]
    if len(set(low)) < len(low) or any(i != j and low[i] in low[j] for i in range(len(low)) for j in range(len(low))): return False
    for p, q in itertools.permutations(group, 2):
        for c in rels:
            v = p['shown'][c]
            if c == 'occupation':
                if any(_sub(v, t) for t in q['true'][c]): return False
            elif v.lower() in {t.lower() for t in q['true'][c]}: return False
    return True


def conflict_perms(key, n, k):
    """k derangements of range(n) (one per non-Name attribute) with as few shared moves as possible."""
    rng = rng_for(key, 'conflict'); der = [p for p in itertools.permutations(range(n)) if all(p[i] != i for i in range(n))]
    best = None
    for _ in range(3000):
        S = [rng.choice(der) for _ in range(k)]
        cost = sum(a[i] == b[i] for a, b in itertools.combinations(S, 2) for i in range(n))
        if best is None or cost < best[0]: best = (cost, S)
        if cost == 0: break
    return best


def draw_people(tid, ns, d, people, n, rels, tries=50000):
    rng = rng_for(tid, ns, 'shared', 'people', d)
    k_top = n // 2 + (n % 2) * rng.randint(0, 1)
    pools = {g: [p for p in people[g] if all(c in p['shown'] for c in rels)] for g in people}
    for _ in range(tries):
        G = rng.sample(pools['top'], k_top) + rng.sample(pools['bottom'], n - k_top)
        rng.shuffle(G)
        if compatible(G, rels): return G
    raise ValueError(f'no compatible draw for {tid} d{d}')


def build(t, people, ns, d):
    """Twin variants (aligned, conflict) of template t for draw d."""
    nonname = [a['key'] for a in t.attrs if a['key'] != 'Name']; n = t.n
    rels = list(RELS); rng_for(t.id, ns, 'relorder', d).shuffle(rels); assert len(rels) == len(nonname), (t.id, nonname)
    cost, S = conflict_perms(f'{t.id}|{ns}|d{d}', n, len(rels))
    G = draw_people(t.id, ns, d, people, n, rels); g = t.gold_pos()
    house_of = {k: {x: g[(k, x)] for x in t.attrs[t.keys.index(k)]['values']} for k in t.keys}
    base = zp.Variant(t)
    for k, c in zip(nonname, rels):
        key, line, phrase = REL[c]; base.retype[k] = dict(key=key, line=line, phrase=phrase)
    names = {x: G[h - 1]['person'] for x, h in house_of['Name'].items()}
    al = base.fork('pool_aligned'); al.relabel['Name'] = dict(names)
    for k, c in zip(nonname, rels): al.relabel[k] = {x: G[h - 1]['shown'][c] for x, h in house_of[k].items()}
    cf = base.fork('pool_conflict'); cf.relabel['Name'] = dict(names)
    for (k, c), perm in zip(zip(nonname, rels), S):
        cf.relabel[k] = {x: G[perm[h - 1]]['shown'][c] for x, h in house_of[k].items()}
    t2 = copy.deepcopy(t)                       # identical header value order in both conditions
    for a, a2 in zip(t.attrs, t2.attrs):
        if a['key'] == 'Name': continue
        shown = [al.val(a['key'], x) for x in a['values']]; inv = {v: o for o, v in cf.relabel[a['key']].items()}
        a2['values'] = [inv[s] for s in shown]
    cf.tpl = t2
    cells = [dict(person=p['person'], qid=p['qid'], relation=REL[c][0], fact=REL2FACT[c]) for p in G for c in rels]
    meta = dict(design='shared', ns=ns, draw=d, relations=[REL[c][0] for c in rels], people=[p['person'] for p in G],
                qids=[p['qid'] for p in G], sitelinks=[int(p['sitelinks']) for p in G], cells=cells,
                derangement=[list(p) for p in S], cross_attr_coincidences=cost)
    al.meta.update(meta); cf.meta.update(meta)
    return {'aligned': al, 'conflict': cf}


def build_rows(grid, people_csv, D, ns=SEED_NAMESPACE):
    g = pd.read_parquet(grid); g = g[g['size'].isin(SIZES)]
    recs = [(r.id, r.puzzle, dict(header=list(r.solution['header']), rows=[list(map(str, x)) for x in r.solution['rows']])) for r in g.itertuples()]
    tpls = zp.build_corpus(recs); people = load_people(people_csv); rows = []
    for tpl, (pid, _, _) in zip(tpls, recs):
        size = '*'.join(pid.split('-')[2].split('x'))
        for d in range(D):
            for cond, v in build(tpl, people, ns, d).items():
                text, sol = v.render()
                try: ok = zp.validate_text(text, sol['header'][1:], sol['rows'])
                except (ValueError, AssertionError): ok = False
                rows.append(dict(id=f'{pid}|{ns}|d{d:02d}|{cond}', pair_key=f'{pid}|{ns}|d{d:02d}', base_id=pid, size=size,
                                 n_houses=len(sol['rows']), ns=ns, draw=d, condition=cond, location='place of birth', puzzle=text,
                                 prompt=zeroeval.build_prompt(text, sol), solution=json.dumps(sol, ensure_ascii=False),
                                 valid=bool(ok), meta=json.dumps(v.meta, ensure_ascii=False)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    grid, people, out = sys.argv[1:4]; D = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    df = build_rows(grid, people, D)
    df.to_parquet(out, index=False); print(f'{out}: {len(df)} rows, valid {int(df.valid.sum())}', flush=True)
