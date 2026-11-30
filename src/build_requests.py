"""Build the request file for the puzzle run: one request per puzzle (3,840), 30,000-token budget, loop stop.

The loop stop aborts a generation once the output (reasoning + answer) has >= 24,000 characters and the zlib
compression ratio of its last 4,000 characters, checked every 6,000 characters, is below 0.12 (degenerate repetition).

Usage: python src/build_requests.py data/puzzles.parquet requests_puzzles.jsonl
"""
import sys, json
import pandas as pd

LOOP_STOP = dict(start=24000, win=4000, step=6000, thr=0.12)

if __name__ == '__main__':
    D = pd.read_parquet(sys.argv[1])
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        for r in D.itertuples():
            f.write(json.dumps(dict(uid=r.id, prompt=r.prompt, max_tokens=30000, loop_stop=LOOP_STOP), ensure_ascii=False) + '\n')
    print(f'{sys.argv[2]}: {len(D)} requests')
