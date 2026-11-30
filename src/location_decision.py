"""Attribute decision: birthplace or birth country as the location attribute? (rule fixed before puzzle generation)

Rule: use birth country instead of birthplace iff, averaged over the five small models, the sure-known share for
country exceeds that for birthplace by >= 10 pp AND the sure-unknown share for country is >= 10%.
Small models: Llama-3.2-1B, Gemma-3-1B, Qwen3.5-0.8B, Gemma-4-E2B, Ministral-3-3B-Reasoning.

Usage: python src/location_decision.py data/probe_labels.csv.gz results/location_decision.json
"""
import sys, json
import pandas as pd

SMALL = ['Llama-3.2-1B-Instruct', 'gemma-3-1b-it', 'Qwen3.5-0.8B', 'gemma-4-E2B-it', 'Ministral-3-3B-Reasoning-2512']


def main(labels, out):
    F = pd.read_csv(labels)
    Y = F.groupby(['model', 'fact']).label.value_counts(normalize=True).unstack().mul(100)
    avg = Y.loc[SMALL].groupby(level='fact').mean().round(1)
    dk = avg.loc['birth_country', 'known'] - avg.loc['birthplace', 'known']; uc = avg.loc['birth_country', 'unknown']
    dec = dict(rule='Use birth country instead of birthplace iff, averaged over the five small models, sure-known(country) - sure-known(birthplace) >= 10 pp AND sure-unknown(country) >= 10%',
               small_models=SMALL, known_country=float(avg.loc['birth_country', 'known']), known_birthplace=float(avg.loc['birthplace', 'known']),
               unknown_country=float(uc), unknown_birthplace=float(avg.loc['birthplace', 'unknown']), known_diff_pp=round(float(dk), 1),
               decision='switch to birth country' if (dk >= 10 and uc >= 10) else 'keep birthplace (country sure-unknown share below the 10% floor)')
    json.dump(dec, open(out, 'w'), indent=1); print(dec)


if __name__ == '__main__':
    main(*sys.argv[1:3])
