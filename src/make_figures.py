"""Figures of the report. Reads the tables written by analyze.py.

Usage: python src/make_figures.py RESULTS_DIR FIG_DIR
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

mpl.rcParams.update({'figure.dpi': 150, 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7, 'lines.linewidth': 1.0, 'axes.spines.top': False,
                     'axes.spines.right': False})
ORDER = ['Llama-3.2-1B-Instruct', 'Llama-3.1-8B-Instruct', 'gemma-3-1b-it', 'gemma-3-12b-it', 'Qwen3.5-0.8B', 'Qwen3.5-2B',
         'Qwen3.5-9B', 'gemma-4-E2B-it', 'gemma-4-12B-it', 'Ministral-3-3B-Reasoning-2512', 'Ministral-3-8B-Reasoning-2512']
SHORT = {'Llama-3.2-1B-Instruct': 'Llama-3.2-1B', 'Llama-3.1-8B-Instruct': 'Llama-3.1-8B', 'gemma-3-1b-it': 'Gemma-3-1B',
         'gemma-3-12b-it': 'Gemma-3-12B', 'Qwen3.5-0.8B': 'Qwen3.5-0.8B', 'Qwen3.5-2B': 'Qwen3.5-2B', 'Qwen3.5-9B': 'Qwen3.5-9B',
         'gemma-4-E2B-it': 'Gemma-4-E2B', 'gemma-4-12B-it': 'Gemma-4-12B', 'Ministral-3-3B-Reasoning-2512': 'Ministral-3-3B-R',
         'Ministral-3-8B-Reasoning-2512': 'Ministral-3-8B-R'}
REASON = {m for m in ORDER if m not in ('Llama-3.2-1B-Instruct', 'Llama-3.1-8B-Instruct', 'gemma-3-1b-it', 'gemma-3-12b-it')}
CN, CR = '#4a5568', '#2b6cb0'
col = lambda m: CR if m in REASON else CN
y = np.arange(len(ORDER))[::-1]


def ylabels(ax):
    ax.set_yticks(y); ax.set_yticklabels([SHORT[m] for m in ORDER])
    for t, m in zip(ax.get_yticklabels(), ORDER): t.set_color(col(m))


def letters(axes, dx=-0.02):
    for ax, l in zip(axes, 'abcdef'): ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def main(res, figs):
    os.makedirs(figs, exist_ok=True)
    E = pd.read_csv(f'{res}/estimates.csv'); D = pd.read_csv(f'{res}/descriptives.csv')
    C = pd.read_parquet(f'{res}/cells_scored.parquet', columns=['model', 'condition', 'label', 'answered', 'correct'])
    Y = pd.read_csv(f'{res}/label_yield.csv')

    # Figure 1: outcomes
    d = D[D['size'] == 'all']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (c, t) in zip(axes, [('puzzle_acc', 'Puzzles solved'), ('valid', 'Valid answer grid'), ('loop', 'Stopped for looping')]):
        for k, (cond, mk) in enumerate([('aligned', 'o'), ('conflict', 's')]):
            v = d[d.condition == cond].set_index('model').loc[ORDER, c] * 100; cs = [col(m) for m in ORDER]
            ax.scatter(v, y + (0.17 if k == 0 else -0.17), marker=mk, s=15, c=cs if k == 0 else 'white', edgecolors=cs, linewidths=0.9,
                       label='true facts' if k == 0 else 'shuffled facts', zorder=3)
        ax.set_xlim(-4, 104); ax.set_title(t, loc='left'); ax.grid(axis='x', color='0.92', lw=0.5)
    ylabels(axes[0]); axes[1].set_xlabel('% of puzzles')
    axes[0].legend(frameon=False, loc='center', bbox_to_anchor=(0.55, 0.66), handletextpad=0.2); letters(axes)
    fig.savefig(f'{figs}/fig2_outcomes.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 2: E1-E3 per model
    e = E[E['size'] == 'all']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (nm, t) in zip(axes, [('E1_facilitation', 'E1 facilitation'), ('E2_cell_DiD', 'E2 shuffle cost'), ('E3_intrusion_excess', 'E3 real-value intrusion')]):
        s = e[e.estimand == nm].set_index('model').reindex(ORDER)
        for yi, m in zip(y, ORDER):
            r = s.loc[m]
            if not bool(r.enough_cells) or not np.isfinite(r.est):
                ax.text(7, yi, 'insufficient data', fontsize=6, color='0.55', ha='center', va='center'); continue
            ax.plot([r.lo, r.hi], [yi, yi], color=col(m), lw=1.2); ax.scatter([r.est], [yi], color=col(m), s=15, zorder=3)
        ax.axvline(0, color='0.3', lw=0.6); ax.axvspan(-5, 5, color='0.93', zorder=0); ax.set_title(t, loc='left'); ax.set_xlim(-18, 36)
    ylabels(axes[0]); axes[1].set_xlabel('known − unknown facts, percentage points (95% CI)'); letters(axes, -0.04)
    fig.savefig(f'{figs}/fig3_effects.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 3: cell accuracy by label and twin
    S = C[C.answered & C.label.isin(['known', 'unknown'])]; acc = S.groupby(['model', 'condition', 'label']).correct.mean().mul(100)
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); xs = np.arange(len(ORDER)); CT, CS = '#1a202c', '#dd6b20'
    off = {('aligned', 'known'): -0.27, ('aligned', 'unknown'): -0.09, ('conflict', 'known'): 0.09, ('conflict', 'unknown'): 0.27}
    for k, o in off.items():
        v = [acc.get((m,) + k, np.nan) for m in ORDER]; cc = CT if k[0] == 'aligned' else CS
        ax.scatter(xs + o, v, marker='o' if k[0] == 'aligned' else 's', s=18, facecolors=cc if k[1] == 'known' else 'white', edgecolors=cc,
                   linewidths=0.9, label=f"{'true' if k[0] == 'aligned' else 'shuffled'} facts, {k[1]} to model", zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[m] for m in ORDER], rotation=35, ha='right')
    for t, m in zip(ax.get_xticklabels(), ORDER): t.set_color(col(m))
    ax.set_ylabel('cell accuracy in valid answers (%)'); ax.set_ylim(25, 104); ax.grid(axis='y', color='0.92', lw=0.5)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.2)
    fig.savefig(f'{figs}/fig4_mechanism.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 4: E2 by puzzle size
    SZ = ['3*3', '4*3', '5*3']
    fig, ax = plt.subplots(figsize=(3.8, 2.8)); lab_done = False
    for i, m in enumerate(ORDER):
        s = E[(E.model == m) & (E.estimand == 'E2_cell_DiD') & E['size'].isin(SZ)].set_index('size').reindex(SZ)
        if not s.enough_cells.fillna(False).astype(bool).all() or s.est.isna().any(): continue
        xh = np.array([3, 4, 5]) + (0.032 * i - 0.16)
        ax.errorbar(xh, s.est, yerr=[s.est - s.lo, s.hi - s.est], color=col(m), marker='o', ms=3, lw=1 if m not in REASON else 0.8, capsize=0,
                    alpha=1 if m not in REASON else 0.75)
        if m not in REASON: ax.text(5.25, s.est.iloc[-1], SHORT[m], fontsize=6, color=col(m), va='center')
        elif not lab_done:
            ax.text(5.25, -2.4, 'thinking models\n(Qwen3.5-2B/9B, Gemma-4-E2B/12B,\nMinistral-3-3B/8B-R)', fontsize=6, color=CR, va='top'); lab_done = True
    ax.axhline(0, color='0.3', lw=0.6); ax.set_xticks([3, 4, 5]); ax.set_xlim(2.7, 7.0)
    ax.set_xlabel('houses per puzzle'); ax.set_ylabel('E2 shuffle cost (pp, 95% CI)')
    fig.savefig(f'{figs}/fig5_size.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 5: knowledge labels per fact
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (f, t) in zip(axes, [('birthplace', 'Birthplace'), ('birth_country', 'Birth country'), ('occupation', 'Occupation')]):
        s = Y[Y.fact == f].set_index('model').reindex(ORDER)
        ax.scatter(s.share_known * 100, y, s=16, color='#2b6cb0', label='sure-known', zorder=3)
        ax.scatter(s.share_unknown * 100, y, s=16, color='#dd6b20', marker='s', label='sure-unknown', zorder=3)
        ax.axvline(10, color='0.5', lw=0.7, ls=':'); ax.set_xlim(-3, 100); ax.set_title(t, loc='left'); ax.grid(axis='x', color='0.92', lw=0.5)
    ylabels(axes[0]); axes[1].set_xlabel('% of probed people'); axes[0].legend(frameon=False, loc='upper right', handletextpad=0.2); letters(axes)
    fig.savefig(f'{figs}/fig1_knowledge_labels.png', dpi=300, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:3])
