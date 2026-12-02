"""Figures of the report. Reads the tables written by analyze.py.

Usage: python src/make_figures.py RESULTS_DIR FIG_DIR
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.linewidth': 0.6, 'xtick.direction': 'out', 'ytick.direction': 'out',
                     'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 200,
                     'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'lines.linewidth': 1.2, 'patch.linewidth': 0.6})
ORDER = ['Llama-3.2-1B-Instruct', 'Llama-3.2-3B-Instruct', 'Llama-3.1-8B-Instruct', 'gemma-3-1b-it', 'gemma-3-4b-it', 'gemma-3-12b-it',
         'Qwen3.5-0.8B', 'Qwen3.5-2B', 'Qwen3.5-4B', 'Qwen3.5-9B', 'gemma-4-E2B-it', 'gemma-4-12B-it',
         'Ministral-3-3B-Reasoning-2512', 'Ministral-3-8B-Reasoning-2512']
SHORT = {'Llama-3.2-1B-Instruct': 'Llama-3.2-1B', 'Llama-3.2-3B-Instruct': 'Llama-3.2-3B', 'Llama-3.1-8B-Instruct': 'Llama-3.1-8B',
         'gemma-3-1b-it': 'Gemma-3-1B', 'gemma-3-4b-it': 'Gemma-3-4B', 'gemma-3-12b-it': 'Gemma-3-12B', 'Qwen3.5-0.8B': 'Qwen3.5-0.8B',
         'Qwen3.5-2B': 'Qwen3.5-2B', 'Qwen3.5-4B': 'Qwen3.5-4B', 'Qwen3.5-9B': 'Qwen3.5-9B', 'gemma-4-E2B-it': 'Gemma-4-E2B',
         'gemma-4-12B-it': 'Gemma-4-12B', 'Ministral-3-3B-Reasoning-2512': 'Ministral-3-3B-R', 'Ministral-3-8B-Reasoning-2512': 'Ministral-3-8B-R'}
FAM = {'Llama-3': ('llama-3', False, '#7f7f7f'), 'Gemma-3': ('gemma-3', False, '#b5651d'), 'Qwen3.5': ('qwen3.5', True, '#1f5fa8'),
       'Gemma-4': ('gemma-4', True, '#2a9d8f'), 'Ministral-3-R': ('ministral-3-r', True, '#7b4fa0')}
FAMILY_OF = {m: f for f, ms in {'llama-3': ORDER[0:3], 'gemma-3': ORDER[3:6], 'qwen3.5': ORDER[6:10], 'gemma-4': ORDER[10:12], 'ministral-3-r': ORDER[12:14]}.items() for m in ms}
REASONING = set(ORDER[6:])
FCOL = {v[0]: v[2] for v in FAM.values()}


def main(res, figs):
    os.makedirs(figs, exist_ok=True)
    E = pd.read_csv(f'{res}/estimates.csv'); PF = pd.read_csv(f'{res}/estimates_by_fact.csv'); L7 = pd.read_csv(f'{res}/size_ladder.csv')
    CR = pd.read_csv(f'{res}/cell_rates.csv'); Y = pd.read_csv(f'{res}/label_yield.csv')

    # Figure 1: knowledge labels per fact
    order, ypos, y0, sep = [], [], 0, []
    for ms in (ORDER[0:3], ORDER[3:6], ORDER[6:10], ORDER[10:12], ORDER[12:14]):
        for m in ms: order.append(m); ypos.append(y0); y0 += 1
        sep.append(y0 - 0.5); y0 += 0.6
    ypos = np.array(ypos); CK, CU = '#1f5fa8', '#d9822b'
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (fact, title) in zip(axes, [('birth_country', 'Birth country'), ('occupation', 'Occupation')]):
        s = Y[Y.fact == fact].set_index('model').loc[order]; k = s.share_known.values * 100; u = s.share_unknown.values * 100
        for yy, a_, b_ in zip(ypos, k, u): ax.plot([min(a_, b_), max(a_, b_)], [yy, yy], color='#c8c8c8', lw=1, zorder=1)
        ax.scatter(k, ypos, s=28, color=CK, zorder=3, label='sure-known'); ax.scatter(u, ypos, s=28, color=CU, zorder=3, label='sure-unknown')
        for vals, c in ((k, CK), (u, CU)):
            for yy, v in zip(ypos, vals):
                if v < 10: ax.scatter([v], [yy], s=75, facecolors='none', edgecolors=c, lw=1, zorder=4)
        ax.axvline(10, color='#666666', ls=':', lw=1, zorder=0); ax.set_xlim(0, 80); ax.set_title(title)
        ax.set_xlabel(f'% of {int(s.n_people.iloc[0]):,} people')
        for s_ in sep[:-1]: ax.axhline(s_ + 0.3, color='#eeeeee', lw=0.8, zorder=0)
    axes[0].set_yticks(ypos); axes[0].set_yticklabels([SHORT[m] for m in order])
    for t, m in zip(axes[0].get_yticklabels(), order): t.set_color(CK if m in REASONING else '#333333')
    axes[0].invert_yaxis()
    h, l = axes[1].get_legend_handles_labels()
    h.append(Line2D([0], [0], color='#666666', ls=':', lw=1)); l.append('10% floor')
    h.append(Line2D([0], [0], marker='o', ls='', markerfacecolor='none', markeredgecolor='#666666', markersize=7)); l.append('below floor')
    axes[1].legend(h, l, loc='lower right')
    fig.savefig(f'{figs}/fig1_knowledge_labels.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 2: size ladder
    panels = [('valid_grid', 'Valid grid (%)', 'Valid grids appear\nbetween 1B and 4B'), ('loop_stop', 'Loop stop (%)', 'Loops persist in Llama\nand Qwen3.5-0.8B'),
              ('solved', 'Solved (%)', 'Thinking families solve\nmost puzzles')]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.32))
    for ax, (oc, lab, tt) in zip(axes, panels):
        for fn, (fk, reas, col) in FAM.items():
            g = L7[(L7.family == fk) & (L7.outcome == oc)].sort_values('params_b')
            ax.errorbar(g.params_b, g.est, yerr=[g.est - g.lo, g.hi - g.est], color=col, ls='-' if reas else '--', marker='o' if reas else 's',
                        ms=4, lw=1.2, capsize=0, elinewidth=0.8)
        ax.set_xscale('log'); ax.set_xticks([1, 2, 4, 8, 12]); ax.set_xticklabels(['1', '2', '4', '8', '12']); ax.minorticks_off()
        ax.set_xlim(0.65, 16); ax.set_ylim(-4, 104); ax.set_xlabel('Parameters (B)'); ax.set_ylabel(lab); ax.set_title(tt)
    axes[0].axhline(50, color='#999999', ls=':', lw=0.8); axes[1].axhline(10, color='#999999', ls=':', lw=0.8)
    fig.subplots_adjust(bottom=0.27)
    fig.legend([Line2D([0], [0], color=c, ls='-' if r else '--', marker='o' if r else 's', ms=4, lw=1.2) for _, r, c in FAM.values()],
               [f'{n}{" (thinking)" if r else ""}' for n, (_, r, _) in FAM.items()], frameon=False, loc='lower center', ncol=5, fontsize=6, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(f'{figs}/fig2_size_ladder.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 3: effects
    ypos, y0, prev, seps = [], 0, None, []
    for m in ORDER:
        if prev and FAMILY_OF[m] != prev: y0 += 0.6; seps.append(y0 - 0.8)
        ypos.append(y0); y0 += 1; prev = FAMILY_OF[m]
    Eall = E[(E['size'] == 'all') & E.model.isin(ORDER)].set_index(['model', 'estimand']); PFi = PF.set_index(['model', 'fact', 'estimand'])
    cols = [('E1 facilitation\n(true facts, known − unknown)', lambda m: Eall.loc[(m, 'E1_facilitation')]),
            ('E2 shuffle cost\n(difference-in-differences)', lambda m: Eall.loc[(m, 'E2_cell_DiD')]),
            ('E2, occupation only\n(no name cue)', lambda m: PFi.loc[(m, 'occupation', 'E2')].rename({'enough': 'enough_cells'}))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (title, get) in zip(axes, cols):
        ax.axvspan(-5, 5, color='#eeeeee', zorder=0); ax.axvline(0, color='#999999', lw=0.8, zorder=1)
        for yy, m in zip(ypos, ORDER):
            s = get(m); c = FCOL[FAMILY_OF[m]]; enough = bool(s['enough_cells'])
            if not np.isfinite(s['est']): continue
            ax.plot([s['lo'], s['hi']], [yy, yy], color=c, lw=1.2, alpha=1 if enough else 0.45, zorder=2)
            ax.scatter([s['est']], [yy], s=22, zorder=3, facecolors=c if enough else 'white', edgecolors=c, lw=1)
        ax.set_title(title); ax.set_xlim(-12, 66); ax.set_xlabel('pp')
        for s_ in seps: ax.axhline(s_, color='#e6e6e6', lw=0.6, zorder=0)
    axes[0].set_yticks(ypos); axes[0].set_yticklabels([SHORT[m] for m in ORDER]); axes[0].invert_yaxis()
    for t, m in zip(axes[0].get_yticklabels(), ORDER): t.set_color('#1f5fa8' if m in REASONING else '#333333')
    hs = [Line2D([0], [0], marker='o', ls='-', color='#555555', markerfacecolor='#555555', ms=4),
          Line2D([0], [0], marker='o', ls='-', color='#555555', markerfacecolor='white', alpha=0.6, ms=4), mpl.patches.Patch(color='#eeeeee')]
    fig.legend(hs, ['estimate, 95% CI', 'fewer than 200 answered cells', '±5 pp equivalence region'], frameon=False, loc='lower center', ncol=3,
               bbox_to_anchor=(0.55, -0.04), fontsize=6)
    fig.savefig(f'{figs}/fig3_effects.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # Figure 4: cell accuracy by label and twin (models with >= 200 answered cells in every group)
    ok_models = [m for m in ORDER if bool(Eall.loc[(m, 'E2_cell_DiD')]['enough_cells'])]
    acc = CR.set_index(['model', 'condition', 'label']).accuracy_pct
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); x = np.arange(len(ok_models)); w = 0.18
    spec = [('aligned', 'known', 'true facts, known', 'o', True), ('aligned', 'unknown', 'true facts, unknown', 'o', False),
            ('conflict', 'known', 'shuffled facts, known', 's', True), ('conflict', 'unknown', 'shuffled facts, unknown', 's', False)]
    CT, CS = '#1f5fa8', '#d9822b'
    for k, (cond, lab, name, mk, filled) in enumerate(spec):
        col = CT if cond == 'aligned' else CS
        ax.scatter(x + (k - 1.5) * w, [acc[(m, cond, lab)] for m in ok_models], marker=mk, s=26, facecolors=col if filled else 'white',
                   edgecolors=col, lw=1.1, label=name, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in ok_models], rotation=35, ha='right')
    for t, m in zip(ax.get_xticklabels(), ok_models): t.set_color('#1f5fa8' if m in REASONING else '#333333')
    ax.set_ylabel('Cell accuracy, answered cells (%)'); ax.set_ylim(0, 104)
    ax.set_title('Non-reasoning models place known facts better when true, worse when shuffled')
    ax.legend(frameon=False, loc='lower right', fontsize=6, ncol=2)
    fig.savefig(f'{figs}/fig4_mechanism.png', dpi=300, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:3])
