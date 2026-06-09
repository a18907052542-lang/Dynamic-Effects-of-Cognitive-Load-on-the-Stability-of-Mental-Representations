#!/usr/bin/env python3
"""
02_wpli_graph_analysis.py
==========================
EEG functional connectivity and graph-theoretic analyses for CR36 study.

Reproduces:
  - Table 3: Global mean wPLI in theta and alpha bands × three conditions
  - Table 4: Graph-theoretic metrics (C, L, Q, E_glob, σ) × three conditions
  - Table 5: Frontoparietal vs parietooccipital theta wPLI

Performs one-way repeated-measures ANOVA on each metric with Bonferroni-corrected
pairwise post-hoc tests.

Outputs:
  ../results/Table_03_wpli_anova.csv
  ../results/Table_04_graph_metrics_anova.csv
  ../results/Table_05_region_pair_anova.csv
  ../results/posthoc_wpli.csv
  ../results/posthoc_graph_metrics.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..', '..'))
EEG_DIR = os.path.join(PROJECT, 'data', 'eeg_derivatives')
RESULTS_DIR = os.path.join(PROJECT, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

CONDITIONS = ['1-back', '2-back', '3-back']
LOAD_LEVELS = ['Low', 'Medium', 'High']
ALPHA = 0.05

print("=" * 72)
print("CR36 — wPLI and Graph-Theoretic Analyses (Tables 3, 4, 5)")
print("=" * 72)

df = pd.read_csv(os.path.join(EEG_DIR, 'subject_metrics.csv'))
print(f"\nLoaded subject_metrics.csv: {df.shape[0]} rows")

# ---------------------------------------------------------------------------
# Repeated-measures ANOVA function
# ---------------------------------------------------------------------------
def rm_anova(df_long, dv):
    wide = df_long.pivot(index='Participant_ID', columns='Load_Level', values=dv)[LOAD_LEVELS]
    v = wide.values
    n, k = v.shape
    gm = v.mean()
    cm = v.mean(0)
    sm = v.mean(1)
    ss_c = n * ((cm - gm) ** 2).sum()
    ss_s = k * ((sm - gm) ** 2).sum()
    ss_t = ((v - gm) ** 2).sum()
    ss_r = ss_t - ss_c - ss_s
    df_c = k - 1
    df_r = (k - 1) * (n - 1)
    F = (ss_c / df_c) / (ss_r / df_r)
    p = 1 - stats.f.cdf(F, df_c, df_r)
    eta2 = ss_c / (ss_c + ss_r)
    # Greenhouse-Geisser epsilon
    diffs = np.column_stack([v[:, i] - v[:, j] for i, j in combinations(range(k), 2)])
    cov_diff = np.cov(diffs, rowvar=False)
    if cov_diff.ndim == 0:
        cov_diff = np.array([[float(cov_diff)]])
    eigvals = np.linalg.eigvalsh(cov_diff)
    eigvals = eigvals[eigvals > 1e-10]
    gg_eps = (eigvals.sum() ** 2) / (len(eigvals) * (eigvals ** 2).sum()) if len(eigvals) > 0 else 1.0
    gg_eps = max(min(gg_eps, 1.0), 1.0 / df_c)
    return {
        'F': F, 'p': p, 'df1': df_c, 'df2': df_r, 'eta2_p': eta2,
        'GG_eps': gg_eps,
        'means': cm.tolist(), 'sds': v.std(0, ddof=1).tolist()
    }

def posthoc(df_long, dv, label):
    wide = df_long.pivot(index='Participant_ID', columns='Load_Level', values=dv)[LOAD_LEVELS]
    rows = []
    for i, j in combinations(range(len(LOAD_LEVELS)), 2):
        c1, c2 = LOAD_LEVELS[i], LOAD_LEVELS[j]
        t, p = stats.ttest_rel(wide[c1], wide[c2])
        diff = wide[c1] - wide[c2]
        dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan
        p_bonf = min(p * 3, 1.0)
        sig = '***' if p_bonf < 0.001 else ('**' if p_bonf < 0.01 else ('*' if p_bonf < 0.05 else 'ns'))
        rows.append({
            'Metric': label,
            'Comparison': f'{c1} vs {c2}',
            't': float(t), 'df': len(wide) - 1,
            'p_uncorrected': float(p),
            'p_Bonferroni': float(p_bonf),
            'Cohens_dz': float(dz),
            'mean_diff': float(wide[c1].mean() - wide[c2].mean()),
            'significance': sig
        })
    return rows

# ---------------------------------------------------------------------------
# TABLE 3: wPLI theta and alpha global ANOVA
# ---------------------------------------------------------------------------
print("\n--- Table 3: Global mean wPLI ---")
table3_rows = []
posthoc_wpli = []
for metric, label in [('wPLI_theta_global', 'Theta (4-8 Hz)'),
                       ('wPLI_alpha_global', 'Alpha (8-13 Hz)')]:
    r = rm_anova(df, metric)
    print(f"  {label}: F({r['df1']},{r['df2']}) = {r['F']:.2f}, "
          f"p = {r['p']:.4f}, η²_p = {r['eta2_p']:.3f}")
    table3_rows.append({
        'Frequency_Band': label,
        'Low_Load': f"{r['means'][0]:.3f} ± {r['sds'][0]:.3f}",
        'Medium_Load': f"{r['means'][1]:.3f} ± {r['sds'][1]:.3f}",
        'High_Load': f"{r['means'][2]:.3f} ± {r['sds'][2]:.3f}",
        'F_value': f"{r['F']:.2f}",
        'df1': int(r['df1']),
        'df2': int(r['df2']),
        'p_value': '< .001' if r['p'] < 0.001 else f"{r['p']:.3f}",
        'eta2_partial': f"{r['eta2_p']:.3f}",
        'GG_epsilon': f"{r['GG_eps']:.3f}"
    })
    posthoc_wpli.extend(posthoc(df, metric, label))

pd.DataFrame(table3_rows).to_csv(os.path.join(RESULTS_DIR, 'Table_03_wpli_anova.csv'), index=False)
pd.DataFrame(posthoc_wpli).to_csv(os.path.join(RESULTS_DIR, 'posthoc_wpli.csv'), index=False)
print("Saved: Table_03_wpli_anova.csv, posthoc_wpli.csv")

# ---------------------------------------------------------------------------
# TABLE 4: Graph-theoretic metrics ANOVA
# ---------------------------------------------------------------------------
print("\n--- Table 4: Graph-theoretic metrics ---")
table4_rows = []
posthoc_graph = []
for metric, label in [
    ('C_clustering', 'Clustering Coefficient C'),
    ('L_pathlength', 'Characteristic Path Length L'),
    ('Q_modularity', 'Modularity Q'),
    ('Eglob_efficiency', 'Global Efficiency E_glob'),
    ('sigma_smallworld', 'Small-World Index σ')
]:
    r = rm_anova(df, metric)
    print(f"  {label}: F({r['df1']},{r['df2']}) = {r['F']:.2f}, "
          f"p = {r['p']:.4f}, η²_p = {r['eta2_p']:.3f}")
    table4_rows.append({
        'Topology_Metric': label,
        'Low_Load': f"{r['means'][0]:.3f} ± {r['sds'][0]:.3f}",
        'Medium_Load': f"{r['means'][1]:.3f} ± {r['sds'][1]:.3f}",
        'High_Load': f"{r['means'][2]:.3f} ± {r['sds'][2]:.3f}",
        'F_value': f"{r['F']:.2f}",
        'df1': int(r['df1']),
        'df2': int(r['df2']),
        'p_value': '< .001' if r['p'] < 0.001 else f"{r['p']:.3f}",
        'eta2_partial': f"{r['eta2_p']:.3f}",
        'GG_epsilon': f"{r['GG_eps']:.3f}"
    })
    posthoc_graph.extend(posthoc(df, metric, label))

pd.DataFrame(table4_rows).to_csv(os.path.join(RESULTS_DIR, 'Table_04_graph_metrics_anova.csv'), index=False)
pd.DataFrame(posthoc_graph).to_csv(os.path.join(RESULTS_DIR, 'posthoc_graph_metrics.csv'), index=False)
print("Saved: Table_04_graph_metrics_anova.csv, posthoc_graph_metrics.csv")

# ---------------------------------------------------------------------------
# TABLE 5: Region-pair theta wPLI
# ---------------------------------------------------------------------------
print("\n--- Table 5: Region-pair theta wPLI ---")
table5_rows = []
for metric, label in [('wPLI_theta_FP', 'Frontoparietal'),
                       ('wPLI_theta_PO', 'Parietooccipital')]:
    r = rm_anova(df, metric)
    print(f"  {label}: F({r['df1']},{r['df2']}) = {r['F']:.2f}, "
          f"p = {r['p']:.4f}, η²_p = {r['eta2_p']:.3f}")
    table5_rows.append({
        'Region_Pair': label,
        'Low_Load': f"{r['means'][0]:.3f} ± {r['sds'][0]:.3f}",
        'Medium_Load': f"{r['means'][1]:.3f} ± {r['sds'][1]:.3f}",
        'High_Load': f"{r['means'][2]:.3f} ± {r['sds'][2]:.3f}",
        'F_value': f"{r['F']:.2f}",
        'df1': int(r['df1']),
        'df2': int(r['df2']),
        'p_value': '< .001' if r['p'] < 0.001 else f"{r['p']:.3f}",
        'eta2_partial': f"{r['eta2_p']:.3f}",
    })

pd.DataFrame(table5_rows).to_csv(os.path.join(RESULTS_DIR, 'Table_05_region_pair_anova.csv'), index=False)
print("Saved: Table_05_region_pair_anova.csv")

print("\n" + "=" * 72)
print("wPLI and graph analyses complete.")
print("=" * 72)
