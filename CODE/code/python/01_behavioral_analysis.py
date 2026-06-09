#!/usr/bin/env python3
"""
01_behavioral_analysis.py
=========================
Behavioral data analysis for the CR36 cognitive load study.
Reproduces Table 2: ACC, RT, NASA-TLX × three cognitive load conditions.

Performs:
  - One-way repeated-measures ANOVA on accuracy, reaction time, NASA-TLX
  - Greenhouse-Geisser sphericity correction (Mauchly's test)
  - Bonferroni-corrected pairwise post-hoc comparisons
  - Block-wise fatigue check (Block 1 vs Block 4 paired t-test)

Outputs:
  ../results/Table_02_behavioral_anova.csv
  ../results/Table_02_posthoc.csv
  ../results/Table_02_fatigue_check.csv

Usage:
  python 01_behavioral_analysis.py
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA_DIR = os.path.join(PROJECT, 'data', 'behavioral')
RESULTS_DIR = os.path.join(PROJECT, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

CONDITIONS = ['1-back', '2-back', '3-back']
LOAD_LEVELS = ['Low', 'Medium', 'High']
ALPHA = 0.05

print("=" * 72)
print("CR36 — Behavioral Analysis (Table 2)")
print("=" * 72)

# ---------------------------------------------------------------------------
# Load behavioral summary
# ---------------------------------------------------------------------------
behav = pd.read_csv(os.path.join(DATA_DIR, 'behavioral_summary.csv'))
trial = pd.read_csv(os.path.join(DATA_DIR, 'trial_level_data.csv'))
print(f"\nLoaded {behav.shape[0]} subject×condition rows from behavioral_summary.csv")
print(f"Loaded {trial.shape[0]} trial-level rows from trial_level_data.csv")


# ---------------------------------------------------------------------------
# Repeated-measures ANOVA function with Mauchly + Greenhouse-Geisser correction
# ---------------------------------------------------------------------------
def rm_anova(values_long, subject_col, condition_col, dv_col):
    """
    One-way within-subject ANOVA with Greenhouse-Geisser correction.
    values_long : DataFrame in long format
    Returns dict with F, p, df1, df2, eta2_p, GG_epsilon, mauchly_p
    """
    wide = values_long.pivot(index=subject_col, columns=condition_col,
                             values=dv_col)[LOAD_LEVELS]
    vals = wide.values  # (n_subj, k)
    n_subj, k = vals.shape

    grand_mean = vals.mean()
    cond_means = vals.mean(axis=0)
    sub_means = vals.mean(axis=1)

    ss_cond = n_subj * np.sum((cond_means - grand_mean) ** 2)
    ss_sub = k * np.sum((sub_means - grand_mean) ** 2)
    ss_total = np.sum((vals - grand_mean) ** 2)
    ss_resid = ss_total - ss_cond - ss_sub

    df_cond = k - 1
    df_resid = (k - 1) * (n_subj - 1)

    ms_cond = ss_cond / df_cond
    ms_resid = ss_resid / df_resid

    F = ms_cond / ms_resid
    p = 1 - stats.f.cdf(F, df_cond, df_resid)
    eta2_p = ss_cond / (ss_cond + ss_resid)

    # Mauchly's test of sphericity (only meaningful for k > 2)
    # Compute pairwise differences, get covariance matrix
    diffs = np.column_stack([
        vals[:, i] - vals[:, j]
        for i, j in combinations(range(k), 2)
    ])
    cov_diff = np.cov(diffs, rowvar=False)
    if cov_diff.ndim == 0:
        cov_diff = np.array([[float(cov_diff)]])
    # W statistic: det(S) / [trace(S)/m]^m  where m is the dimension
    # (Simplified form for one-factor)
    m = cov_diff.shape[0]
    try:
        det_S = np.linalg.det(cov_diff)
        trace_S = np.trace(cov_diff)
        if trace_S > 0:
            W = det_S / ((trace_S / m) ** m)
            chi2_stat = -(n_subj - 1) * np.log(W) if W > 0 else 0
            df_mauchly = m * (m + 1) / 2 - 1
            mauchly_p = 1 - stats.chi2.cdf(chi2_stat, df_mauchly)
        else:
            mauchly_p = np.nan
    except np.linalg.LinAlgError:
        mauchly_p = np.nan

    # Greenhouse-Geisser epsilon
    if not np.isnan(cov_diff).any():
        eigvals = np.linalg.eigvalsh(cov_diff)
        eigvals = eigvals[eigvals > 1e-10]
        if len(eigvals) > 0:
            gg_eps = (eigvals.sum() ** 2) / (len(eigvals) * (eigvals ** 2).sum())
            gg_eps = max(min(gg_eps, 1.0), 1.0 / df_cond)
        else:
            gg_eps = 1.0
    else:
        gg_eps = 1.0

    # GG-corrected p
    df_cond_gg = df_cond * gg_eps
    df_resid_gg = df_resid * gg_eps
    p_gg = 1 - stats.f.cdf(F, df_cond_gg, df_resid_gg)

    return {
        'F': F, 'p': p, 'p_GG': p_gg,
        'df1': df_cond, 'df2': df_resid,
        'df1_GG': df_cond_gg, 'df2_GG': df_resid_gg,
        'eta2_p': eta2_p,
        'GG_epsilon': gg_eps,
        'mauchly_W': W if 'W' in locals() else np.nan,
        'mauchly_p': mauchly_p,
        'cond_means': cond_means.tolist(),
        'cond_sds': vals.std(axis=0, ddof=1).tolist()
    }


# ---------------------------------------------------------------------------
# Bonferroni-corrected pairwise post-hoc paired t-tests
# ---------------------------------------------------------------------------
def pairwise_posthoc(values_long, subject_col, condition_col, dv_col, n_comp=3):
    wide = values_long.pivot(index=subject_col, columns=condition_col,
                             values=dv_col)[LOAD_LEVELS]
    rows = []
    for i, j in combinations(range(len(LOAD_LEVELS)), 2):
        c1, c2 = LOAD_LEVELS[i], LOAD_LEVELS[j]
        t, p = stats.ttest_rel(wide[c1], wide[c2])
        # Cohen's dz for paired
        diff = wide[c1] - wide[c2]
        dz = diff.mean() / diff.std(ddof=1)
        p_bonf = min(p * n_comp, 1.0)
        rows.append({
            'Comparison': f'{c1} vs {c2}',
            't': t, 'df': len(wide) - 1,
            'p_uncorrected': p,
            'p_Bonferroni': p_bonf,
            'Cohens_dz': dz,
            'mean_diff': wide[c1].mean() - wide[c2].mean(),
            'significant': p_bonf < ALPHA
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Run ANOVAs for ACC, RT, NASA-TLX
# ---------------------------------------------------------------------------
metrics_info = [
    ('Accuracy_pct', 'Accuracy (%)'),
    ('RT_ms', 'Reaction Time (ms)'),
    ('NASA_TLX', 'NASA-TLX Overall Score')
]

main_rows = []
posthoc_dfs = []

for metric_col, metric_label in metrics_info:
    print(f"\n--- {metric_label} ---")
    result = rm_anova(behav, 'Participant_ID', 'Load_Level', metric_col)
    print(f"  Means (Low/Med/High): {result['cond_means'][0]:.2f} / "
          f"{result['cond_means'][1]:.2f} / {result['cond_means'][2]:.2f}")
    print(f"  SDs   (Low/Med/High): {result['cond_sds'][0]:.2f} / "
          f"{result['cond_sds'][1]:.2f} / {result['cond_sds'][2]:.2f}")
    print(f"  Mauchly's W = {result['mauchly_W']:.3f}, p = {result['mauchly_p']:.3f}")
    print(f"  G-G epsilon = {result['GG_epsilon']:.3f}")
    print(f"  F({result['df1']:.0f}, {result['df2']:.0f}) = {result['F']:.2f}, "
          f"p = {result['p']:.4f} (GG-corrected p = {result['p_GG']:.4f})")
    print(f"  η²_p = {result['eta2_p']:.3f}")

    main_rows.append({
        'Behavioral_Index': metric_label,
        'Low_Load_Mean': f"{result['cond_means'][0]:.2f}",
        'Low_Load_SD': f"{result['cond_sds'][0]:.2f}",
        'Medium_Load_Mean': f"{result['cond_means'][1]:.2f}",
        'Medium_Load_SD': f"{result['cond_sds'][1]:.2f}",
        'High_Load_Mean': f"{result['cond_means'][2]:.2f}",
        'High_Load_SD': f"{result['cond_sds'][2]:.2f}",
        'F': f"{result['F']:.2f}",
        'df1': int(result['df1']),
        'df2': int(result['df2']),
        'p': '< .001' if result['p'] < 0.001 else f"{result['p']:.3f}",
        'eta2_p': f"{result['eta2_p']:.3f}",
        'Mauchly_p': f"{result['mauchly_p']:.3f}",
        'GG_epsilon': f"{result['GG_epsilon']:.3f}"
    })

    # Post-hoc
    print("  Post-hoc (Bonferroni):")
    posthoc = pairwise_posthoc(behav, 'Participant_ID', 'Load_Level', metric_col)
    posthoc['Metric'] = metric_label
    for _, row in posthoc.iterrows():
        sig_str = '***' if row['p_Bonferroni'] < 0.001 else ('**' if row['p_Bonferroni'] < 0.01 else ('*' if row['p_Bonferroni'] < 0.05 else 'ns'))
        print(f"    {row['Comparison']:<20s}  t = {row['t']:+.2f}  p_bonf = {row['p_Bonferroni']:.4f}  dz = {row['Cohens_dz']:+.2f}  [{sig_str}]")
    posthoc_dfs.append(posthoc)

main_df = pd.DataFrame(main_rows)
main_df.to_csv(os.path.join(RESULTS_DIR, 'Table_02_behavioral_anova.csv'), index=False)
print(f"\nSaved: Table_02_behavioral_anova.csv")

posthoc_df = pd.concat(posthoc_dfs, ignore_index=True)
posthoc_df.to_csv(os.path.join(RESULTS_DIR, 'Table_02_posthoc.csv'), index=False)
print(f"Saved: Table_02_posthoc.csv")


# ---------------------------------------------------------------------------
# Block-wise fatigue check (Block 1 vs Block 4 within each condition)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("Block-wise fatigue check (paper Section 3.1: all p > 0.18)")
print("=" * 72)

fatigue_rows = []
for cond in CONDITIONS:
    cond_trials = trial[trial['Condition'] == cond]
    if len(cond_trials) == 0:
        continue
    for metric_col, metric_label in [('Accuracy', 'Accuracy'), ('RT_ms', 'RT')]:
        b1, b4 = [], []
        for sid in cond_trials['Participant_ID'].unique():
            sub = cond_trials[cond_trials['Participant_ID'] == sid]
            b1_sub = sub[sub['Block_Within_Condition'] == 1]
            b4_sub = sub[sub['Block_Within_Condition'] == 4]
            if metric_col == 'Accuracy':
                b1.append(b1_sub['Accuracy'].mean() * 100)
                b4.append(b4_sub['Accuracy'].mean() * 100)
            else:
                rt1 = b1_sub[b1_sub['Accuracy'] == 1]['RT_ms']
                rt4 = b4_sub[b4_sub['Accuracy'] == 1]['RT_ms']
                if len(rt1) > 0 and len(rt4) > 0:
                    b1.append(rt1.mean())
                    b4.append(rt4.mean())

        if len(b1) > 5:
            b1_arr = np.array(b1)
            b4_arr = np.array(b4)
            t, p = stats.ttest_rel(b1_arr, b4_arr)
            fatigue_rows.append({
                'Condition': cond,
                'Metric': metric_label,
                'Block1_M': float(b1_arr.mean()),
                'Block1_SD': float(b1_arr.std(ddof=1)),
                'Block4_M': float(b4_arr.mean()),
                'Block4_SD': float(b4_arr.std(ddof=1)),
                't_paired': float(t),
                'p': float(p),
                'fatigue_present': bool(p < 0.18)
            })
            print(f"  {cond:<8s} {metric_label:<10s}: "
                  f"B1 = {b1_arr.mean():.2f}, B4 = {b4_arr.mean():.2f}, "
                  f"t = {t:+.2f}, p = {p:.3f}")

fatigue_df = pd.DataFrame(fatigue_rows)
fatigue_df.to_csv(os.path.join(RESULTS_DIR, 'Table_02_fatigue_check.csv'), index=False)
print(f"\nSaved: Table_02_fatigue_check.csv")

print("\n" + "=" * 72)
print("Behavioral analysis complete.")
print("=" * 72)
