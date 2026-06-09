#!/usr/bin/env python3
"""
03_rss_correlation_analysis.py
===============================
Representational stability and correlation analyses for CR36 study.

Reproduces:
  - Table 6: RSS × three cognitive load conditions with 95% BCa bootstrap CIs
  - Table 7: Pearson correlation matrix among C, L, σ, and RSS

Performs:
  - One-way repeated-measures ANOVA on RSS
  - Bonferroni-corrected post-hoc paired tests on RSS
  - 95% bias-corrected and accelerated (BCa) bootstrap CIs for each condition mean
    (5000 bootstrap resamples)
  - Pearson correlation matrix (subject-level data)

Outputs:
  ../results/Table_06_rss_anova.csv
  ../results/Table_07_correlation_matrix.csv
  ../results/posthoc_rss.csv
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

LOAD_LEVELS = ['Low', 'Medium', 'High']
N_BOOT = 5000
RNG_SEED = 20240318

print("=" * 72)
print("CR36 — RSS and Correlation Analyses (Tables 6, 7)")
print("=" * 72)

df = pd.read_csv(os.path.join(EEG_DIR, 'subject_metrics.csv'))
print(f"\nLoaded subject_metrics.csv: {df.shape[0]} rows")

# ---------------------------------------------------------------------------
# 95% BCa bootstrap CI for a 1-sample mean
# ---------------------------------------------------------------------------
def bca_ci(data, n_boot=5000, alpha=0.05, rng_seed=None):
    """Bias-corrected and accelerated bootstrap confidence interval."""
    rng = np.random.default_rng(rng_seed)
    data = np.asarray(data)
    n = len(data)
    theta_hat = data.mean()
    
    # Bootstrap distribution
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.array([data[idx].mean() for idx in boot_idx])
    
    # Bias correction
    n_below = (boot_means < theta_hat).sum()
    if n_below == 0 or n_below == n_boot:
        # Fall back to percentile method
        lo = np.quantile(boot_means, alpha / 2)
        hi = np.quantile(boot_means, 1 - alpha / 2)
        return lo, hi
    z0 = stats.norm.ppf(n_below / n_boot)
    
    # Acceleration (jackknife)
    jack_means = np.array([data[np.arange(n) != i].mean() for i in range(n)])
    jack_mean_of_means = jack_means.mean()
    num = np.sum((jack_mean_of_means - jack_means) ** 3)
    den = 6 * (np.sum((jack_mean_of_means - jack_means) ** 2) ** 1.5)
    a_hat = num / den if den > 0 else 0
    
    # Adjusted percentiles
    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)
    
    def adjust(z):
        return stats.norm.cdf(z0 + (z0 + z) / (1 - a_hat * (z0 + z)))
    
    alpha_lo = adjust(z_lo)
    alpha_hi = adjust(z_hi)
    
    lo = np.quantile(boot_means, alpha_lo)
    hi = np.quantile(boot_means, alpha_hi)
    return lo, hi

# ---------------------------------------------------------------------------
# TABLE 6: RSS ANOVA + BCa CIs
# ---------------------------------------------------------------------------
print("\n--- Table 6: RSS analysis ---")
wide = df.pivot(index='Participant_ID', columns='Load_Level', values='RSS')[LOAD_LEVELS]
v = wide.values
n, k = v.shape
gm = v.mean()
cm = v.mean(0)
sm = v.mean(1)
sds = v.std(0, ddof=1)
ss_c = n * ((cm - gm) ** 2).sum()
ss_s = k * ((sm - gm) ** 2).sum()
ss_t = ((v - gm) ** 2).sum()
ss_r = ss_t - ss_c - ss_s
df_c = k - 1
df_r = (k - 1) * (n - 1)
F = (ss_c / df_c) / (ss_r / df_r)
p = 1 - stats.f.cdf(F, df_c, df_r)
eta2 = ss_c / (ss_c + ss_r)

print(f"  RSS ANOVA: F({df_c},{df_r}) = {F:.2f}, p = {p:.4f}, η²_p = {eta2:.3f}")

# BCa bootstrap CIs
print("  Computing 95% BCa bootstrap CIs (5000 resamples)...")
cis = []
for i, cond in enumerate(LOAD_LEVELS):
    lo, hi = bca_ci(v[:, i], n_boot=N_BOOT, rng_seed=RNG_SEED + i)
    cis.append((lo, hi))
    print(f"    {cond}: M = {cm[i]:.3f}, SD = {sds[i]:.3f}, 95% BCa CI [{lo:.3f}, {hi:.3f}]")

table6 = pd.DataFrame([{
    'Metric': 'RSS',
    'Low_Load':    f"{cm[0]:.3f} ± {sds[0]:.3f} [{cis[0][0]:.3f}, {cis[0][1]:.3f}]",
    'Medium_Load': f"{cm[1]:.3f} ± {sds[1]:.3f} [{cis[1][0]:.3f}, {cis[1][1]:.3f}]",
    'High_Load':   f"{cm[2]:.3f} ± {sds[2]:.3f} [{cis[2][0]:.3f}, {cis[2][1]:.3f}]",
    'F_value': f"{F:.2f}",
    'df1': int(df_c),
    'df2': int(df_r),
    'p_value': '< .001' if p < 0.001 else f"{p:.3f}",
    'eta2_partial': f"{eta2:.3f}",
}])
table6.to_csv(os.path.join(RESULTS_DIR, 'Table_06_rss_anova.csv'), index=False)
print("Saved: Table_06_rss_anova.csv")

# Post-hoc
print("\n  Post-hoc (Bonferroni, 3 comparisons):")
posthoc_rows = []
for i, j in combinations(range(k), 2):
    c1, c2 = LOAD_LEVELS[i], LOAD_LEVELS[j]
    t, pp = stats.ttest_rel(v[:, i], v[:, j])
    diff = v[:, i] - v[:, j]
    dz = diff.mean() / diff.std(ddof=1)
    p_bonf = min(pp * 3, 1.0)
    sig = '***' if p_bonf < 0.001 else ('**' if p_bonf < 0.01 else ('*' if p_bonf < 0.05 else 'ns'))
    print(f"    {c1:6s} vs {c2:6s}: t = {t:+.2f}, p_bonf = {p_bonf:.4f}, dz = {dz:+.2f}  [{sig}]")
    posthoc_rows.append({
        'Comparison': f'{c1} vs {c2}',
        't': float(t), 'df': n - 1,
        'p_uncorrected': float(pp),
        'p_Bonferroni': float(p_bonf),
        'Cohens_dz': float(dz),
        'mean_diff': float(cm[i] - cm[j]),
        'significance': sig
    })
pd.DataFrame(posthoc_rows).to_csv(os.path.join(RESULTS_DIR, 'posthoc_rss.csv'), index=False)
print("Saved: posthoc_rss.csv")

# ---------------------------------------------------------------------------
# TABLE 7: Pearson correlation matrix (subject-level)
# ---------------------------------------------------------------------------
print("\n--- Table 7: Correlation matrix (subject means, N=32) ---")

# Compute subject-mean values across the 3 conditions
sub_means = df.groupby('Participant_ID')[['C_clustering', 'L_pathlength',
                                            'sigma_smallworld', 'RSS']].mean()
print(f"  Computed subject means across 3 conditions for {sub_means.shape[0]} participants")

# Pearson correlation matrix
labels = ['C_clustering', 'L_pathlength', 'sigma_smallworld', 'RSS']
display_labels = ['Clustering Coefficient C', 'Characteristic Path Length L',
                  'Small-World Index σ', 'RSS']

corr_rows = []
print(f"\n  {'Variable':<32s}     1       2       3       4")
for i, lab in enumerate(display_labels):
    row = {'Variable': f'{i+1}. {lab}'}
    for j, l2 in enumerate(labels):
        if i == j:
            row[f'col_{j+1}'] = '—'
        elif j < i:
            # Lower triangle
            r, p = stats.pearsonr(sub_means[labels[i]], sub_means[l2])
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
            row[f'col_{j+1}'] = f"{r:+.2f}{sig}"
        else:
            row[f'col_{j+1}'] = '—'
    corr_rows.append(row)
    # Print
    vals = [row[f'col_{j+1}'] for j in range(4)]
    print(f"  {row['Variable']:<32s}  {vals[0]:>7s} {vals[1]:>7s} {vals[2]:>7s} {vals[3]:>7s}")

corr_df = pd.DataFrame(corr_rows)
corr_df.columns = ['Variable'] + display_labels
corr_df.to_csv(os.path.join(RESULTS_DIR, 'Table_07_correlation_matrix.csv'), index=False)
print("\nSaved: Table_07_correlation_matrix.csv")
print('  Note: ** p < .01, *** p < .001')

print("\n" + "=" * 72)
print("RSS and correlation analyses complete.")
print("=" * 72)
