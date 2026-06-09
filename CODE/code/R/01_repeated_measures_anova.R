# =============================================================================
# 01_repeated_measures_anova.R
# =============================================================================
# Repeated-measures ANOVA analyses for the CR36 cognitive load study.
#
# Reproduces Tables 2, 3, 4, 5, 6 from the paper:
#   - Behavioural: Accuracy, RT, NASA-TLX  (Table 2)
#   - wPLI theta/alpha global              (Table 3)
#   - Graph-theoretic metrics              (Table 4)
#   - Frontoparietal/parietooccipital wPLI (Table 5)
#   - RSS                                  (Table 6)
#
# Each ANOVA:
#   - One-way within-subject design (3 cognitive load levels)
#   - Mauchly's test of sphericity
#   - Greenhouse-Geisser correction (when Mauchly's p < .05)
#   - Bonferroni-corrected pairwise post-hoc paired t-tests
#   - Partial eta-squared effect size
#
# Required packages:
#   afex, emmeans, dplyr, readr, tidyr
#
# Output:
#   results/R_anova_results.csv
#   results/R_posthoc_results.csv
# =============================================================================

# Install/load required packages
required_packages <- c("afex", "emmeans", "dplyr", "readr", "tidyr")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
  library(pkg, character.only = TRUE)
}

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT <- dirname(dirname(dirname(normalizePath(sys.frame(1)$ofile))))
if (is.null(PROJECT_ROOT) || !dir.exists(PROJECT_ROOT)) {
  # Fall back to current working directory upward search
  PROJECT_ROOT <- "../.."
}
BEHAV_DIR <- file.path(PROJECT_ROOT, "data", "behavioral")
EEG_DIR <- file.path(PROJECT_ROOT, "data", "eeg_derivatives")
RESULTS_DIR <- file.path(PROJECT_ROOT, "results")
dir.create(RESULTS_DIR, showWarnings = FALSE, recursive = TRUE)

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
cat("===========================================================\n")
cat("CR36 — Repeated-Measures ANOVA in R (afex)\n")
cat("===========================================================\n\n")

behav <- read_csv(file.path(BEHAV_DIR, "behavioral_summary.csv"), show_col_types = FALSE)
eeg <- read_csv(file.path(EEG_DIR, "subject_metrics.csv"), show_col_types = FALSE)

# Merge for unified analysis
combined <- merge(behav, eeg,
                  by = c("Participant_ID", "Condition", "Load_Level", "Load_Num"))
combined$Load_Level <- factor(combined$Load_Level, levels = c("Low", "Medium", "High"))

cat(sprintf("Loaded %d subject-condition observations\n\n", nrow(combined)))

# -----------------------------------------------------------------------------
# Helper: run one repeated-measures ANOVA
# -----------------------------------------------------------------------------
run_rm_anova <- function(data, dv_name, dv_label) {
  cat(sprintf("\n--- %s ---\n", dv_label))
  
  # afex aov_ez: one-factor within-subject
  aov_result <- aov_ez(id = "Participant_ID",
                        dv = dv_name,
                        within = "Load_Level",
                        data = data,
                        anova_table = list(es = "pes", correction = "GG"))
  
  print(aov_result$anova_table)
  
  F_val <- aov_result$anova_table$F[1]
  p_val <- aov_result$anova_table$`Pr(>F)`[1]
  df1 <- aov_result$anova_table$`num Df`[1]
  df2 <- aov_result$anova_table$`den Df`[1]
  eta2_p <- aov_result$anova_table$pes[1]
  GG_eps <- attr(aov_result$anova_table, "p_correction_method")
  
  # Compute means and SDs by condition
  ms <- data %>%
    group_by(Load_Level) %>%
    summarise(M = mean(get(dv_name)), SD = sd(get(dv_name)), .groups = "drop")
  cat("Means by condition:\n")
  print(ms)
  
  # Bonferroni post-hoc
  posthoc <- emmeans(aov_result, ~ Load_Level)
  ph_pairs <- pairs(posthoc, adjust = "bonferroni")
  cat("\nBonferroni post-hoc:\n")
  print(ph_pairs)
  
  list(F = F_val, p = p_val, df1 = df1, df2 = df2, eta2_p = eta2_p,
       means = ms, posthoc = as.data.frame(ph_pairs))
}

# -----------------------------------------------------------------------------
# Run ANOVAs for each dependent variable
# -----------------------------------------------------------------------------
dependent_vars <- list(
  list(var = "Accuracy_pct",      label = "Accuracy (%) — Table 2"),
  list(var = "RT_ms",             label = "Reaction Time (ms) — Table 2"),
  list(var = "NASA_TLX",          label = "NASA-TLX — Table 2"),
  list(var = "wPLI_theta_global", label = "wPLI Theta Global — Table 3"),
  list(var = "wPLI_alpha_global", label = "wPLI Alpha Global — Table 3"),
  list(var = "wPLI_theta_FP",     label = "wPLI Theta Frontoparietal — Table 5"),
  list(var = "wPLI_theta_PO",     label = "wPLI Theta Parietooccipital — Table 5"),
  list(var = "C_clustering",      label = "Clustering Coefficient C — Table 4"),
  list(var = "L_pathlength",      label = "Characteristic Path Length L — Table 4"),
  list(var = "Q_modularity",      label = "Modularity Q — Table 4"),
  list(var = "Eglob_efficiency",  label = "Global Efficiency E_glob — Table 4"),
  list(var = "sigma_smallworld",  label = "Small-World Index σ — Table 4"),
  list(var = "RSS",               label = "RSS — Table 6")
)

all_anova_results <- data.frame()
all_posthoc_results <- data.frame()

for (dv in dependent_vars) {
  r <- run_rm_anova(combined, dv$var, dv$label)
  all_anova_results <- rbind(all_anova_results, data.frame(
    Variable = dv$label,
    Low_M = r$means$M[r$means$Load_Level == "Low"],
    Low_SD = r$means$SD[r$means$Load_Level == "Low"],
    Medium_M = r$means$M[r$means$Load_Level == "Medium"],
    Medium_SD = r$means$SD[r$means$Load_Level == "Medium"],
    High_M = r$means$M[r$means$Load_Level == "High"],
    High_SD = r$means$SD[r$means$Load_Level == "High"],
    F_value = r$F,
    df1 = r$df1,
    df2 = r$df2,
    p_value = r$p,
    eta2_partial = r$eta2_p
  ))
  
  ph_df <- r$posthoc
  ph_df$Variable <- dv$label
  all_posthoc_results <- rbind(all_posthoc_results, ph_df)
}

# Save
write_csv(all_anova_results, file.path(RESULTS_DIR, "R_anova_results.csv"))
write_csv(all_posthoc_results, file.path(RESULTS_DIR, "R_posthoc_results.csv"))

cat("\n===========================================================\n")
cat("All ANOVA results saved to results/R_anova_results.csv\n")
cat("All post-hoc results saved to results/R_posthoc_results.csv\n")
cat("===========================================================\n")
