# =============================================================================
# 02_multilevel_mediation.R
# =============================================================================
# Within-subject multilevel mediation analysis for CR36 cognitive load study.
#
# Reproduces Table 8 of the paper using two converging mediation estimators:
#   1. Bootstrap mediation with 5000 BCa-corrected resamples
#   2. Within-subject multilevel mediation with random intercepts
#
# Mediation model (Figure 13):
#   X (predictor)  : Cognitive load (ordinally coded 1-back/2-back/3-back)
#   Y (outcome)    : Representational stability score (RSS)
#   M1 (mediator)  : Clustering coefficient C
#   M2 (mediator)  : Characteristic path length L
#
# Required packages:
#   lme4, lavaan, boot, dplyr, readr
#
# Output:
#   results/R_mediation_bootstrap.csv
#   results/R_mediation_multilevel.csv
# =============================================================================

required_packages <- c("lme4", "lavaan", "boot", "dplyr", "readr")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
  library(pkg, character.only = TRUE)
}

PROJECT_ROOT <- "../.."
EEG_DIR <- file.path(PROJECT_ROOT, "data", "eeg_derivatives")
RESULTS_DIR <- file.path(PROJECT_ROOT, "results")
dir.create(RESULTS_DIR, showWarnings = FALSE, recursive = TRUE)

set.seed(20240318)
N_BOOT <- 5000

cat("===========================================================\n")
cat("CR36 — Parallel Mediation Analysis (Table 8, Figure 13)\n")
cat("===========================================================\n\n")

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
eeg <- read_csv(file.path(EEG_DIR, "subject_metrics.csv"), show_col_types = FALSE)
cat(sprintf("Loaded %d subject-condition observations\n", nrow(eeg)))

# Standardise variables (pooled 96 observations)
eeg$X  <- as.numeric(scale(eeg$Load_Num))
eeg$M1 <- as.numeric(scale(eeg$C_clustering))
eeg$M2 <- as.numeric(scale(eeg$L_pathlength))
eeg$Y  <- as.numeric(scale(eeg$RSS))

# =============================================================================
# Method 1: Bootstrap mediation with lavaan
# =============================================================================
cat("\n--- Method 1: Bootstrap mediation (lavaan, n = 5000) ---\n")

model_string <- '
  # Mediator paths
  M1 ~ a1 * X
  M2 ~ a2 * X
  # Outcome paths
  Y ~ c_prime * X + b1 * M1 + b2 * M2
  # Indirect effects
  indirect_M1 := a1 * b1
  indirect_M2 := a2 * b2
  total_indirect := indirect_M1 + indirect_M2
  total := c_prime + total_indirect
'

fit_lavaan <- sem(model_string, data = eeg,
                  se = "bootstrap", bootstrap = N_BOOT,
                  estimator = "ML")

cat("\nlavaan parameter estimates:\n")
print(parameterEstimates(fit_lavaan, ci = TRUE, level = 0.95,
                          standardized = FALSE, output = "text"))

# Extract standardised estimates and BCa CIs
boot_ci_table <- parameterEstimates(fit_lavaan, ci = TRUE,
                                      boot.ci.type = "bca.simple")
write_csv(boot_ci_table, file.path(RESULTS_DIR, "R_mediation_bootstrap.csv"))

# =============================================================================
# Method 2: Within-subject multilevel mediation (lme4)
# =============================================================================
cat("\n--- Method 2: Within-subject multilevel mediation (lme4) ---\n")

# Two multilevel models: one per mediator path, plus combined outcome model
# Random intercepts per subject

# Path a1: M1 (C) ~ X (Load) | random intercept per subject
fit_a1_mlm <- lmer(M1 ~ X + (1 | Participant_ID), data = eeg, REML = FALSE)
# Path a2: M2 (L) ~ X
fit_a2_mlm <- lmer(M2 ~ X + (1 | Participant_ID), data = eeg, REML = FALSE)
# Outcome: Y ~ X + M1 + M2
fit_y_mlm <- lmer(Y ~ X + M1 + M2 + (1 | Participant_ID), data = eeg, REML = FALSE)
# Total: Y ~ X (without mediators)
fit_total_mlm <- lmer(Y ~ X + (1 | Participant_ID), data = eeg, REML = FALSE)

cat("\nFixed effects — multilevel models:\n")
cat("\n  Model a1 (M1 ~ X):\n")
print(summary(fit_a1_mlm)$coefficients)
cat("\n  Model a2 (M2 ~ X):\n")
print(summary(fit_a2_mlm)$coefficients)
cat("\n  Outcome model (Y ~ X + M1 + M2):\n")
print(summary(fit_y_mlm)$coefficients)
cat("\n  Total effect model (Y ~ X):\n")
print(summary(fit_total_mlm)$coefficients)

# Extract coefficients
a1_mlm <- fixef(fit_a1_mlm)["X"]
a2_mlm <- fixef(fit_a2_mlm)["X"]
b1_mlm <- fixef(fit_y_mlm)["M1"]
b2_mlm <- fixef(fit_y_mlm)["M2"]
c_prime_mlm <- fixef(fit_y_mlm)["X"]
c_mlm <- fixef(fit_total_mlm)["X"]

# Bootstrap CIs for multilevel mediation
cat(sprintf("\nBootstrapping multilevel mediation (%d resamples) ...\n", N_BOOT))
boot_fn <- function(data, indices) {
  d <- data[indices, ]
  tryCatch({
    a1 <- fixef(lmer(M1 ~ X + (1 | Participant_ID), data = d, REML = FALSE))["X"]
    a2 <- fixef(lmer(M2 ~ X + (1 | Participant_ID), data = d, REML = FALSE))["X"]
    fit_y <- lmer(Y ~ X + M1 + M2 + (1 | Participant_ID), data = d, REML = FALSE)
    b1 <- fixef(fit_y)["M1"]
    b2 <- fixef(fit_y)["M2"]
    c_prime <- fixef(fit_y)["X"]
    c_total <- fixef(lmer(Y ~ X + (1 | Participant_ID), data = d, REML = FALSE))["X"]
    c(a1 = a1, a2 = a2, b1 = b1, b2 = b2,
      c_prime = c_prime, c = c_total,
      a1b1 = a1 * b1, a2b2 = a2 * b2,
      total_indirect = a1 * b1 + a2 * b2)
  }, error = function(e) rep(NA, 9))
}

boot_results <- boot(data = eeg, statistic = boot_fn, R = N_BOOT)

# Extract BCa CIs
effect_names <- c("a1", "a2", "b1", "b2", "c_prime", "c", "a1b1", "a2b2", "total_indirect")
mlm_results <- data.frame()
for (i in seq_along(effect_names)) {
  bci <- tryCatch({
    boot.ci(boot_results, index = i, type = "bca", conf = 0.95)
  }, error = function(e) NULL)
  
  point_est <- boot_results$t0[i]
  if (!is.null(bci)) {
    lo <- bci$bca[1, 4]
    hi <- bci$bca[1, 5]
  } else {
    sorted <- sort(boot_results$t[, i])
    lo <- quantile(sorted, 0.025, na.rm = TRUE)
    hi <- quantile(sorted, 0.975, na.rm = TRUE)
  }
  mlm_results <- rbind(mlm_results, data.frame(
    Effect = effect_names[i],
    Estimate = point_est,
    SE = sd(boot_results$t[, i], na.rm = TRUE),
    CI_lower = lo,
    CI_upper = hi,
    Significant = !(lo < 0 & hi > 0)
  ))
}

cat("\nMultilevel mediation results:\n")
print(mlm_results)
write_csv(mlm_results, file.path(RESULTS_DIR, "R_mediation_multilevel.csv"))

# Percentage mediated
pct_mediated <- abs(mlm_results$Estimate[mlm_results$Effect == "total_indirect"] /
                    mlm_results$Estimate[mlm_results$Effect == "c"]) * 100
cat(sprintf("\nTotal indirect / total = %.1f%% (paper reports 66.2-73.5%%)\n",
            pct_mediated))

cat("\n===========================================================\n")
cat("Mediation analysis complete.\n")
cat("Results: results/R_mediation_bootstrap.csv\n")
cat("         results/R_mediation_multilevel.csv\n")
cat("===========================================================\n")
