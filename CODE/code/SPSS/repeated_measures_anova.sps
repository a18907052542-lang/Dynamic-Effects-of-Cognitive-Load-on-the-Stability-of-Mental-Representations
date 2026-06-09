* ============================================================================.
* repeated_measures_anova.sps                                                 .
* ============================================================================.
* Repeated-measures ANOVA analyses for the CR36 cognitive load study.         .
*                                                                             .
* Reproduces Tables 2, 3, 4, 5, 6 of the paper using SPSS GLM REPEATED        .
* MEASURES procedure.                                                         .
*                                                                             .
* Required input:                                                             .
*   wide-format CSV with rows = participants and columns =                    .
*   {metric}_Low, {metric}_Medium, {metric}_High                              .
*                                                                             .
* Output: SPSS output viewer with full ANOVA tables, Mauchly's W,             .
*         Greenhouse-Geisser/Huynh-Feldt corrections, partial eta-squared,    .
*         and Bonferroni-corrected pairwise comparisons.                      .
*                                                                             .
* Usage in SPSS:                                                              .
*   1. Open behavioral_summary_wide.csv (or subject_metrics_wide.csv)         .
*      via FILE > Open > Data; or run GET FILE syntax below                   .
*   2. Run this syntax file                                                   .
* ============================================================================.

* --- File paths (adjust to local installation) -------------------------------.
DEFINE !PROJECT_ROOT() "C:/path/to/cr36_project" !ENDDEFINE.

* Load behavioral summary (wide format).
GET DATA
  /TYPE=TXT
  /FILE=!PROJECT_ROOT + "/data/behavioral/behavioral_summary_wide.csv"
  /ENCODING="UTF8"
  /DELIMITERS=","
  /QUALIFIER='"'
  /FIRSTCASE=2
  /VARIABLES=
    Participant_ID A4
    Accuracy_Low F8.2  Accuracy_Medium F8.2  Accuracy_High F8.2
    RT_Low F8.2 RT_Medium F8.2 RT_High F8.2
    NASA_Low F8.2 NASA_Medium F8.2 NASA_High F8.2.
EXECUTE.

* ============================================================================.
* TABLE 2: Behavioral ANOVAs.                                                .
* ============================================================================.

* Accuracy ANOVA.
GLM Accuracy_Low Accuracy_Medium Accuracy_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=Accuracy_pct
  /METHOD=SSTYPE(3)
  /PLOT=PROFILE(Load)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ HOMOGENEITY
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

* Reaction Time ANOVA.
GLM RT_Low RT_Medium RT_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=RT_ms
  /METHOD=SSTYPE(3)
  /PLOT=PROFILE(Load)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

* NASA-TLX ANOVA.
GLM NASA_Low NASA_Medium NASA_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=NASA_TLX
  /METHOD=SSTYPE(3)
  /PLOT=PROFILE(Load)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

* ============================================================================.
* Now switch to EEG-derived metrics (subject_metrics_wide.csv).               .
* ============================================================================.

GET DATA
  /TYPE=TXT
  /FILE=!PROJECT_ROOT + "/data/eeg_derivatives/subject_metrics_wide.csv"
  /ENCODING="UTF8"
  /DELIMITERS=","
  /QUALIFIER='"'
  /FIRSTCASE=2
  /VARIABLES=
    Participant_ID A4
    wPLI_theta_Low F8.3  wPLI_theta_Medium F8.3  wPLI_theta_High F8.3
    wPLI_alpha_Low F8.3  wPLI_alpha_Medium F8.3  wPLI_alpha_High F8.3
    wPLI_FP_Low F8.3     wPLI_FP_Medium F8.3     wPLI_FP_High F8.3
    wPLI_PO_Low F8.3     wPLI_PO_Medium F8.3     wPLI_PO_High F8.3
    C_Low F8.3           C_Medium F8.3           C_High F8.3
    L_Low F8.2           L_Medium F8.2           L_High F8.2
    Q_Low F8.3           Q_Medium F8.3           Q_High F8.3
    Eglob_Low F8.3       Eglob_Medium F8.3       Eglob_High F8.3
    sigma_Low F8.2       sigma_Medium F8.2       sigma_High F8.2
    RSS_Low F8.3         RSS_Medium F8.3         RSS_High F8.3.
EXECUTE.

* ============================================================================.
* TABLE 3: wPLI global ANOVAs.                                               .
* ============================================================================.

GLM wPLI_theta_Low wPLI_theta_Medium wPLI_theta_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=wPLI_theta
  /METHOD=SSTYPE(3)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

GLM wPLI_alpha_Low wPLI_alpha_Medium wPLI_alpha_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=wPLI_alpha
  /METHOD=SSTYPE(3)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

* ============================================================================.
* TABLE 5: Frontoparietal and parietooccipital theta wPLI ANOVAs.            .
* ============================================================================.

GLM wPLI_FP_Low wPLI_FP_Medium wPLI_FP_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=wPLI_FP
  /METHOD=SSTYPE(3)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

GLM wPLI_PO_Low wPLI_PO_Medium wPLI_PO_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=wPLI_PO
  /METHOD=SSTYPE(3)
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05)
  /WSDESIGN=Load.

* ============================================================================.
* TABLE 4: Graph-theoretic metric ANOVAs.                                    .
* ============================================================================.

GLM C_Low C_Medium C_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=C_clustering
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

GLM L_Low L_Medium L_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=L_pathlength
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

GLM Q_Low Q_Medium Q_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=Q_modularity
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

GLM Eglob_Low Eglob_Medium Eglob_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=Eglob_efficiency
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

GLM sigma_Low sigma_Medium sigma_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=sigma_smallworld
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

* ============================================================================.
* TABLE 6: RSS ANOVA.                                                         .
* ============================================================================.

GLM RSS_Low RSS_Medium RSS_High
  /WSFACTOR=Load 3 Polynomial
  /MEASURE=RSS
  /EMMEANS=TABLES(Load) COMPARE ADJ(BONFERRONI)
  /PRINT=DESCRIPTIVES ETASQ
  /CRITERIA=ALPHA(.05).

* ============================================================================.
* End of repeated_measures_anova.sps                                          .
* ============================================================================.
