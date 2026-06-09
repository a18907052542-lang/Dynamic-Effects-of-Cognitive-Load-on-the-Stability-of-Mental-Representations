* ============================================================================.
* bootstrap_mediation.sps                                                     .
* ============================================================================.
* Parallel mediation analysis with Bootstrap inference for CR36 cognitive    .
* load study (Table 8 of the paper).                                          .
*                                                                             .
* Mediation model:                                                            .
*   X (predictor) : Cognitive load (1=Low, 2=Medium, 3=High)                  .
*   Y (outcome)   : Representational stability score (RSS)                    .
*   M1            : Clustering coefficient C                                  .
*   M2            : Characteristic path length L                              .
*                                                                             .
* This syntax assumes that Andrew Hayes' PROCESS macro v4.x is installed.    .
* Download: http://www.processmacro.org/                                      .
*                                                                             .
* Required input: subject_metrics_long.csv with one row per                   .
* participant × condition observation containing:                             .
*   Load_Num         numeric load level (1, 2, 3)                             .
*   C_clustering     mediator 1                                                .
*   L_pathlength     mediator 2                                                .
*   RSS              outcome                                                   .
* ============================================================================.

DEFINE !PROJECT_ROOT() "C:/path/to/cr36_project" !ENDDEFINE.

GET DATA
  /TYPE=TXT
  /FILE=!PROJECT_ROOT + "/data/eeg_derivatives/subject_metrics.csv"
  /ENCODING="UTF8"
  /DELIMITERS=","
  /QUALIFIER='"'
  /FIRSTCASE=2
  /VARIABLES=
    Participant_ID A4
    Condition A8
    Load_Level A8
    Load_Num F2
    wPLI_theta_global F8.3
    wPLI_alpha_global F8.3
    wPLI_theta_FP F8.3
    wPLI_theta_PO F8.3
    C_clustering F8.3
    L_pathlength F8.2
    Q_modularity F8.3
    Eglob_efficiency F8.3
    sigma_smallworld F8.2
    RSS F8.3.
EXECUTE.

* ============================================================================.
* PROCESS macro: Parallel mediation (model 4) with bootstrap CIs              .
* ============================================================================.
* Model 4: simple multiple-mediator model with 2 parallel mediators.          .
* boot = 5000:           5000 BCa bootstrap resamples                         .
* conf = 95:             95% confidence intervals                             .
* mc = 1:                Output Monte Carlo confidence intervals              .

PROCESS y=RSS / x=Load_Num / m=C_clustering L_pathlength /
        model=4 /
        boot=5000 /
        conf=95 /
        bc=1 /
        normal=1 /
        stand=1 /
        seed=20240318 /
        save=1.

* ============================================================================.
* Alternative manual approach if PROCESS macro is not available:              .
* ============================================================================.
* Direct OLS regression models followed by manual indirect effect computation.

* Path a1: M1 ~ X.
REGRESSION
  /DEPENDENT C_clustering
  /METHOD=ENTER Load_Num
  /STATISTICS COEFF R ANOVA.

* Path a2: M2 ~ X.
REGRESSION
  /DEPENDENT L_pathlength
  /METHOD=ENTER Load_Num
  /STATISTICS COEFF R ANOVA.

* Outcome model: Y ~ X + M1 + M2 (yields c', b1, b2).
REGRESSION
  /DEPENDENT RSS
  /METHOD=ENTER Load_Num C_clustering L_pathlength
  /STATISTICS COEFF R ANOVA.

* Total effect: Y ~ X (yields c).
REGRESSION
  /DEPENDENT RSS
  /METHOD=ENTER Load_Num
  /STATISTICS COEFF R ANOVA.

* Bootstrap inference for indirect effects (BCa CIs).
BOOTSTRAP
  /SAMPLING METHOD=SIMPLE
  /VARIABLES TARGET=RSS INPUT=Load_Num C_clustering L_pathlength
  /CRITERIA CILEVEL=95 CITYPE=BCA NSAMPLES=5000
  /MISSING USERMISSING=EXCLUDE.

REGRESSION
  /MISSING LISTWISE
  /STATISTICS COEFF R ANOVA
  /CRITERIA=PIN(.05) POUT(.10)
  /NOORIGIN
  /DEPENDENT RSS
  /METHOD=ENTER Load_Num C_clustering L_pathlength.

* ============================================================================.
* End of bootstrap_mediation.sps                                              .
* ============================================================================.
