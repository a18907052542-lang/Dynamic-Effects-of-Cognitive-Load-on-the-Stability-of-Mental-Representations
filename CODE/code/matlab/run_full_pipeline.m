%% run_full_pipeline.m
% =========================================================================
% Master analysis pipeline for the CR36 cognitive load EEG study.
%
% This script orchestrates the complete EEG analysis pipeline as described
% in the paper's Methods Section 3.4, executing each stage in order:
%   1. EEG preprocessing  (EEGLAB 2024.0 toolbox)
%   2. Time-varying wPLI sliding-window functional connectivity
%   3. Graph-theoretic network topology metrics  (Brain Connectivity Toolbox)
%   4. Temporal generalization decoding         (MVPA-Light toolbox)
%   5. RSS index computation                    (±200 ms diagonal band)
%   6. Statistical aggregation and export
%
% Required toolboxes:
%   - EEGLAB 2024.0   (https://sccn.ucsd.edu/eeglab/)
%   - MVPA-Light      (https://github.com/treder/MVPA-Light)
%   - Brain Connectivity Toolbox (https://www.nitrc.org/projects/bct/)
%
% Expected directory layout under PROJECT_ROOT:
%   data/eeg_raw/       Subject .vhdr/.vmrk/.eeg triplets (raw BrainVision)
%   data/eeg_clean/     Preprocessed .set files (output of preprocess stage)
%   data/eeg_derivatives/  Group-level connectivity & decoding outputs
%
% Author: CR36 analysis pipeline
% =========================================================================

clearvars; close all; clc;

% -------------------------------------------------------------------------
% Paths
% -------------------------------------------------------------------------
PROJECT_ROOT  = fileparts(fileparts(fileparts(mfilename('fullpath'))));
DATA_RAW      = fullfile(PROJECT_ROOT, 'data', 'eeg_raw');
DATA_CLEAN    = fullfile(PROJECT_ROOT, 'data', 'eeg_clean');
DATA_DERIV    = fullfile(PROJECT_ROOT, 'data', 'eeg_derivatives');
RESULTS_DIR   = fullfile(PROJECT_ROOT, 'results');

if ~exist(DATA_CLEAN, 'dir'),  mkdir(DATA_CLEAN);  end
if ~exist(DATA_DERIV, 'dir'),  mkdir(DATA_DERIV);  end
if ~exist(RESULTS_DIR, 'dir'), mkdir(RESULTS_DIR); end

% Subject list
SUBJECTS = arrayfun(@(i) sprintf('S%02d', i), 1:32, 'UniformOutput', false);
N_SUBJ   = numel(SUBJECTS);

% Condition labels
CONDITIONS = {'1-back', '2-back', '3-back'};
LOAD_LEVELS = {'Low', 'Medium', 'High'};
N_COND = numel(CONDITIONS);

% =========================================================================
% Stage 1: EEG preprocessing
% =========================================================================
fprintf('\n========== Stage 1: EEG Preprocessing (EEGLAB) ==========\n');
for s = 1:N_SUBJ
    sid = SUBJECTS{s};
    fprintf('[%d/%d] Preprocessing %s ...\n', s, N_SUBJ, sid);
    try
        preprocess_eeg_eeglab(sid, DATA_RAW, DATA_CLEAN);
    catch ME
        fprintf('  WARNING: preprocessing failed for %s (%s)\n', sid, ME.message);
    end
end

% =========================================================================
% Stage 2: Time-varying wPLI computation
% =========================================================================
fprintf('\n========== Stage 2: Time-Varying wPLI ==========\n');
% Sliding-window parameters per Section 3.4.1
WPLI_PARAMS.theta = struct('band',[4 8],    'win_ms',1000, 'step_ms',50);
WPLI_PARAMS.alpha = struct('band',[8 13],   'win_ms',600,  'step_ms',50);

% Pre-allocate group-level matrices
wpli_group = zeros(2, N_COND, 64, 64);  % bands × conditions × ch × ch

for s = 1:N_SUBJ
    sid = SUBJECTS{s};
    fprintf('[%d/%d] wPLI for %s ...\n', s, N_SUBJ, sid);
    try
        wpli_subj = compute_wpli_sliding_window(sid, DATA_CLEAN, WPLI_PARAMS);
        % Aggregate
        for b = 1:2
            for c = 1:N_COND
                wpli_group(b, c, :, :) = squeeze(wpli_group(b, c, :, :)) + ...
                                          squeeze(wpli_subj(b, c, :, :)) / N_SUBJ;
            end
        end
    catch ME
        fprintf('  WARNING: wPLI failed for %s (%s)\n', sid, ME.message);
    end
end

% Save group-level wPLI matrices
save(fullfile(DATA_DERIV, 'wpli_group_matrices.mat'), 'wpli_group', '-v7.3');

% =========================================================================
% Stage 3: Graph-theoretic metrics
% =========================================================================
fprintf('\n========== Stage 3: Graph-Theoretic Topology Metrics ==========\n');
% Per-subject metrics: C, L, Q, E_glob, sigma (theta band only per paper)
metrics_table = table();
for s = 1:N_SUBJ
    sid = SUBJECTS{s};
    for c = 1:N_COND
        fprintf('[%d/%d] Graph metrics for %s — %s ...\n', s, N_SUBJ, sid, LOAD_LEVELS{c});
        try
            wpli_mat = squeeze(wpli_group(1, c, :, :));  % theta band
            mets = compute_graph_metrics_bct(wpli_mat, 0.20);  % top-20%% threshold
            newrow = table({sid}, {CONDITIONS{c}}, {LOAD_LEVELS{c}}, ...
                            mets.C, mets.L, mets.Q, mets.E_glob, mets.sigma, ...
                'VariableNames', {'Participant_ID','Condition','Load_Level', ...
                                  'C_clustering','L_pathlength','Q_modularity', ...
                                  'Eglob_efficiency','sigma_smallworld'});
            metrics_table = [metrics_table; newrow];
        catch ME
            fprintf('  WARNING: %s\n', ME.message);
        end
    end
end
writetable(metrics_table, fullfile(DATA_DERIV, 'graph_metrics_per_subject.csv'));

% =========================================================================
% Stage 4: Temporal Generalization Matrix decoding
% =========================================================================
fprintf('\n========== Stage 4: TGM Decoding (MVPA-Light) ==========\n');
TGM_PARAMS.classifier   = 'lda';
TGM_PARAMS.cv           = 'kfold';
TGM_PARAMS.k            = 5;
TGM_PARAMS.smote        = true;
TGM_PARAMS.time_window  = [-200, 1500];
TGM_PARAMS.bin_size_ms  = 100;

tgm_group = zeros(N_COND, 18, 18);
rss_per_subj = zeros(N_SUBJ, N_COND);
for s = 1:N_SUBJ
    sid = SUBJECTS{s};
    fprintf('[%d/%d] TGM for %s ...\n', s, N_SUBJ, sid);
    try
        [tgm_s, rss_s] = compute_tgm_mvpa(sid, DATA_CLEAN, TGM_PARAMS);
        for c = 1:N_COND
            tgm_group(c, :, :) = squeeze(tgm_group(c, :, :)) + ...
                                  squeeze(tgm_s(c, :, :)) / N_SUBJ;
            rss_per_subj(s, c) = rss_s(c);
        end
    catch ME
        fprintf('  WARNING: TGM failed for %s (%s)\n', sid, ME.message);
    end
end
save(fullfile(DATA_DERIV, 'tgm_group_avg.mat'), 'tgm_group', '-v7.3');
save(fullfile(DATA_DERIV, 'rss_per_subject.mat'), 'rss_per_subj', '-v7.3');

% =========================================================================
% Stage 5: Export to CSV for downstream Python and R analyses
% =========================================================================
fprintf('\n========== Stage 5: Export Combined Subject-Level CSV ==========\n');

% Combine all per-subject metrics
all_rows = [];
for s = 1:N_SUBJ
    sid = SUBJECTS{s};
    for c = 1:N_COND
        idx = find(strcmp(metrics_table.Participant_ID, sid) & ...
                   strcmp(metrics_table.Load_Level, LOAD_LEVELS{c}));
        if ~isempty(idx)
            row = metrics_table(idx(1), :);
            row.RSS = rss_per_subj(s, c);
            all_rows = [all_rows; row];
        end
    end
end
writetable(all_rows, fullfile(DATA_DERIV, 'subject_metrics_matlab.csv'));

fprintf('\n========== Pipeline complete ==========\n');
fprintf('Outputs in: %s\n', DATA_DERIV);
fprintf('Run the Python analysis scripts in code/python/ next to produce ');
fprintf('Tables 2-8 and Figures 8-13.\n\n');
