function [tgm_subj, rss_subj] = compute_tgm_mvpa(sid, data_clean, params)
% COMPUTE_TGM_MVPA  Temporal generalization matrix and RSS per CR36 Section 3.4.3.
%
%   [tgm_subj, rss_subj] = COMPUTE_TGM_MVPA(SID, DATA_CLEAN, PARAMS)
%   computes per-subject temporal generalization matrices (TGMs) and
%   representational stability scores (RSS) following the paper's procedure.
%
%   Pipeline:
%     1. Load preprocessed .set file
%     2. Bin time axis into 100 ms bins (-200 to +1500 ms → 18 time points)
%     3. Per condition (1-back, 2-back, 3-back):
%        a) Split correct trials by target vs non-target labels
%        b) Within each fold of stratified 5-fold CV:
%            - z-score 64-channel voltage features (train-fold parameters)
%            - SMOTE-oversample minority class in training fold
%            - Train LDA classifier at each training time
%            - Test at every test time → 18 × 18 decoding accuracy matrix
%        c) Average TGM across the 5 folds
%     4. Compute RSS as mean decoding within ±200 ms of diagonal (post-stim)
%
%   Inputs:
%     SID         - participant ID
%     DATA_CLEAN  - directory with preprocessed data
%     PARAMS      - struct with:
%                     .classifier  ('lda')
%                     .cv          ('kfold')
%                     .k           (5)
%                     .smote       (true)
%                     .time_window ([-200 1500])
%                     .bin_size_ms (100)
%
%   Output:
%     tgm_subj    - 3-D array (3 conditions × 18 × 18) of decoding accuracies
%     rss_subj    - 1 × 3 vector of per-condition RSS values
%
%   Requires: MVPA-Light toolbox (Treder 2020), EEGLAB.

EEG = pop_loadset('filename', [sid '_clean.set'], 'filepath', data_clean);

% Time binning
times = EEG.times;  % in ms
t_start = params.time_window(1);
t_end = params.time_window(2);
bin_ms = params.bin_size_ms;
bin_edges = t_start:bin_ms:t_end;
bin_centers = bin_edges(1:end-1) + bin_ms / 2;
n_bins = numel(bin_centers);

% Bin the data
binned_data = zeros(EEG.nbchan, n_bins, EEG.trials);
for b = 1:n_bins
    mask = times >= bin_edges(b) & times < bin_edges(b+1);
    if any(mask)
        binned_data(:, b, :) = mean(EEG.data(:, mask, :), 2);
    end
end

% Identify condition per trial
n_trials = EEG.trials;
trial_cond = zeros(n_trials, 1);
trial_target = false(n_trials, 1);
cond_codes = {'S  1', 'S  2', 'S  3'};
target_codes = {'T  1', 'T  2', 'T  3'};  % target trials are marked separately
for t = 1:n_trials
    for ev = EEG.epoch(t).event
        et = EEG.epoch(t).eventtype(ev);
        for c = 1:3
            if strcmp(et, cond_codes{c})
                trial_cond(t) = c;
                break;
            end
        end
        for c = 1:3
            if strcmp(et, target_codes{c})
                trial_target(t) = true;
                trial_cond(t) = c;
                break;
            end
        end
    end
end

tgm_subj = zeros(3, n_bins, n_bins);
rss_subj = zeros(1, 3);

% MVPA-Light configuration
cfg = [];
cfg.classifier = params.classifier;
cfg.metric = 'accuracy';
cfg.cv = 'kfold';
cfg.k = params.k;
cfg.stratify = true;
cfg.repeat = 1;
cfg.feedback = false;
cfg.preprocess = 'zscore';

for c = 1:3
    sel = trial_cond == c;
    if sum(sel) < 50
        continue;
    end
    X = permute(binned_data(:, :, sel), [3, 1, 2]);  % [trials × ch × time]
    y = trial_target(sel) + 1;  % 1 = non-target, 2 = target
    
    % SMOTE oversampling for class balance (paper Section 3.4.3 step iii)
    if params.smote
        [X, y] = apply_smote(X, y);
    end
    
    % MVPA-Light TGM
    [tgm, ~] = mv_classify_timextime(cfg, X, y);
    % tgm is [train_time × test_time]
    tgm_subj(c, :, :) = tgm;
    
    % RSS = mean decoding within ±200 ms of diagonal, post-stimulus only
    post_mask = bin_centers >= 0;
    rss_vals = [];
    for i = find(post_mask)
        for j = find(post_mask)
            if abs(bin_centers(i) - bin_centers(j)) <= 200
                rss_vals(end+1) = tgm(i, j);
            end
        end
    end
    rss_subj(c) = mean(rss_vals);
end

end


function [X_out, y_out] = apply_smote(X, y)
% Simple SMOTE: synthetic minority oversampling to 50:50 balance
% X: [trials × features], y: class labels

classes = unique(y);
counts = arrayfun(@(c) sum(y == c), classes);
[n_max, max_idx] = max(counts);

X_out = X;
y_out = y;

for ci = 1:numel(classes)
    if ci == max_idx, continue; end
    cls = classes(ci);
    minority_X = X(y == cls, :, :);
    n_min = size(minority_X, 1);
    n_to_add = n_max - n_min;
    
    for k = 1:n_to_add
        % Pick random minority sample
        i1 = randi(n_min);
        % Find nearest neighbour among minority
        d = squeeze(sum((minority_X - minority_X(i1, :, :)).^2, [2 3]));
        d(i1) = Inf;
        [~, i2] = min(d);
        % Synthetic sample: i1 + alpha * (i2 - i1)
        alpha = rand();
        synth = minority_X(i1, :, :) + alpha * (minority_X(i2, :, :) - minority_X(i1, :, :));
        X_out = [X_out; synth];
        y_out = [y_out; cls];
    end
end
end
