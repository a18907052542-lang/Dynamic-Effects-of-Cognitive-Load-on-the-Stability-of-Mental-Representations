function eeg_preprocessing_pipeline(subject_id, raw_eeg_path, output_dir)
% EEG_PREPROCESSING_PIPELINE  EEG offline preprocessing per paper Section 3.3
%
% Processing steps (in order):
%   1. Load raw BrainVision .vhdr file (EEGLAB)
%   2. Bandpass filter 0.1-45 Hz (FIR, zero-phase)
%   3. Downsample to 250 Hz
%   4. Bad channel detection (SD > 3*global mean) and spherical spline interpolation
%   5. ICA decomposition (Infomax)
%   6. ICLabel automatic component classification (threshold 0.85)
%   7. Manual verification of ocular components
%   8. Component removal and back-projection
%   9. Re-reference to common average
%   10. Epoch -200 to 1500 ms relative to stimulus onset
%   11. Baseline correction (-200 to 0 ms)
%   12. Amplitude-based artifact rejection (+-100 uV)
%
% USAGE:
%   eeg_preprocessing_pipeline('S01', 'raw/sub-S01_task-nback_eeg.vhdr', 'preprocessed/')
%
% REQUIREMENTS:
%   - EEGLAB 2024.0
%   - ICLabel plugin
%   - BVA-IO plugin (for BrainVision file loading)
%
% =========================================================================

if nargin < 3
    output_dir = 'preprocessed';
end
if ~exist(output_dir, 'dir'), mkdir(output_dir); end

% Initialize EEGLAB
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');

% Log file
log_file = fullfile(output_dir, sprintf('sub-%s_preprocessing.log', subject_id));
log_fid = fopen(log_file, 'w');
log_msg = @(varargin) fprintf(log_fid, [datestr(now) ' | ' sprintf(varargin{:}) '\n']);

log_msg('=== Preprocessing started for %s ===', subject_id);
log_msg('Raw file: %s', raw_eeg_path);

%% ==================== STEP 1: LOAD RAW DATA ====================
log_msg('Step 1: Loading raw BrainVision data');
EEG = pop_loadbv(fileparts(raw_eeg_path), [subject_id '_task-nback_eeg.vhdr']);
EEG = eeg_checkset(EEG);
log_msg('  Loaded: %d channels, %d samples, %.2f Hz', ...
    EEG.nbchan, EEG.pnts, EEG.srate);

% Load channel locations
EEG = pop_chanedit(EEG, 'lookup', ...
    'standard-10-5-cap385.elp');  % Or path to your montage file
log_msg('  Channel locations assigned');

%% ==================== STEP 2: BANDPASS FILTER ====================
log_msg('Step 2: Bandpass filter 0.1-45 Hz (FIR, zero-phase)');
EEG = pop_eegfiltnew(EEG, 'locutoff', 0.1, 'hicutoff', 45);
log_msg('  Filter applied');

%% ==================== STEP 3: DOWNSAMPLE ====================
log_msg('Step 3: Downsample to 250 Hz');
EEG = pop_resample(EEG, 250);
log_msg('  Downsampled: now %.2f Hz, %d samples', EEG.srate, EEG.pnts);

%% ==================== STEP 4: BAD CHANNEL DETECTION ====================
log_msg('Step 4: Bad channel detection (SD > 3 x global mean)');
ch_sd = std(EEG.data, 0, 2);
global_mean_sd = mean(ch_sd);
bad_idx = find(ch_sd > 3 * global_mean_sd);
bad_labels = {EEG.chanlocs(bad_idx).labels};
log_msg('  Detected %d bad channels: %s', length(bad_idx), strjoin(bad_labels, ', '));

if ~isempty(bad_idx)
    EEG = pop_interp(EEG, bad_idx, 'spherical');
    log_msg('  Bad channels repaired via spherical spline interpolation');
end

%% ==================== STEP 5: ICA DECOMPOSITION ====================
log_msg('Step 5: ICA decomposition (Infomax)');
n_components_target = EEG.nbchan - length(bad_idx);
EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, ...
    'pca', n_components_target);
log_msg('  ICA complete: %d components estimated', size(EEG.icaweights, 1));

%% ==================== STEP 6: ICLABEL CLASSIFICATION ====================
log_msg('Step 6: ICLabel automatic classification (threshold 0.85)');
EEG = iclabel(EEG);

% Classify components: [Brain, Muscle, Eye, Heart, LineNoise, ChannelNoise, Other]
classifications = EEG.etc.ic_classification.ICLabel.classifications;
eye_idx = find(classifications(:, 3) > 0.85);
muscle_idx = find(classifications(:, 2) > 0.85);
line_idx = find(classifications(:, 5) > 0.85);
channel_idx = find(classifications(:, 6) > 0.85);

artifact_comps = unique([eye_idx; muscle_idx; line_idx; channel_idx]);
log_msg('  Eye-movement/blink components: %d', length(eye_idx));
log_msg('  Muscle components: %d', length(muscle_idx));
log_msg('  Line noise components: %d', length(line_idx));
log_msg('  Channel noise components: %d', length(channel_idx));
log_msg('  Total artifact components to remove: %d', length(artifact_comps));

%% ==================== STEP 7: MANUAL VERIFICATION ====================
log_msg('Step 7: Manual verification stage');
log_msg('  Components flagged for review: %s', mat2str(artifact_comps'));
% Note: in actual workflow, experimenter inspects components visually here
% before proceeding with removal

%% ==================== STEP 8: REMOVE COMPONENTS ====================
log_msg('Step 8: Remove artifact components and back-project');
EEG = pop_subcomp(EEG, artifact_comps, 0);
log_msg('  Components removed; data back-projected');

%% ==================== STEP 9: RE-REFERENCE ====================
log_msg('Step 9: Re-reference to common average');
EEG = pop_reref(EEG, []);  % Empty = common average

%% ==================== STEP 10-11: EPOCH AND BASELINE ====================
log_msg('Step 10: Epoching -200 to 1500 ms relative to stimulus onset');
% Stimulus markers: trigger codes 11, 12, 21, 22, 31, 32
stim_markers = {'S 11', 'S 12', 'S 21', 'S 22', 'S 31', 'S 32'};
EEG = pop_epoch(EEG, stim_markers, [-0.200 1.500], 'epochinfo', 'yes');
log_msg('  Epochs extracted: %d epochs', EEG.trials);

log_msg('Step 11: Baseline correction (-200 to 0 ms)');
EEG = pop_rmbase(EEG, [-200 0]);

%% ==================== STEP 12: AMPLITUDE REJECTION ====================
log_msg('Step 12: Amplitude-based artifact rejection (+-100 uV)');
EEG = pop_eegthresh(EEG, 1, 1:EEG.nbchan, -100, 100, ...
    EEG.xmin, EEG.xmax, 0, 0);
rej_idx = find(EEG.reject.rejthresh);
log_msg('  Trials flagged for rejection: %d (%.1f%%)', ...
    length(rej_idx), 100*length(rej_idx)/EEG.trials);

EEG = pop_rejepoch(EEG, rej_idx, 0);
log_msg('  Final epoch count: %d', EEG.trials);

%% ==================== VALIDATE 70% THRESHOLD ====================
total_original = 720;  % 3 conditions * 4 blocks * 60 trials
retention_pct = (EEG.trials / total_original) * 100;
log_msg('  Retention rate: %.1f%% (threshold: 70%%)', retention_pct);

if retention_pct < 70
    log_msg('  *** WARNING: Below 70%% threshold - exclude participant ***');
    warning('Participant %s does not meet 70%% trial retention threshold', subject_id);
end

%% ==================== SAVE PREPROCESSED DATA ====================
output_file = fullfile(output_dir, sprintf('sub-%s_task-nback_preproc.set', subject_id));
EEG = pop_saveset(EEG, 'filename', output_file);
log_msg('Preprocessed data saved: %s', output_file);

%% ==================== SUMMARY STATISTICS ====================
log_msg('');
log_msg('=== Preprocessing Summary ===');
log_msg('Bad channels interpolated: %d', length(bad_idx));
log_msg('ICA components removed: %d', length(artifact_comps));
log_msg('Trials rejected by amplitude threshold: %d', length(rej_idx));
log_msg('Final trial count: %d / %d (%.1f%%)', EEG.trials, total_original, retention_pct);
log_msg('=== Preprocessing complete ===');

fclose(log_fid);
fprintf('Preprocessing complete. Log: %s\n', log_file);

end
