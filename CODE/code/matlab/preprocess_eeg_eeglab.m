function preprocess_eeg_eeglab(sid, data_raw, data_clean)
% PREPROCESS_EEG_EEGLAB  EEG preprocessing pipeline per CR36 paper Section 3.3.
%
%   preprocess_eeg_eeglab(SID, DATA_RAW, DATA_CLEAN) preprocesses the EEG
%   data for participant SID following the paper's 12-step EEGLAB pipeline:
%     1. Load raw BrainVision data (.vhdr/.vmrk/.eeg)
%     2. Channel locations (extended 10-20 system, 64 channels)
%     3. 0.1-45 Hz FIR bandpass filter
%     4. Downsample to 250 Hz
%     5. Bad channel detection (SD > 3 × global mean) + spherical spline interp
%     6. ICA decomposition (Infomax algorithm)
%     7. ICLabel automatic component labeling (eye, blink)
%     8. Component rejection (manual verification afterward in interactive mode)
%     9. Re-reference to common average
%    10. Epoch extraction (-200 to +1500 ms around stimulus onset)
%    11. Baseline correction using -200 to 0 ms pre-stimulus window
%    12. Amplitude-based artifact rejection (±100 µV)
%
%   Inputs:
%     SID        - participant ID string ('S01', 'S02', ...)
%     DATA_RAW   - directory containing raw BrainVision files
%     DATA_CLEAN - output directory for preprocessed .set files
%
%   Output (written to DATA_CLEAN):
%     {sid}_clean.set / .fdt  - preprocessed EEGLAB dataset
%
%   Requirements: EEGLAB 2024.0, ICLabel plugin, firfilt plugin.

% Initialise EEGLAB
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');

% ---------------------------------------------------------------
% Step 1: Load raw BrainVision data
% ---------------------------------------------------------------
raw_file = fullfile(data_raw, [sid '.vhdr']);
if ~exist(raw_file, 'file')
    error('Raw file not found: %s', raw_file);
end
EEG = pop_loadbv(data_raw, [sid '.vhdr']);

% ---------------------------------------------------------------
% Step 2: Channel locations (extended 10-20, 64 channels)
% ---------------------------------------------------------------
EEG = pop_chanedit(EEG, 'lookup', ...
    fullfile(fileparts(which('eeglab')), ...
             'plugins','dipfit','standard_BESA','standard-10-5-cap385.elp'));

% ---------------------------------------------------------------
% Step 3: Bandpass filter 0.1-45 Hz (FIR)
% ---------------------------------------------------------------
EEG = pop_eegfiltnew(EEG, 'locutoff', 0.1, 'hicutoff', 45);

% ---------------------------------------------------------------
% Step 4: Downsample to 250 Hz
% ---------------------------------------------------------------
EEG = pop_resample(EEG, 250);

% ---------------------------------------------------------------
% Step 5: Bad channel detection (SD > 3 × global mean) + interpolation
% ---------------------------------------------------------------
ch_sd = std(EEG.data, 0, 2);          % per-channel SD
global_mean_sd = mean(ch_sd);
bad_ch_idx = find(ch_sd > 3 * global_mean_sd);
EEG.bad_channels = {EEG.chanlocs(bad_ch_idx).labels};
fprintf('  %s: %d bad channels detected\n', sid, numel(bad_ch_idx));
if ~isempty(bad_ch_idx)
    EEG = pop_interp(EEG, bad_ch_idx, 'spherical');
end

% ---------------------------------------------------------------
% Step 6: ICA decomposition (Infomax)
% ---------------------------------------------------------------
EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'rndreset', 'yes');

% ---------------------------------------------------------------
% Step 7: ICLabel automatic labeling
% ---------------------------------------------------------------
EEG = iclabel(EEG);

% ---------------------------------------------------------------
% Step 8: Reject components classified as Eye Movement / Eye Blink
% ---------------------------------------------------------------
ic_labels = EEG.etc.ic_classification.ICLabel.classifications;
% ICLabel column ordering: Brain, Muscle, Eye, Heart, Line Noise, Channel Noise, Other
eye_idx = find(ic_labels(:, 3) > 0.80);
EEG.removed_ics = eye_idx;
fprintf('  %s: %d eye-related ICs removed\n', sid, numel(eye_idx));
if ~isempty(eye_idx)
    EEG = pop_subcomp(EEG, eye_idx, 0);
end

% ---------------------------------------------------------------
% Step 9: Re-reference to common average
% ---------------------------------------------------------------
EEG = pop_reref(EEG, []);

% ---------------------------------------------------------------
% Step 10: Epoch extraction (-200 to +1500 ms around stimulus onset)
% Markers are assumed to mark stimulus onset (event type 'S 1', 'S 2', 'S 3'
% for 1-back, 2-back, 3-back conditions respectively)
% ---------------------------------------------------------------
EEG = pop_epoch(EEG, {'S  1', 'S  2', 'S  3'}, [-0.2 1.5], 'newname', [sid '_epoched']);

% ---------------------------------------------------------------
% Step 11: Baseline correction (-200 to 0 ms)
% ---------------------------------------------------------------
EEG = pop_rmbase(EEG, [-200 0]);

% ---------------------------------------------------------------
% Step 12: Amplitude-based artifact rejection (±100 µV)
% ---------------------------------------------------------------
EEG = pop_eegthresh(EEG, 1, 1:EEG.nbchan, -100, 100, -0.2, 1.5, 0, 1);

% ---------------------------------------------------------------
% Save preprocessed data
% ---------------------------------------------------------------
out_file = fullfile(data_clean, [sid '_clean.set']);
EEG = pop_saveset(EEG, 'filename', [sid '_clean.set'], 'filepath', data_clean);
fprintf('  %s: saved %d trials to %s\n', sid, EEG.trials, out_file);
end
