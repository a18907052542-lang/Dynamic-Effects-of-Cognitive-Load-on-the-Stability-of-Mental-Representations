function wpli_subj = compute_wpli_sliding_window(sid, data_clean, params)
% COMPUTE_WPLI_SLIDING_WINDOW  Time-varying weighted phase lag index per CR36 paper Section 3.4.1.
%
%   wpli_subj = COMPUTE_WPLI_SLIDING_WINDOW(SID, DATA_CLEAN, PARAMS) computes
%   the time-varying wPLI connectivity matrices for participant SID across
%   the theta and alpha frequency bands using a sliding-window multitaper
%   approach.
%
%   Following Eq. (1) in the paper:
%     wPLI_ij(t,f) = | E_W(t)[|Im(S_ij(τ,f))| × sgn(Im(S_ij(τ,f)))] | /
%                    E_W(t)[|Im(S_ij(τ,f))|]
%
%   Sliding-window parameters:
%     theta (4-8 Hz): window = 1000 ms, step = 50 ms  (4-8 cycles per window)
%     alpha (8-13 Hz): window = 600 ms,  step = 50 ms  (4.8-7.8 cycles)
%
%   Cross-spectral density is computed via multitaper using DPSS (Slepian)
%   tapers with time-bandwidth product TW = 2 (3 usable tapers) and a
%   ±2 Hz half-bandwidth parameter.
%
%   Inputs:
%     SID         - participant ID string
%     DATA_CLEAN  - directory with preprocessed .set files
%     PARAMS      - struct with PARAMS.theta and PARAMS.alpha each having:
%                     .band     [low_hz, high_hz]
%                     .win_ms   window length in ms
%                     .step_ms  step size in ms
%
%   Output:
%     wpli_subj   - 4-D array (2 bands × 3 conditions × 64 channels × 64 channels)
%                   Each [b, c, i, j] entry holds the time-averaged wPLI value
%                   between channels i and j in band b for condition c.

EEG = pop_loadset('filename', [sid '_clean.set'], 'filepath', data_clean);

% Sampling rate (already 250 Hz post-resample)
fs = EEG.srate;
n_ch = EEG.nbchan;
n_cond = 3;
n_bands = 2;

bands = {params.theta, params.alpha};

wpli_subj = zeros(n_bands, n_cond, n_ch, n_ch);

% Condition assignment from event markers
cond_codes = {'S  1', 'S  2', 'S  3'};

for b = 1:n_bands
    band = bands{b};
    win_samples = round(band.win_ms * fs / 1000);
    step_samples = round(band.step_ms * fs / 1000);
    fprintf('  Band %d: %.1f-%.1f Hz, window=%dms (%d samples), step=%dms\n', ...
            b, band.band(1), band.band(2), band.win_ms, win_samples, band.step_ms);
    
    for c = 1:n_cond
        % Identify trials for this condition
        trial_idx = [];
        for t = 1:EEG.trials
            for ev = EEG.epoch(t).event
                if strcmp(EEG.epoch(t).eventtype(ev), cond_codes{c})
                    trial_idx(end+1) = t;
                    break;
                end
            end
        end
        
        if isempty(trial_idx)
            continue;
        end
        
        % Cross-spectral density per trial via multitaper
        % Time axis: 0 to 1500 ms (after stimulus onset)
        post_stim_start = find(EEG.times >= 0, 1);
        post_stim_end = find(EEG.times >= 1500, 1);
        n_samples_post = post_stim_end - post_stim_start + 1;
        
        % Number of sliding windows
        n_windows = floor((n_samples_post - win_samples) / step_samples) + 1;
        
        % Pre-allocate wPLI accumulator for this condition × band
        wpli_accum = zeros(n_ch, n_ch);
        
        for w_idx = 1:n_windows
            w_start = post_stim_start + (w_idx - 1) * step_samples;
            w_end = w_start + win_samples - 1;
            
            % wPLI per channel pair via multitaper cross-spectral density
            wpli_win = compute_multitaper_wpli(EEG.data(:, w_start:w_end, trial_idx), ...
                                                 fs, band.band, 2);  % TW=2
            wpli_accum = wpli_accum + wpli_win / n_windows;
        end
        
        wpli_subj(b, c, :, :) = wpli_accum;
    end
end

end


function wpli_mat = compute_multitaper_wpli(data, fs, band, tw)
% Multitaper cross-spectral wPLI for one time window
%
% data: [n_ch × n_samples × n_trials]
% fs: sampling rate
% band: [low_hz, high_hz]
% tw: time-bandwidth product (DPSS)
%
% Returns: [n_ch × n_ch] wPLI matrix

[n_ch, n_samples, n_trials] = size(data);
n_tapers = 2 * tw - 1;

% DPSS tapers
[tapers, ~] = dpss(n_samples, tw, n_tapers);

% Frequency vector
nfft = 2^nextpow2(n_samples);
freqs = (0:nfft-1) * fs / nfft;
band_mask = freqs >= band(1) & freqs <= band(2);

% Initialise accumulators
imag_signed_sum = zeros(n_ch, n_ch);
imag_abs_sum = zeros(n_ch, n_ch);

for trial = 1:n_trials
    for tap = 1:n_tapers
        % Apply taper to each channel
        tapered = data(:, :, trial) .* tapers(:, tap)';
        % FFT
        Fx = fft(tapered, nfft, 2);
        % Cross-spectrum at each frequency
        for f_idx = find(band_mask)
            X = Fx(:, f_idx);
            % Cross-spectrum: S_ij = X_i * conj(X_j)
            S = X * X';
            imag_S = imag(S);
            imag_signed_sum = imag_signed_sum + sign(imag_S) .* abs(imag_S);
            imag_abs_sum = imag_abs_sum + abs(imag_S);
        end
    end
end

% wPLI formula
wpli_mat = abs(imag_signed_sum) ./ (imag_abs_sum + eps);
% Zero diagonal
wpli_mat(1:n_ch+1:end) = 0;
end
