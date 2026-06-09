function metrics = compute_graph_metrics_bct(wpli_mat, prop_threshold)
% COMPUTE_GRAPH_METRICS_BCT  Graph-theoretic topology metrics per CR36 Section 3.4.2.
%
%   metrics = COMPUTE_GRAPH_METRICS_BCT(WPLI_MAT, PROP_THRESHOLD) computes
%   the five core graph-theoretic metrics described in the paper:
%     C       - Clustering coefficient        (Eq. 2)
%     L       - Characteristic path length    (Eq. 3)
%     Q       - Louvain community modularity  (Eq. 4)
%     E_glob  - Global efficiency             (Eq. 5)
%     sigma   - Small-world index             (Eq. 6)
%
%   The wPLI connectivity matrix is binarised by retaining the top-X% of
%   strongest connections (default proportional threshold = 20%).
%
%   The small-world index requires 100 random reference networks generated
%   by the Maslov-Sneppen degree-preserving randomization algorithm with
%   2|E|N rewiring iterations to ensure adequate randomization.
%
%   Inputs:
%     WPLI_MAT       - 64 × 64 symmetric wPLI connectivity matrix
%     PROP_THRESHOLD - proportional threshold (0.20 retains top 20%)
%
%   Output:
%     metrics - struct with fields C, L, Q, E_glob, sigma
%
%   Requires: Brain Connectivity Toolbox (Rubinov & Sporns 2010)

if nargin < 2
    prop_threshold = 0.20;
end

n_ch = size(wpli_mat, 1);

% -------------------------------------------------------------------------
% Binarise via proportional threshold (BCT function)
% -------------------------------------------------------------------------
W_thresh = threshold_proportional(wpli_mat, prop_threshold);
W_bin = double(W_thresh > 0);
W_bin(1:n_ch+1:end) = 0;  % zero diagonal

% -------------------------------------------------------------------------
% C - Clustering coefficient (Eq. 2)
% -------------------------------------------------------------------------
C_nodal = clustering_coef_bu(W_bin);
metrics.C = mean(C_nodal);

% -------------------------------------------------------------------------
% L - Characteristic path length (Eq. 3)
% -------------------------------------------------------------------------
D = distance_bin(W_bin);
% Exclude infinities (disconnected node pairs)
D_valid = D(~isinf(D) & D > 0);
metrics.L = mean(D_valid);

% -------------------------------------------------------------------------
% Q - Modularity via Louvain (Eq. 4)
% -------------------------------------------------------------------------
[Ci, Q] = community_louvain(W_bin);
metrics.Q = Q;
metrics.communities = Ci;

% -------------------------------------------------------------------------
% E_glob - Global efficiency (Eq. 5)
% -------------------------------------------------------------------------
metrics.E_glob = efficiency_bin(W_bin);

% -------------------------------------------------------------------------
% sigma - Small-world index (Eq. 6)
% Generate 100 random reference networks via Maslov-Sneppen rewiring
% -------------------------------------------------------------------------
n_rand = 100;
n_edges = nnz(W_bin) / 2;
n_iter = 2 * n_edges * n_ch;  % 2|E|N iterations as in paper

C_rand_list = zeros(n_rand, 1);
L_rand_list = zeros(n_rand, 1);
for r = 1:n_rand
    W_rand = randmio_und_connected(W_bin, n_iter / nnz(W_bin));
    C_rand_list(r) = mean(clustering_coef_bu(W_rand));
    D_rand = distance_bin(W_rand);
    D_rand_valid = D_rand(~isinf(D_rand) & D_rand > 0);
    L_rand_list(r) = mean(D_rand_valid);
end
C_rand_mean = mean(C_rand_list);
L_rand_mean = mean(L_rand_list);

metrics.sigma = (metrics.C / C_rand_mean) / (metrics.L / L_rand_mean);
metrics.C_rand = C_rand_mean;
metrics.L_rand = L_rand_mean;
metrics.sigma_se = std(...
    (C_rand_list ./ C_rand_mean) ./ (L_rand_list ./ L_rand_mean)) / sqrt(n_rand);

end
