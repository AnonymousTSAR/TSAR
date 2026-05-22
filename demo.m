clc; clear; close all;
addpath(genpath(cd));

rng(0);

%% Configuration
n1 = 50; n2 = 50; n3 = 50;  % Tensor dimensions
r = n1/10;                  % Rank of the low-rank component (CP Rank)

rhos = 0.1;                 % Sparsity ratio
m = 2;                      % Sparsity magnitude
k = round(rhos*(n1*n2*n3)); % Sparsity constraint (number of sparse elements)
SNR = 10;                   % Noise level

gamma = 0.1;                % Energy threshold
tau = 0.2;                  % Stability tolerance


%% 1. Generate Low-Rank Tensor (L)
A=randn(n1,r); B=randn(n2,r); C=randn(n3,r);
L_true = full(ktensor({A,B,C}));
L_true = L_true / max(abs(L_true(:)));  % normalize
L_true = tensor(L_true);


%% 2. Generate Sparse Tensor (S)
q=n1*n2*n3; ind=randsample(q,k);
S_true = zeros(n1,n2,n3);
S_true(ind) = (2*m)*rand(length(ind),1) - (1*m);
S_true = tensor(S_true);


%% 3. Add Noise Tensor (N)
sigma2 = var(L_true(:))*(1/(10^(SNR/10)));
N_noise = sqrt(sigma2) * randn([n1, n2, n3]);
N_noise = tensor(N_noise);


%% 4. Observation (X)
X = L_true + S_true + N_noise;

r0 = max(size(X));


%% 5. Run TSAR
t_start = tic;
[L_hat, S_hat, r_out] = tsar(X, k, r0, gamma, tau);
t_end = toc(t_start);

[re_L, re_S, f1] = evaluate(L_true, S_true, L_hat, S_hat);

fprintf('Result: RE_L = %.4e, RE_S = %.4e, Est. Rank = %d, F1 = %.4f, Time = %.4f s\n', ...
            re_L, re_S, r_out, f1, t_end);


function [re_L, re_S, f1] = evaluate(L_gt, S_gt, L_hat, S_hat)
    % Relative Error (Frobenius Norm)
    re_L = norm(L_gt(:) - L_hat(:), 'fro') / norm(L_gt(:), 'fro');
    re_S = norm(S_gt(:) - S_hat(:), 'fro') / norm(S_gt(:), 'fro');

    % Support F1 score
    support_true = find(S_gt.data ~= 0);
    support_hat  = find(abs(S_hat.data) > 1e-12);
    
    correct_indices = intersect(support_true, support_hat);
    num_correct = length(correct_indices);
    
    recall = num_correct / length(support_true);
    precision = num_correct / length(support_hat);
    f1 = 2 * (precision * recall) / (precision + recall);
end
