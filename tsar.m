function [L, S, r_final] = tsar(X, k, r0, gamma, tau, opts)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% TSAR (Tensor Spectral Analysis & Recovery)
%
% Inputs:
%   X        : observed tensor
%   k        : sparsity constraint
%   r0       : initial CP rank
%   gamma    : energy threshold
%   tau      : stability tolerance
%   opts     : (optional) struct
%
% Outputs:
%   L, S     : low-rank and sparse tensors
%   r_final  : final rank estimate
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    if nargin < 7 || isempty(opts), opts = struct(); end
    if ~isfield(opts, 'verbose'),    opts.verbose = true; end
    if ~isfield(opts, 'tol'),    opts.tol = 1e-4; end
    if ~isfield(opts, 'max_iter'),    opts.max_iter = 200; end
    if ~isfield(opts, 'als_sweeps'), opts.als_sweeps = 1; end
    if ~isfield(opts, 'warm_start'), opts.warm_start = true; end
    if ~isfield(opts,'rankdrop_als_iters'), opts.rankdrop_als_iters = 3; end
    if ~isfield(opts,'rankdrop_init'),      opts.rankdrop_init = 'trunc'; end
    if ~isfield(opts,'max_rankdrop_decline'), opts.max_rankdrop_decline = 2; end

    if ~isa(X, 'tensor')
        X = tensor(X);
    end

    sz = size(X);
    L = tensor(zeros(sz)); S = tensor(zeros(sz)); r = r0;

    P_prev = cp_als(X, r, 'printitn', 0, 'maxiters', opts.rankdrop_als_iters);

    rankdrop_declined_streak = 0;
    rankdrop_locked = false;

    if opts.verbose
        fprintf('%-5s | %-12s | %-6s\n', 'Iter', 'RelRes', 'Rank');
        fprintf('%s\n', repmat('-', 1, 32));
    end

    for t = 1:opts.max_iter
        L_prev = L;
        S_prev = S;

        X_minus_S = X - S;

        use_init = opts.warm_start && ~isempty(P_prev) && (size(P_prev.U{1}, 2) == r);
        if use_init
            P = cp_als(X_minus_S, r, 'printitn', 0, 'maxiters', opts.als_sweeps, 'init', P_prev.U);
        else
            P = cp_als(X_minus_S, r, 'printitn', 0, 'maxiters', opts.als_sweeps, 'init', 'random');
        end

        L = full(P);
        if ~isa(L, 'tensor')
            L = tensor(L);
        end

        S = hard_threshold(X - L, k);

        rel_chgL = norm(L - L_prev) / max(norm(L_prev), eps);
        rel_chgS = norm(S - S_prev) / max(norm(S_prev), eps);
        rel_chg  = max(rel_chgL, rel_chgS);

        if rel_chg <= opts.tol
            if opts.verbose
                fprintf('Converged by change_tol at iter %d (RelChg = %.3e <= %.3e)\n', ...
                        t, rel_chg, opts.tol);
            end
            break;
        end

        res = norm(X - L - S);

        if ~rankdrop_locked
            r_new = estimate_rnew(P.U, gamma);

            if r_new < r
                [P2, L2, S2, res2] = rankdrop_refit(X, S, P, r_new, k, opts);

                accept = (res2 <= (1 + tau) * res);
                if accept
                    P = P2; L = L2; S = S2;
                    r = r_new; res = res2;
                    rankdrop_declined_streak = 0;
                else
                    rankdrop_declined_streak = rankdrop_declined_streak + 1;
                    if rankdrop_declined_streak >= opts.max_rankdrop_decline
                        rankdrop_locked = true;
                    end
                end
            else
                rankdrop_declined_streak = 0;
            end
        end

        P_prev = P;

        if opts.verbose
            fprintf('%-5d | %-12.4e | %-6d\n', t, res / max(norm(X), eps), r);
        end
    end

    r_final = r;
end


function r_new = estimate_rnew(U, gamma)
    N = numel(U);
    r_candidates = zeros(1, N);

    for n = 1:N
        A = U{n};
        s = svd(A, 'econ');
        s2 = s.^2;
        total = sum(s2);

        if total <= 0
            r_candidates(n) = 1;
            continue;
        end

        r_n = numel(s);
        prefix = cumsum(s2);
        for rr = 1:numel(s)
            tail = total - prefix(rr);
            if (tail / total) <= gamma
                r_n = rr;
                break;
            end
        end
        r_candidates(n) = r_n;
    end

    r_new = max(r_candidates);
end


function S_ht = hard_threshold(T, k)
    if k <= 0
        S_ht = tensor(zeros(size(T)));
        return;
    end

    data = T.data;
    P = numel(data);

    if k >= P
        S_ht = T;
        return;
    end

    abs_data = abs(data(:));
    [~, idx] = sort(abs_data, 'descend');
    keep = idx(1:k);

    S_data = zeros(size(data));
    S_data(keep) = data(keep);

    S_ht = tensor(S_data);
end


function [P2, L2, S2, res2] = rankdrop_refit(X, S_curr, P, r_new, k, opts)
    X_minus_S = X - S_curr;

    init_mode = lower(opts.rankdrop_init);
    switch init_mode
        case 'trunc'
            U0 = P.U;
            for n = 1:numel(U0)
                U0{n} = U0{n}(:, 1:r_new);
            end
            P2 = cp_als(X_minus_S, r_new, 'printitn', 0, ...
                        'maxiters', opts.rankdrop_als_iters, 'init', U0);
        case 'random'
            P2 = cp_als(X_minus_S, r_new, 'printitn', 0, ...
                        'maxiters', opts.rankdrop_als_iters, 'init', 'random');
        otherwise
            error('opts.rankdrop_init must be ''trunc'' or ''random''.');
    end

    L2 = tensor(full(P2));
    S2 = hard_threshold(X - L2, k);
    res2 = norm(X - L2 - S2);
end
