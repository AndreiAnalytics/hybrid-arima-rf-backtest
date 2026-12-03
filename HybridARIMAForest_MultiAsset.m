function Results = HybridARIMAForest_MultiAsset(baseDir, trainWindowD, testWindowD, ...
                                                  trainWindowW, testWindowW, K_feat, ...
                                                  topN, plotparam, nTreesGrid, ...
                                                  minLeafGrid, K_cv, rebalancePeriod, universeTag)
%% HybridARIMAForest_MultiAsset  -  Multi-Asset ARIMA + Random Forest Walk-Forward Pipeline
%
% SYNTAX
%   Results = HybridARIMAForest_MultiAsset(baseDir, trainWindowD, testWindowD, ...
%                 trainWindowW, testWindowW, K_feat, topN, plotparam, ...
%                 nTreesGrid, minLeafGrid, K_cv, rebalancePeriod, universeTag)
%
% DESCRIPTION
%   Rolling walk-forward hybrid pipeline. Universes are selected via universeTag;
%   see RunFullAnalysis.m for the locked parameter sets per universe.
%
%   Per asset, per block:
%     Step A - Feature Selection & Hyperparameter Tuning
%       1. ARIMA(p,0,q) grid search (AIC minimisation) on training returns.
%          d is fixed at 0 - equity returns are I(0); d=1 always loses AIC.
%          Grid returns the fitted winner directly (no double estimate call).
%       2. Extract in-sample ARIMA innovations: innovation_t = return_t - ARIMA_fit_t
%       3. Spearman rank-correlation feature screening: rank all 30/33 technical
%          indicators by |rho| against innovations, keep top K_feat.
%          Zero-variance guard (std < 1e-8) excludes DayOfWeek on weekly stocks.
%       4. RF regressor HP search (nTrees x MinLeafSize) via forward-chaining
%          blocked cross-validation, metric = hold-out Spearman IC (not MSE).
%
%     Step B - Fit & Forecast
%       1. Fit TreeBagger on top-K features vs training innovations.
%       2. Test window: rolling one-step-ahead ARIMA forecast + RF residual.
%          ExpRet = ARIMA_1step + RF_residual
%       3. Append {Date, Ticker, ExpRet, ActRet} to master predictions table.
%
%   Portfolio Layer
%     Each date: rank stocks by ExpRet, hold top topN with rank-based weights.
%     weights = (topN:-1:1)' / sum(1:topN)  - max concentration 33% at topN=5.
%     Cash filter: sit out if all ExpRet <= 0.
%     Transaction costs applied on position changes.
%     Benchmark: equal-weight buy-and-hold over the same OOS window.
%
% ASSET UNIVERSE (defined in local_asset_list at the bottom of this file)
%   DAX_D   - 27 DAX daily stocks       (.mat, no Volume, 30 features)
%   SPMIB   - all SPMIB daily stocks    (.csv, with Volume, 33 features, auto-discovered)
%   DAX_W   - 27 DAX weekly stocks      (.mat, no Volume, 30 features)
%   SP500D  - 30 SP500 daily stocks     (.csv, with Volume, 33 features)
%   SP500W  - all SP500 weekly stocks   (.csv, with Volume, 33 features, auto-discovered)
%   DAX_SPMIB - legacy combined universe (kept for reference)
%
% INPUTS (all optional - safe defaults provided)
%   baseDir        : project root folder            (default: pwd)
%   trainWindowD   : training bars, daily           (default: 500)
%   testWindowD    : test bars, daily               (default: 100)
%   trainWindowW   : training bars, weekly          (default: 152)
%   testWindowW    : test bars, weekly              (default:  56)
%   K_feat         : features kept per block        (default:   5)
%   topN           : max long positions             (default:   5)
%   plotparam      : 1 = figures on, 0 = silent     (default:   1)
%   nTreesGrid     : RF nTrees search grid          (default: [50 100 200])
%   minLeafGrid    : RF MinLeafSize search grid     (default: [5 10 20 30])
%   K_cv           : CV folds for HP search         (default:   5)
%   rebalancePeriod: bars between rebalances        (default:   5)
%   universeTag    : universe selector string       (default: 'DAX_D')
%                    'DAX_D' | 'SPMIB' | 'DAX_W' | 'SP500D' | 'SP500W' | 'DAX_SPMIB'
%
% OUTPUTS
%   Results : struct with fields
%     .Assets(a)   - per-asset struct:
%         .Symbol        display name
%         .TF            'Daily' | 'Weekly'
%         .DirAcc        rank-weighted OOS directional accuracy (%)
%         .IC            Spearman IC over all OOS predictions
%         .ARIMA_params  [nBlocks x 3] best (p,d,q) per block
%         .RF_params     [nBlocks x 2] best (nTrees, MinLeafSize) per block
%         .FeatSelectLog [nBlocks x nFeat] binary - features selected per block
%         .FeatNames     {1 x nFeat} feature name strings
%         .Predictions   table: Date, Ticker, ExpRet, ActRet
%     .Portfolio   - aggregate struct:
%         .Dates              datetime vector (OOS trading dates)
%         .GrossPnL           cumulative gross return (fraction)
%         .NetPnL             cumulative net return   (fraction)
%         .Sharpe             annualised Sharpe, net (scaled by observed bars/year)
%         .BH_Sharpe          annualised Sharpe, equal-weight B&H
%         .DirAcc             rank-weighted portfolio directional accuracy (%)
%         .DailyNetRet        daily net return vector
%         .NetEquityCurve     cumulative net return vector  [nOOS+1 x 1]
%         .GrossEquityCurve   cumulative gross return vector
%         .BH_EquityCurve     cumulative B&H return vector
%     .UniverseTag  - the universeTag string used for this run
%
% TOOLBOXES REQUIRED
%   Statistics and Machine Learning Toolbox  (TreeBagger, corr, movstd, movmax)
%   Econometrics Toolbox                     (arima, estimate, infer, forecast)
%
% EXAMPLES
%   % Debug run - small windows, no plots
%   Results = HybridARIMAForest_MultiAsset(pwd, 252, 63, 100, 30, 5, 2, 0);
%
%   % Locked DAX daily config (use RunFullAnalysis for the full 5-universe run)
%   Results = HybridARIMAForest_MultiAsset(pwd, 500, 100, [], [], 5, 5, 0, ...
%       [50 100 200 300 400], [30 50 70 100 120], 5, 21, 'DAX_D');

    rng(4321);

    %% defaults
    if nargin < 1  || isempty(baseDir),      baseDir      = pwd;           end
    if nargin < 2  || isempty(trainWindowD), trainWindowD = 500;           end
    if nargin < 3  || isempty(testWindowD),  testWindowD  = 100;           end
    if nargin < 4  || isempty(trainWindowW), trainWindowW = 152;           end
    if nargin < 5  || isempty(testWindowW),  testWindowW  =  56;           end
    if nargin < 6  || isempty(K_feat),       K_feat       =   5;           end
    if nargin < 7  || isempty(topN),         topN         =   5;           end
    if nargin < 8  || isempty(plotparam),    plotparam    =   1;           end
    if nargin < 9  || isempty(nTreesGrid),   nTreesGrid   = [50 100 200];  end
    if nargin < 10 || isempty(minLeafGrid),    minLeafGrid    = [5 10 20 30]; end
    if nargin < 11 || isempty(K_cv),          K_cv           =   5;          end
    if nargin < 12 || isempty(rebalancePeriod), rebalancePeriod = 5;         end
    if nargin < 13 || isempty(universeTag),    universeTag    = 'DAX_D';    end

    commission = 0.001;       % 10 bp per side, charged on traded weight (turnover)
    spread_bps = 1;           % 1 bp per side
    PaE        = 1;           % 1-bar execution gap between train end and test start

    %% asset universe
    assetList = local_asset_list(baseDir, universeTag);
    nAssets   = numel(assetList);

    %% master predictions table
    allPreds = table('Size', [0 4], ...
        'VariableTypes', {'datetime','cellstr','double','double'}, ...
        'VariableNames', {'Date','Ticker','ExpRet','ActRet'});

    Results.Assets = struct([]);

    %% Phase 1: per-asset walk-forward
    for a = 1:nAssets
        dataType = assetList{a}{1};
        folder   = assetList{a}{2};
        fname    = assetList{a}{3};
        ticker   = assetList{a}{4};

        %% detect timeframe from filename
        if contains(lower(fname), 'weekly')
            TF             = 'Weekly';
            annualizeScale = sqrt(52);
            trainWindow    = trainWindowW;
            testWindow     = testWindowW;
        else
            TF             = 'Daily';
            annualizeScale = sqrt(252);
            trainWindow    = trainWindowD;
            testWindow     = testWindowD;
        end

        fprintf('\n======================================================\n');
        fprintf(' Asset %d/%d : %s  (%s)\n', a, nAssets, ticker, TF);
        fprintf('======================================================\n');

        %% load & basic checks
        T = local_load_data(dataType, folder, fname);
        minBars = trainWindow + PaE + testWindow + 150;
        if height(T) < minBars
            fprintf('  SKIP - only %d rows, need ~%d.\n', height(T), minBars);
            continue
        end

        %% daily returns & feature matrix
        Close = T.Close;
        ret_d = [NaN; diff(Close) ./ Close(1:end-1)];
        [X, featNames] = build_features(T, dataType, ret_d, annualizeScale);
        nFeat = size(X, 2);

        % Lag features by 1 bar: X[t] now contains indicators built from
        % prices through t-1, so no same-day Close leaks into the prediction.
        % ret_d[t] is predicted using information available at end of day t-1.
        X = [nan(1, nFeat); X(1:end-1, :)];

        %% Clean data: forward-fill isolated mid-series NaNs, drop leading window only
        %  The 100-bar SMA lookback + 1-bar lag creates ~101 leading NaN rows.
        %  Any isolated mid-series NaN (e.g. trading suspension, data anomaly)
        %  is forward-filled to preserve the equally-spaced time structure
        %  required by ARIMA lag estimation.
        firstValid = find(all(isfinite([X, ret_d]), 2), 1, 'first');
        if isempty(firstValid)
            fprintf('  SKIP - no finite rows found for %s.\n', ticker);
            continue
        end
        X_ff    = fillmissing(X(firstValid:end, :),  'previous');
        ret_ff  = fillmissing(ret_d(firstValid:end), 'previous');
        dates_c = T.Date(firstValid:end);

        % Drop any residual non-finite rows (should be zero on clean data)
        bad     = any(~isfinite([X_ff, ret_ff]), 2);
        X_c     = X_ff(~bad, :);
        ret_c   = ret_ff(~bad);
        dates_c = dates_c(~bad);
        nObs    = size(X_c, 1);

        %% build non-overlapping walk-forward blocks
        blocks = {};
        i0 = trainWindow;
        while (i0 + PaE + testWindow) <= nObs
            tr_idx = (i0 - trainWindow + 1) : i0;
            te_idx = (i0 + PaE + 1)         : (i0 + PaE + testWindow);
            blocks{end+1} = struct('tr', tr_idx, 'te', te_idx); %#ok<AGROW>
            i0 = i0 + testWindow;
        end
        nBlocks = numel(blocks);

        if nBlocks == 0
            fprintf('  SKIP - 0 walk-forward blocks possible.\n'); continue
        end
        fprintf('  Blocks: %d  |  train=%d  test=%d  PaE=%d  features=%d\n', ...
            nBlocks, trainWindow, testWindow, PaE, nFeat);

        %% per-block storage (cell arrays required by parfor)
        res_feat  = cell(nBlocks, 1);   % topIdx per block
        res_arima = nan(nBlocks, 3);    % [p, d, q] best per block
        res_rf    = nan(nBlocks, 2);    % [nTrees, MinLeafSize] best per block
        res_exp   = cell(nBlocks, 1);   % expected returns for test slice
        res_act   = cell(nBlocks, 1);   % actual returns for test slice
        res_te    = cell(nBlocks, 1);   % test indices

        %% Walk-Forward Loop (parallelised across blocks)
        parfor b = 1:nBlocks
            maxNumCompThreads(2);  % 2 BLAS threads x 6 workers = 12 total = logical CPU count
            rng(a * 1000 + b);     % deterministic seed per assetxblock
            tr     = blocks{b}.tr;
            te     = blocks{b}.te;
            ret_tr = ret_c(tr);
            ret_te = ret_c(te);
            X_tr   = X_c(tr, :);
            X_te   = X_c(te, :);

            %% Step A: feature selection and hyperparameter tuning (training data only)

            % 1. ARIMA grid search on training returns -> best (p,0,q) by AIC
            %    d=0 fixed: returns are stationary, differencing always loses on AIC
            %    Winner model returned directly - no second estimate() call needed
            [arima_fit, best_p, best_d, best_q] = local_arima_grid(ret_tr, 2, 2);

            % 2. Extract in-sample innovations from the fitted winner
            %    innovation_t = actual_return_t - ARIMA_conditional_mean_t
            innov_tr = local_arima_infer(arima_fit, ret_tr);

            % Rows valid for feature selection: no NaN in features or residuals
            vr = isfinite(innov_tr) & all(isfinite(X_tr), 2);
            if sum(vr) < 30
                fprintf('  Block %d/%d - too few valid rows (%d), skipping.\n', ...
                    b, nBlocks, sum(vr));
                res_feat{b} = [];
                continue
            end

            % 3. Spearman feature screening: rank features by |rho| vs innovations
            topIdx = local_spearman_select(X_tr(vr, :), innov_tr(vr), K_feat);

            % 4. RF regressor hyperparameter search - forward-chaining CV, Spearman IC metric
            [bestNT, bestML] = local_rf_hp_search( ...
                X_tr(vr, topIdx), innov_tr(vr), nTreesGrid, minLeafGrid, K_cv, PaE);

            fprintf('  Block %d/%d | ARIMA(%d,%d,%d) | nT=%3d ML=%2d | selected: %s\n', ...
                b, nBlocks, best_p, best_d, best_q, bestNT, bestML, ...
                strjoin(featNames(topIdx), ', '));

            %% Step B: fit and forecast

            % RF regressor trained on full valid training innovations
            rf_mdl = [];
            try
                rf_mdl = TreeBagger(bestNT, X_tr(vr, topIdx), innov_tr(vr), ...
                    'Method',       'regression', ...
                    'MinLeafSize',  bestML, ...
                    'MaxNumSplits', 30, ...
                    'OOBPrediction','off', ...
                    'NumPrint',     0);
            catch ME
                warning('HybridARIMAForest: RF fit failed block %d (%s): %s', ...
                    b, ticker, ME.message);
            end

            % Rolling one-step-ahead ARIMA forecast over the test window
            % At each step t the actual return is appended to the presample before
            % forecasting t+1, so no future information leaks into the forecast.
            arima_fore = local_arima_roll_forecast(arima_fit, ret_tr, ret_te);

            % RF residual forecast on test features (top-K subset only)
            rf_fore = zeros(numel(ret_te), 1);
            if ~isempty(rf_mdl)
                X_te_K   = X_te(:, topIdx);
                valid_te = all(isfinite(X_te_K), 2);
                if any(valid_te)
                    rf_fore(valid_te) = predict(rf_mdl, X_te_K(valid_te, :));
                end
            end

            % Store results for collection after parfor
            res_feat{b}  = topIdx;
            res_arima(b,:) = [best_p, best_d, best_q];
            res_rf(b,:)    = [bestNT, bestML];
            res_exp{b}   = arima_fore + rf_fore;
            res_act{b}   = ret_te;
            res_te{b}    = te;
        end  % parfor block loop

        %% Collect parfor results into contiguous arrays
        feat_log  = zeros(nBlocks, nFeat);
        arima_log = res_arima;
        rf_log    = res_rf;
        oos_exp   = nan(nObs, 1);
        oos_act   = nan(nObs, 1);
        for b = 1:nBlocks
            if isempty(res_feat{b}), continue, end
            feat_log(b, res_feat{b}) = 1;
            oos_exp(res_te{b}) = res_exp{b};
            oos_act(res_te{b}) = res_act{b};
        end

        %% Per-Asset OOS Collection
        valid_oos = isfinite(oos_exp) & isfinite(oos_act);
        if ~any(valid_oos)
            fprintf('  No valid OOS predictions - skipping %s.\n', ticker);
            continue
        end

        da    = mean(sign(oos_exp(valid_oos)) == sign(oos_act(valid_oos))) * 100;
        n_oos = sum(valid_oos);
        fprintf('  OOS points: %d  |  Directional Accuracy: %.2f%%\n', n_oos, da);

        asset_tbl = table( ...
            dates_c(valid_oos), ...
            repmat({ticker}, n_oos, 1), ...
            oos_exp(valid_oos), ...
            oos_act(valid_oos), ...
            'VariableNames', {'Date','Ticker','ExpRet','ActRet'});

        allPreds = [allPreds; asset_tbl]; %#ok<AGROW>

        Results.Assets(a).Symbol        = ticker;
        Results.Assets(a).TF            = TF;
        Results.Assets(a).DirAcc        = da;
        Results.Assets(a).IC            = corr(oos_exp(valid_oos), oos_act(valid_oos), 'type', 'Spearman');
        Results.Assets(a).ARIMA_params  = arima_log;
        Results.Assets(a).RF_params     = rf_log;
        Results.Assets(a).FeatSelectLog = feat_log;
        Results.Assets(a).FeatNames     = featNames;
        Results.Assets(a).Predictions   = asset_tbl;
    end  % asset loop

    if isempty(allPreds)
        warning('HybridARIMAForest: No OOS predictions - check data paths & window sizes.');
        Results.Portfolio = [];
        return
    end

    %% Phase 2: portfolio aggregation and backtest

    allPreds  = sortrows(allPreds, 'Date');
    uniqDates = unique(allPreds.Date);
    nDates    = numel(uniqDates);

    gross_ret    = nan(nDates, 1);
    net_ret      = nan(nDates, 1);
    bh_ret       = nan(nDates, 1);
    port_prev    = {};   % held tickers, ordered by ExpRet descending at last rebalance
    port_weights = [];   % rank weights set at last rebalance, aligned with port_prev
    n_cash       = 0;    % rebalance days spent in cash
    n_rebal      = 0;    % rebalancing events counter

    % Cash filter: only take positions when top stock has ExpRet > 0.
    % On non-rebalancing days the existing basket is always carried forward.
    cash_threshold = 0;

    for d = 1:nDates
        dt      = uniqDates(d);
        dayRows = allPreds(allPreds.Date == dt, :);
        if height(dayRows) == 0; continue; end

        is_rebal = (mod(d-1, rebalancePeriod) == 0);

        if is_rebal
            n_rebal = n_rebal + 1;

            %% Rank all stocks by ExpRet descending, keep top topN with positive signal
            [~, rankIdx] = sort(dayRows.ExpRet, 'descend');
            pos_mask     = dayRows.ExpRet > cash_threshold;

            %% Cash filter: go flat if no stock has a positive signal
            if ~any(pos_mask)
                n_cash = n_cash + 1;
                if ~isempty(port_prev)
                    % All positions exit at equal weight - cost = one round-trip unit
                    exit_cost = (commission + spread_bps/1e4);
                else
                    exit_cost = 0;
                end
                gross_ret(d) = 0;
                net_ret(d)   = -exit_cost;
                port_prev    = {};
                port_weights = [];
                bh_ret(d)    = mean(dayRows.ActRet, 'omitnan');
                continue
            end

            nHold    = min(sum(pos_mask), topN);
            new_held = dayRows.Ticker(rankIdx(1:nHold));   % ordered desc by ExpRet

            %% Rank weights: new_held(1) = highest ExpRet -> highest weight
            %  Weight vector is [nHold, nHold-1, ..., 1] / sum(1:nHold).
            r_weights    = (nHold:-1:1)';
            r_weights    = r_weights / sum(r_weights);

            %% Transaction costs = turnover x cost per unit of traded capital.
            %  Old and new weights are aligned over the union of tickers, so a pure
            %  re-ordering of the same names (weights change) is charged too.
            all_involved = union(new_held, port_prev);   % sorted union of tickers
            n_inv = numel(all_involved);
            old_w = zeros(n_inv, 1);
            new_w = zeros(n_inv, 1);
            if ~isempty(port_prev)
                [~, ia] = ismember(port_prev, all_involved);
                old_w(ia) = port_weights;
            end
            [~, ia_new] = ismember(new_held, all_involved);
            new_w(ia_new) = r_weights;
            turnover = sum(abs(new_w - old_w));   % ∈ [0, 2]: 0=unchanged, 2=full swap
            cost_d   = turnover * (commission + spread_bps/1e4);

            port_prev    = new_held;    % basket ordered by ExpRet descending
            port_weights = r_weights;   % rank weights aligned with port_prev

        else
            %% Non-rebalancing day: keep the basket and weights from the last rebalance
            %  (re-ranking here would be a free, uncharged rebalance).
            cost_d    = 0;
            new_held  = port_prev;
            nHold     = numel(new_held);
            r_weights = port_weights;   % weights frozen since last rebalance
        end

        %% Gross return: apply STORED rank weights to today's actual returns.
        %  A held stock absent from today's dayRows (cross-border holiday, end of
        %  OOS window, or weekly asset on a non-print day) earns 0% return.
        %  Capital stays IN that position - it does NOT teleport into other stocks.
        if isempty(new_held)
            gross_d = 0;
        else
            % Map held tickers -> today's ActRet, preserving new_held ordering
            % so r_weights(k) always refers to new_held(k).
            [found, loc] = ismember(new_held, dayRows.Ticker);
            held_act     = zeros(nHold, 1);   % default 0: position held, no move
            held_act(found) = dayRows.ActRet(loc(found));

            gross_d = sum(r_weights .* held_act);
            if isnan(gross_d), gross_d = 0; end
        end

        gross_ret(d) = gross_d;
        net_ret(d)   = gross_d - cost_d;

        %% Buy-and-hold benchmark: equal weight all stocks available that day
        bh_ret(d) = mean(dayRows.ActRet, 'omitnan');
    end

    %% Metrics
    valid_d = isfinite(net_ret);
    net_v   = net_ret(valid_d);
    gross_v = gross_ret(valid_d);
    bh_v    = bh_ret(valid_d);
    dates_v = uniqDates(valid_d);
    nValid  = numel(net_v);

    % Annualise by the observed bar frequency (~252 for daily, ~52 for weekly universes)
    ann_scale = sqrt(nValid / max(years(dates_v(end) - dates_v(1)), eps));

    shrp_net = mean(net_v)   / max(std(net_v),   eps) * ann_scale;
    shrp_bh  = mean(bh_v)    / max(std(bh_v),    eps) * ann_scale;

    cum_gross = [0; cumsum(gross_v)];
    cum_net   = [0; cumsum(net_v)];
    cum_bh    = [0; cumsum(bh_v)];

    % Portfolio directional accuracy: did the top-N basket predict correctly?
    pred_dir = nan(nDates, 1);
    act_dir  = nan(nDates, 1);
    for d = 1:nDates
        dt      = uniqDates(d);
        dayRows = allPreds(allPreds.Date == dt, :);
        if height(dayRows) == 0; continue; end
        [~, ri] = sort(dayRows.ExpRet, 'descend');
        nH      = min(topN, height(dayRows));
        w_dir = (nH:-1:1)' / sum(1:nH);   % same rank weights as live execution
        pred_dir(d) = sign(w_dir' * dayRows.ExpRet(ri(1:nH)));
        act_dir(d)  = sign(w_dir' * dayRows.ActRet(ri(1:nH)));
    end
    port_da = mean(pred_dir(valid_d) == act_dir(valid_d)) * 100;

    %% Print Results
    fprintf('\n');
    fprintf('=== HYBRID ARIMA + RF - PORTFOLIO RESULTS ===\n');

    fprintf('\n-- Per-Asset OOS Summary -----------------------------------\n');
    fprintf('  %-14s  %-7s  %6s  %7s  %10s  %7s\n', ...
        'Ticker', 'TF', 'Blocks', 'OOS pts', 'DirAcc(%)', 'IC');
    for a = 1:nAssets
        if numel(Results.Assets) >= a && ~isempty(Results.Assets(a).Symbol)
            nBlk = size(Results.Assets(a).ARIMA_params, 1);
            nOOS = height(Results.Assets(a).Predictions);
            pred_tbl = Results.Assets(a).Predictions;
            ic = corr(pred_tbl.ExpRet, pred_tbl.ActRet, 'type', 'Spearman');
            fprintf('  %-14s  %-7s  %6d  %7d  %9.2f%%  %+7.4f\n', ...
                Results.Assets(a).Symbol, Results.Assets(a).TF, ...
                nBlk, nOOS, Results.Assets(a).DirAcc, ic);
        end
    end

    fprintf('\n-- Per-Asset Model Selection (modal values across blocks) --\n');
    fprintf('  %-14s  %-12s  %7s  %8s\n', 'Ticker', 'ARIMA(p,d,q)', 'nTrees', 'MinLeaf');
    for a = 1:nAssets
        if numel(Results.Assets) >= a && ~isempty(Results.Assets(a).Symbol)
            ap = Results.Assets(a).ARIMA_params;
            rp = Results.Assets(a).RF_params;
            if ~isempty(ap)
                arima_str = sprintf('(%d,%d,%d)', mode(ap(:,1)), mode(ap(:,2)), mode(ap(:,3)));
            else
                arima_str = 'N/A';
            end
            if ~isempty(rp)
                rf_nt  = mode(rp(:,1));
                rf_ml  = mode(rp(:,2));
            else
                rf_nt = NaN; rf_ml = NaN;
            end
            fprintf('  %-14s  %-12s  %7d  %8d\n', ...
                Results.Assets(a).Symbol, arima_str, rf_nt, rf_ml);
        end
    end

    fprintf('\n-- Portfolio (all viable long, cap=%d, rebalance every %d days) --------\n', topN, rebalancePeriod);
    fprintf('  OOS trading dates      : %d\n',   nValid);
    fprintf('  Rebalancing events     : %d  (cash on %d = %.1f%%)\n', n_rebal, n_cash, 100*n_cash/max(n_rebal,1));
    fprintf('  Directional Accuracy   : %.2f%%\n', port_da);
    fprintf('  Gross Cumul. Return    : %+.4f  (%.2f%%)\n', ...
        cum_gross(end), cum_gross(end)*100);
    fprintf('  Net   Cumul. Return    : %+.4f  (%.2f%%)\n', ...
        cum_net(end),   cum_net(end)*100);
    fprintf('  B&H   Cumul. Return    : %+.4f  (%.2f%%)\n', ...
        cum_bh(end),    cum_bh(end)*100);
    fprintf('  Strategy Sharpe (net)  : %.4f\n', shrp_net);
    fprintf('  B&H      Sharpe        : %.4f\n', shrp_bh);

    %% Store Portfolio Results
    Results.Portfolio.Dates            = dates_v;
    Results.Portfolio.GrossPnL         = cum_gross(end);
    Results.Portfolio.NetPnL           = cum_net(end);
    Results.Portfolio.Sharpe           = shrp_net;
    Results.Portfolio.BH_Sharpe        = shrp_bh;
    Results.Portfolio.DirAcc           = port_da;
    Results.Portfolio.NetEquityCurve   = cum_net;
    Results.Portfolio.GrossEquityCurve = cum_gross;
    Results.Portfolio.BH_EquityCurve   = cum_bh;
    Results.Portfolio.DailyNetRet      = net_v;
    Results.Portfolio.DailyGrossRet    = gross_v;
    Results.UniverseTag                = universeTag;

    %% Plots
    if plotparam
        local_plot_equity(cum_net, cum_gross, cum_bh, nValid, topN, baseDir);
        local_plot_feature_freq(Results, nAssets, baseDir);
    end

end  % HybridARIMAForest_MultiAsset


%% LOCAL HELPERS

% Asset universe definition
function list = local_asset_list(baseDir, universeTag)
%   Returns cell array of {dataType, folder, filename, display_name}.
%   dataType 1 = CSV  (SPMIB / SP500 - columns: Date,Open,High,Low,Close,Volume)
%   dataType 2 = MAT  (DAX  - matrix columns: datenum,O,H,L,C)
%
%   universeTags
%     'DAX_D'     - 27 DAX daily stocks only
%     'SPMIB'     - all SPMIB stocks only (auto-discovered; minBars filter applied)
%     'DAX_SPMIB' - DAX_D + SPMIB combined (legacy; prefer running separately)
%     'DAX_W'     - all 27 DAX weekly stocks (same tickers, weekly bars)
%     'SP500D'    - 30 daily SP500 stocks (positive avg IC; no weekly drag)
%     'SP500W'    - all SP500 weekly stocks (auto-discovered from *_weekly.csv)
%     'ALL'       - DAX_SPMIB + SP500D combined
    if nargin < 2 || isempty(universeTag), universeTag = 'SP500D'; end

    dax  = fullfile(baseDir, 'Data', 'DAX 30');
    spmi = fullfile(baseDir, 'Data', 'SPMIB Mid Cap');
    sp5  = fullfile(baseDir, 'Data', 'SP500');

    % DAX: all 27 daily files
    dax_daily = {
        {2, dax,  'SAP SE ON_Daily.mat',                    'SAP'        }
        {2, dax,  'SIEMENS AG  NA ON_Daily.mat',            'Siemens'    }
        {2, dax,  'ALLIANZ SE NA ON_Daily.mat',             'Allianz'    }
        {2, dax,  'BAYER AG NA ON_Daily.mat',               'Bayer'      }
        {2, dax,  'VOLKSWAGEN AG VZO ON_Daily.mat',         'VW'         }
        {2, dax,  'DEUTSCHE TELEKOM AG NA_Daily.mat',       'DT.Telekom' }
        {2, dax,  'INFINEON TECHAG NA ON_Daily.mat',        'Infineon'   }
        {2, dax,  'DEUTSCHE POST AG NA ON_Daily.mat',       'DPost'      }
        {2, dax,  'MUENCHRUECKVERSVNA ON_Daily.mat',        'MunichRe'   }
        {2, dax,  'ADIDAS AG NA ON_Daily.mat',              'Adidas'     }
        {2, dax,  'BASF SE NA ON_Daily.mat',                'BASF'       }
        {2, dax,  'BAYMOTOREN WERKE AG ST_Daily.mat',       'BMW'        }
        {2, dax,  'BEIERSDORF AG ON_Daily.mat',             'Beiersdorf' }
        {2, dax,  'CONTINENTAL AG ON_Daily.mat',            'Continental'}
        {2, dax,  'COVESTRO AG ON_Daily.mat',               'Covestro'   }
        {2, dax,  'DAIMLER AG NA ON_Daily.mat',             'Daimler'    }
        {2, dax,  'DEUTSCHE BANK AG NA ON_Daily.mat',       'DBank'      }
        {2, dax,  'DEUTSCHE WOHNEN SE INH_Daily.mat',       'DWohnen'    }
        {2, dax,  'EON SE NA ON_Daily.mat',                 'EON'        }
        {2, dax,  'FRESENIUS MEDCARE KGAA ON_Daily.mat',   'FreseniusMC'}
        {2, dax,  'FRESENIUS SE COKGAA ON_Daily.mat',       'Fresenius'  }
        {2, dax,  'HEIDELBERGCEMENT AG ON_Daily.mat',       'HeidelCem'  }
        {2, dax,  'HENKEL AGCOKGAA VZO_Daily.mat',          'Henkel'     }
        {2, dax,  'MERCK KGAA ON_Daily.mat',                'MerckDE'    }
        {2, dax,  'MTU AERO ENGINES NA ON_Daily.mat',       'MTU'        }
        {2, dax,  'RWE AG INH ON_Daily.mat',                'RWE'        }
        {2, dax,  'VONOVIA SE NA ON_Daily.mat',             'Vonovia'    }
    };

    % SPMIB: auto-discover all non-dividend CSVs
    %   Many small-cap stocks will fail the minBars check and be skipped silently.
    d = dir(fullfile(spmi, '*.csv'));
    d = d(~contains({d.name}', '_dividends'));
    [~, si] = sort({d.name}');   % sort alphabetically for reproducibility
    d = d(si);
    spmi_list = cell(numel(d), 1);
    for i = 1:numel(d)
        fn = d(i).name;
        spmi_list{i} = {1, spmi, fn, strrep(fn, '.csv', '')};
    end

    dax_spmib = [dax_daily; spmi_list];

    % DAX: all 27 weekly files
    dax_weekly = {
        {2, dax,  'SAP SE ON_Weekly.mat',                    'SAP_W'        }
        {2, dax,  'SIEMENS AG  NA ON_Weekly.mat',            'Siemens_W'    }
        {2, dax,  'ALLIANZ SE NA ON_Weekly.mat',             'Allianz_W'    }
        {2, dax,  'BAYER AG NA ON_Weekly.mat',               'Bayer_W'      }
        {2, dax,  'VOLKSWAGEN AG VZO ON_Weekly.mat',         'VW_W'         }
        {2, dax,  'DEUTSCHE TELEKOM AG NA_Weekly.mat',       'DT.Telekom_W' }
        {2, dax,  'INFINEON TECHAG NA ON_Weekly.mat',        'Infineon_W'   }
        {2, dax,  'DEUTSCHE POST AG NA ON_Weekly.mat',       'DPost_W'      }
        {2, dax,  'MUENCHRUECKVERSVNA ON_Weekly.mat',        'MunichRe_W'   }
        {2, dax,  'ADIDAS AG NA ON_Weekly.mat',              'Adidas_W'     }
        {2, dax,  'BASF SE NA ON_Weekly.mat',                'BASF_W'       }
        {2, dax,  'BAYMOTOREN WERKE AG ST_Weekly.mat',       'BMW_W'        }
        {2, dax,  'BEIERSDORF AG ON_Weekly.mat',             'Beiersdorf_W' }
        {2, dax,  'CONTINENTAL AG ON_Weekly.mat',            'Continental_W'}
        {2, dax,  'COVESTRO AG ON_Weekly.mat',               'Covestro_W'   }
        {2, dax,  'DAIMLER AG NA ON_Weekly.mat',             'Daimler_W'    }
        {2, dax,  'DEUTSCHE BANK AG NA ON_Weekly.mat',       'DBank_W'      }
        {2, dax,  'DEUTSCHE WOHNEN SE INH_Weekly.mat',       'DWohnen_W'    }
        {2, dax,  'EON SE NA ON_Weekly.mat',                 'EON_W'        }
        {2, dax,  'FRESENIUS MEDCARE KGAA ON_Weekly.mat',   'FreseniusMC_W'}
        {2, dax,  'FRESENIUS SE COKGAA ON_Weekly.mat',       'Fresenius_W'  }
        {2, dax,  'HEIDELBERGCEMENT AG ON_Weekly.mat',       'HeidelCem_W'  }
        {2, dax,  'HENKEL AGCOKGAA VZO_Weekly.mat',          'Henkel_W'     }
        {2, dax,  'MERCK KGAA ON_Weekly.mat',                'MerckDE_W'    }
        {2, dax,  'MTU AERO ENGINES NA ON_Weekly.mat',       'MTU_W'        }
        {2, dax,  'RWE AG INH ON_Weekly.mat',                'RWE_W'        }
        {2, dax,  'VONOVIA SE NA ON_Weekly.mat',             'Vonovia_W'    }
    };

    % SP500 daily: 30 stocks across 8 sectors
    sp500_daily = {
        % Tech (FAANG+)
        {1, sp5,  'AAPL_daily.csv',   'AAPL'  }
        {1, sp5,  'MSFT_daily.csv',   'MSFT'  }
        {1, sp5,  'GOOGL_daily.csv',  'GOOGL' }
        {1, sp5,  'AMZN_daily.csv',   'AMZN'  }
        {1, sp5,  'META_daily.csv',   'META'  }
        {1, sp5,  'CRM_daily.csv',    'CRM'   }
        {1, sp5,  'ORCL_daily.csv',   'ORCL'  }
        {1, sp5,  'CSCO_daily.csv',   'CSCO'  }
        % Financials
        {1, sp5,  'JPM_daily.csv',    'JPM'   }
        {1, sp5,  'BAC_daily.csv',    'BAC'   }
        {1, sp5,  'GS_daily.csv',     'GS'    }
        {1, sp5,  'V_daily.csv',      'V'     }
        % Healthcare
        {1, sp5,  'JNJ_daily.csv',    'JNJ'   }
        {1, sp5,  'UNH_daily.csv',    'UNH'   }
        {1, sp5,  'PFE_daily.csv',    'PFE'   }
        {1, sp5,  'ABBV_daily.csv',   'ABBV'  }
        {1, sp5,  'MRK_daily.csv',    'MRK'   }
        % Consumer Discretionary
        {1, sp5,  'NKE_daily.csv',    'NKE'   }
        {1, sp5,  'SBUX_daily.csv',   'SBUX'  }
        {1, sp5,  'HD_daily.csv',     'HD'    }
        {1, sp5,  'MCD_daily.csv',    'MCD'   }
        % Consumer Staples
        {1, sp5,  'WMT_daily.csv',    'WMT'   }
        {1, sp5,  'PG_daily.csv',     'PG'    }
        {1, sp5,  'KO_daily.csv',     'KO'    }
        % Energy
        {1, sp5,  'XOM_daily.csv',    'XOM'   }
        % Industrials
        {1, sp5,  'CAT_daily.csv',    'CAT'   }
        {1, sp5,  'BA_daily.csv',     'BA'    }
        {1, sp5,  'GE_daily.csv',     'GE'    }
        % Utilities
        {1, sp5,  'NEE_daily.csv',    'NEE'   }
        % Media / Comms
        {1, sp5,  'DIS_daily.csv',    'DIS'   }
    };

    % SP500 weekly: auto-discover all *_weekly.csv files
    sp5w_d = dir(fullfile(sp5, '*_weekly.csv'));
    [~, si_w] = sort({sp5w_d.name}');
    sp5w_d = sp5w_d(si_w);
    sp500_weekly = cell(numel(sp5w_d), 1);
    for ii = 1:numel(sp5w_d)
        fn = sp5w_d(ii).name;
        tk = strrep(fn, '_weekly.csv', '');
        sp500_weekly{ii} = {1, sp5, fn, [tk '_W']};
    end

    switch upper(strtrim(universeTag))
        case 'DAX_D',      list = dax_daily;                 % 27 DAX daily only
        case 'SPMIB',      list = spmi_list;                 % SPMIB only (auto-discovered)
        case 'DAX_SPMIB',  list = dax_spmib;                 % combined (legacy)
        case 'DAX_W',      list = dax_weekly;                % 27 DAX weekly bars
        case 'SP500D',     list = sp500_daily;               % 30 daily only
        case 'SP500W',     list = sp500_weekly;              % all weekly (auto-discovered)
        case 'ALL',        list = [dax_spmib; sp500_daily];  % DAX+SPMIB+SP500D
        otherwise
            error('Unknown universeTag ''%s''. Use DAX_D, SPMIB, DAX_W, SP500D, SP500W, DAX_SPMIB, or ALL.', universeTag);
    end
end

% ARIMA grid search: choose (p,d,q) by AIC, return fitted winner
function [arima_fit, best_p, best_d, best_q] = local_arima_grid(ret, pMax, qMax)
%   Searches ARIMA(p,0,q) with p=0..pMax, q=0..qMax, p+q>=1.
%   d is fixed at 0: stock returns are stationary (I(0)); differencing would
%   over-difference them and always loses on AIC - no point searching d=1.
%   Returns the fitted winning model directly so the caller does not re-fit.
%   Falls back to ARIMA(1,0,0) if all fits fail.
    best_aic  = Inf;
    best_p    = 1;  best_d = 0;  best_q = 0;   % safe fallback
    arima_fit = [];

    for p = 0:pMax
        for q = 0:qMax
            if p + q == 0, continue, end        % skip trivial white-noise model
            try
                spec = arima(p, 0, q);
                [fitted, ~, ~, info] = estimate(spec, ret, 'Display', 'off');
                if isfinite(info.AIC) && info.AIC < best_aic
                    best_aic  = info.AIC;
                    best_p    = p;  best_q = q;
                    arima_fit = fitted;          % keep the winner - no re-fit needed
                end
            catch
                % Convergence failure for this (p,q) - skip silently
            end
        end
    end

    % If nothing converged, fit the fallback explicitly
    if isempty(arima_fit)
        try
            arima_fit = estimate(arima(1,0,0), ret, 'Display', 'off');
        catch
            % arima_fit stays [] - caller handles gracefully
        end
    end
end

% Extract in-sample innovations from a fitted ARIMA
function innovations = local_arima_infer(arima_fit, ret)
%   innovations(t) = ret(t) - ARIMA_conditional_mean(t).
%   NaN for warmup observations (handled upstream by the isfinite filter).
%   Falls back to raw returns if arima_fit is empty or infer() fails.
    innovations = ret;                          % fallback
    if isempty(arima_fit), return, end
    try
        innovations = infer(arima_fit, ret);    % length == length(ret), NaN warmup
    catch ME
        warning('local_arima_infer: infer() failed - %s', ME.message);
    end
end

% Rolling one-step-ahead ARIMA forecast
function forecasts = local_arima_roll_forecast(arima_fit, ret_tr, ret_te)
%   At each test step t, forecasts one period ahead using the fitted ARIMA model
%   with a presample extended by all actual returns observed up to t-1.
%   Returns zeros if arima_fit is empty (fallback to RF-only prediction).
    nTest     = numel(ret_te);
    forecasts = zeros(nTest, 1);
    if isempty(arima_fit), return, end

    presample = ret_tr;   % starts as training data; grows by one each step
    for t = 1:nTest
        try
            yF           = forecast(arima_fit, 1, 'Y0', presample);
            forecasts(t) = yF(1);
        catch
            forecasts(t) = 0;
        end
        presample = [presample; ret_te(t)]; %#ok<AGROW>
    end
end

% Spearman rank-correlation feature selection
function topIdx = local_spearman_select(X, y, K)
%   Ranks all features in X by absolute Spearman rho against continuous target y.
%   Returns indices of the top K features (highest |rho| first).
%   Near-constant columns (std < 1e-8) are zeroed out before ranking so they
%   cannot be selected - this prevents DayOfWeek from dominating weekly data
%   where the closing day is always the same (zero variance).
    active = std(X, 0, 1, 'omitnan') > 1e-8;
    rho    = zeros(size(X, 2), 1);
    if any(active)
        rho(active) = corr(X(:, active), y, 'type', 'Spearman', 'rows', 'complete');
    end
    [~, si] = sort(abs(rho), 'descend');
    topIdx  = si(1 : min(K, numel(si)));
end

% RF hyperparameter search - forward-chaining blocked CV
function [bestNT, bestML] = local_rf_hp_search(X, y, nTreesGrid, minLeafGrid, K_cv, PaE)
%   Maximises hold-out IC (Spearman rank correlation) over the (nTrees x MinLeafSize) grid.
%   IC directly measures cross-sectional ranking quality - the actual objective of the
%   portfolio layer - rather than MSE, which rewards conservative near-zero predictions
%   on a near-white-noise target and systematically biases toward high MinLeaf.
%   Forward-chaining ensures no temporal leakage: val fold always follows train.
%   Falls back to first grid entry if folds are too small to be meaningful.
%
%   All (nT, ml) combinations are evaluated on the same set of
%   folds.  The threshold is max(minLeafGrid): any fold whose training slice is
%   smaller than that cannot grow a tree for the largest MinLeaf, so it is excluded
%   for *all* candidates.  Without this, high MinLeaf values skip their worst fold
%   (where nObs < MinLeaf forces a constant-prediction stump -> NaN IC -> dropped by
%   omitnan), while small MinLeaf values include it, creating a systematic bias that
%   pushes selection to the grid boundary.
    nObs     = size(X, 1);
    foldSize = floor(nObs / K_cv);

    bestNT = nTreesGrid(1);
    bestML = minLeafGrid(1);

    if foldSize < 10, return, end   % not enough data to run CV

    minTrainRequired = max(minLeafGrid);   % skip folds too small for the largest ML

    foldStart = 1 + (0:K_cv-1) * foldSize;
    foldEnd   = [foldStart(2:end)-1, nObs];
    bestIC    = -Inf;

    for ni = 1:numel(nTreesGrid)
        for li = 1:numel(minLeafGrid)
            nT = nTreesGrid(ni);  ml = minLeafGrid(li);
            icK = nan(K_cv, 1);

            for k = 1:K_cv
                vIdx = foldStart(k) : foldEnd(k);
                tEnd = foldStart(k) - PaE - 1;
                if tEnd < minTrainRequired, continue, end   % same exclusion for all ML values
                tIdx = 1:tEnd;

                try
                    mdl  = TreeBagger(nT, X(tIdx,:), y(tIdx), ...
                        'Method',       'regression', ...
                        'MinLeafSize',  ml, ...
                        'MaxNumSplits', 30, ...        % same as the final model
                        'OOBPrediction','off', ...
                        'NumPrint',     0);
                    yhat = predict(mdl, X(vIdx,:));
                    if numel(yhat) >= 3
                        icK(k) = corr(yhat, y(vIdx), 'type', 'Spearman', 'rows', 'complete');
                    end
                catch
                    % CV fold failed - leave as NaN, handled by omitnan below
                end
            end

            avg = mean(icK, 'omitnan');
            if isfinite(avg) && avg > bestIC
                bestIC = avg;
                bestNT = nT;
                bestML = ml;
            end
        end
    end
end

% Data loader
function T = local_load_data(dataType, folder, fname)
%   dataType 1 -> SPMIB CSV (Date,Open,High,Low,Close,Volume)
%   dataType 2 -> DAX  MAT  (datenum, O, H, L, C; no Volume)
    if dataType == 1
        T        = readtable(fullfile(folder, fname));
        T.Date   = datetime(T.Date);
        T        = sortrows(T, 'Date');
        T.Volume = double(T.Volume);
        T.Volume(~isfinite(T.Volume) | T.Volume < 0) = 0;

    elseif dataType == 2
        raw  = load(fullfile(folder, fname));
        fn   = fieldnames(raw);
        data = raw.(fn{1});
        Date = datetime(data(:,1), 'ConvertFrom', 'datenum', 'Format', 'yyyy-MM-dd');
        if size(data,2) >= 5
            T = table(Date, data(:,2), data(:,3), data(:,4), data(:,5), ...
                'VariableNames', {'Date','Open','High','Low','Close'});
        else
            % Minimal fallback: replicate available column as OHLC
            c = data(:, min(2,size(data,2)));
            T = table(Date, c, c, c, c, ...
                'VariableNames', {'Date','Open','High','Low','Close'});
        end
    end

    % Bad prints (e.g. SAP 2001 +305%/-75%, Henkel 2003 quoted at 1/3 of its price)
    % are carried forward from the previous bar, so they earn 0% instead of +300%.
    bad = local_bad_ticks(T.Close);
    for v = {'Open','High','Low','Close'}
        T.(v{1})(bad) = NaN;
        T.(v{1})      = fillmissing(T.(v{1}), 'previous');
    end
end

% Bad-tick detector
function bad = local_bad_ticks(C)
%   Flags bars where the close at least doubles or halves versus the previous bar
%   and returns to within 15% of that previous close within 5 bars. Real crashes
%   and splits do not revert like that, so they are kept.
    bad = false(size(C));
    t = 2;
    while t < numel(C)
        if abs(log(C(t) / C(t-1))) > log(2)
            k = find(abs(C(t+1:min(t+5, end)) / C(t-1) - 1) < 0.15, 1);
            if ~isempty(k)
                bad(t:t+k-1) = true;
                t = t + k;
                continue
            end
        end
        t = t + 1;
    end
end

% Feature matrix (33 features with Volume; 30 without)
function [X, featNames] = build_features(T, dataType, ret_d, annualizeScale)
%   28-indicator set from research/RandomForestTradingWalkForward plus 5 RF-specific
%   features. DAX (.mat) has no Volume column -> OBV/CMF/VPT are dropped.
    H = T.High;  L = T.Low;  C = T.Close;
    hasVol = (dataType ~= 2) && ismember('Volume', T.Properties.VariableNames);
    if hasVol, V = T.Volume; end

    lag        = @(x,k) [nan(k,1); x(1:end-k)];
    movstd_nan = @(x,w)  movstd(x, [w-1 0], 'omitnan');

    % Trend / momentum
    SMA10  = movmean(C, [9  0], 'omitnan');
    SMA20  = movmean(C, [19 0], 'omitnan');
    SMA50  = movmean(C, [49 0], 'omitnan');
    SMA100 = movmean(C, [99 0], 'omitnan');
    EMA12  = ema_custom(C, 12);
    EMA26  = ema_custom(C, 26);
    ML     = EMA12 - EMA26;
    SigL   = ema_custom(ML, 9);
    MH     = ML - SigL;
    MOM10  = C ./ lag(C, 10) - 1;
    RSI14  = rsi_wilder(C, 14);

    % Stochastics / oscillators
    hH = movmax(H, [13 0], 'omitnan');
    lL = movmin(L, [13 0], 'omitnan');
    SK = 100 * (C - lL) ./ max(hH - lL, eps);
    SD = movmean(SK, [2 0], 'omitnan');
    WR = -100 * (hH - C) ./ max(hH - lL, eps);

    % Bollinger Bands
    STD20 = movstd_nan(C, 20);
    Up    = SMA20 + 2*STD20;
    Lo2   = SMA20 - 2*STD20;
    BBp   = (C - Lo2) ./ max(Up - Lo2, eps);
    BBw   = (Up - Lo2) ./ max(SMA20, eps);

    % Volatility / ATR
    TR    = max([H-L, abs(H-lag(C,1)), abs(L-lag(C,1))], [], 2, 'omitnan');
    ATR14 = movmean(TR, [13 0], 'omitnan');
    rv    = movstd_nan(ret_d, 20) * annualizeScale;

    % Directional movement
    [ADX14, PDI, MDI] = adx_custom(H, L, C, 14);

    % Lagged returns
    LR1  = lag(ret_d, 1);
    LR2  = lag(ret_d, 2);
    LR5  = lag(ret_d, 5);
    LR10 = lag(ret_d, 10);

    % RF-specific features

    % Calendar effects: RF trees split on discrete values naturally.
    % After the 1-bar lag applied in the main loop, these represent yesterday's
    % calendar position - a clean proxy for today's (month changes slowly;
    % DoW shifts by exactly 1, so RF can infer Monday from "yesterday=Friday").
    Mo  = double(month(T.Date));              % 1-12
    DoW = double(weekday(T.Date)) - 1;        % Mon=1 ... Fri=5

    % Volatility regime: ratio of 5-day to 20-day realised vol.
    % Captures vol acceleration/deceleration - RF exploits the nonlinear
    % threshold "if vol is spiking relative to recent baseline, regime changed".
    rv5      = movstd_nan(ret_d, 5) * annualizeScale;
    VolRatio = rv5 ./ max(rv, eps);           % rv = RollVol20 computed above

    % Intraday range normalised by close - bar "width" as a fraction of price.
    % Directly available at close with no lookahead; strong regime signal.
    IntraRange = (H - L) ./ max(C, eps);

    % 52-week price position: 0 = sitting at annual low, 1 = at annual high.
    % Pure mean-reversion / momentum signal; RF finds threshold rules on this.
    mn252  = movmin(C, [251 0], 'omitnan');
    mx252  = movmax(C, [251 0], 'omitnan');
    Pos52W = (C - mn252) ./ max(mx252 - mn252, eps);

    if hasVol
        dv   = sign(ret_d);  dv(isnan(dv)) = 0;
        OBVd = [NaN; diff(cumsum(dv .* V, 'omitnan'))];
        OBV  = movsum(OBVd, [19 0], 'omitnan') ./ ...
               max(movmean(V, [19 0], 'omitnan'), eps);
        CMF  = movsum(((C-L)-(H-C)) ./ max(H-L,eps) .* V, [19 0], 'omitnan') ...
               ./ max(movsum(V, [19 0], 'omitnan'), eps);
        VPT  = movsum(V .* ret_d, [19 0], 'omitnan') ./ ...
               max(movmean(V, [19 0], 'omitnan'), eps);

        X = [RSI14,SK,SD,WR,MOM10, SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1, ...
             EMA12./C-1,EMA26./C-1, ML,SigL,MH, BBp,BBw, ATR14./C,rv, ...
             OBV,CMF,VPT, PDI,MDI,ADX14, LR1,LR2,LR5,LR10, ...
             Mo,DoW, VolRatio,IntraRange,Pos52W];
        featNames = {'RSI14','StochK','StochD','WilliamsR','MOM10', ...
            'SMA10rel','SMA20rel','SMA50rel','SMA100rel', ...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist', ...
            'BBpctB','BBwidth','ATR14rel','RollVol20', ...
            'OBV','CMF20','VPT','PlusDI14','MinusDI14','ADX14', ...
            'LagR1','LagR2','LagR5','LagR10', ...
            'Month','DayOfWeek','VolRatio','IntraRange','Pos52W'};
    else
        X = [RSI14,SK,SD,WR,MOM10, SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1, ...
             EMA12./C-1,EMA26./C-1, ML,SigL,MH, BBp,BBw, ATR14./C,rv, ...
             PDI,MDI,ADX14, LR1,LR2,LR5,LR10, ...
             Mo,DoW, VolRatio,IntraRange,Pos52W];
        featNames = {'RSI14','StochK','StochD','WilliamsR','MOM10', ...
            'SMA10rel','SMA20rel','SMA50rel','SMA100rel', ...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist', ...
            'BBpctB','BBwidth','ATR14rel','RollVol20', ...
            'PlusDI14','MinusDI14','ADX14', ...
            'LagR1','LagR2','LagR5','LagR10', ...
            'Month','DayOfWeek','VolRatio','IntraRange','Pos52W'};
    end
end

% Plot 1: cumulative equity curves
function local_plot_equity(cum_net, cum_gross, cum_bh, nValid, topN, baseDir)
%   Overlays net strategy, gross strategy, and B&H benchmark on a single panel.
%   X-axis is sequential OOS day index (mixed daily/weekly universe prevents
%   a clean calendar date axis).
    xax = 0:nValid;

    figure('Name','Hybrid ARIMA+RF - Equity Curves', 'Color','w', ...
           'NumberTitle','off');
    hold on;
    fill([xax, fliplr(xax)], [cum_gross', zeros(1,nValid+1)], ...
        [0.2 0.9 0.4], 'FaceAlpha', 0.08, 'EdgeColor', 'none');
    plot(xax, cum_net,   'b-',  'LineWidth', 2.5, ...
        'DisplayName', sprintf('Net Strategy (top-%d)', topN));
    plot(xax, cum_gross, 'g--', 'LineWidth', 1.8, ...
        'DisplayName', sprintf('Gross Strategy (top-%d)', topN));
    plot(xax, cum_bh,    'r-',  'LineWidth', 2.0, ...
        'DisplayName', 'B&H Equal-Weight');
    yline(0, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off');

    xlabel('OOS Day Index',         'FontSize', 11);
    ylabel('Cumulative Return',      'FontSize', 11);
    title(sprintf('Hybrid ARIMA + RF  |  Net Equity vs Buy & Hold  (top-%d long)', topN), ...
        'FontSize', 13);
    legend('Location', 'best');
    grid minor;
    set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]);
    hold off;

    imgDir = fullfile(baseDir, 'images');
    if ~exist(imgDir, 'dir'), mkdir(imgDir); end
    saveas(gcf, fullfile(imgDir, 'equity_latest.png'));
end

% Plot 2: feature selection frequency across all blocks & assets
function local_plot_feature_freq(Results, nAssets, baseDir)
%   Aggregates how often each named feature was selected across every block and
%   every asset.  Features with the same name from different assets are merged.
    allNames  = {};
    allCounts = [];

    for a = 1:nAssets
        if numel(Results.Assets) < a || isempty(Results.Assets(a).Symbol)
            continue
        end
        fl  = Results.Assets(a).FeatSelectLog;   % [nBlocks x nFeat]
        fn  = Results.Assets(a).FeatNames;
        cnt = sum(fl, 1);                          % total selections per feature

        for f = 1:numel(fn)
            idx = find(strcmp(allNames, fn{f}), 1);
            if isempty(idx)
                allNames{end+1}  = fn{f};  %#ok<AGROW>
                allCounts(end+1) = cnt(f); %#ok<AGROW>
            else
                allCounts(idx) = allCounts(idx) + cnt(f);
            end
        end
    end

    if isempty(allNames), return, end

    [sortedCnt, si] = sort(allCounts, 'descend');
    sortedNames     = allNames(si);
    nShow           = min(20, numel(sortedNames));

    figure('Name','Feature Selection Frequency', 'Color','w', 'NumberTitle','off');
    barh(fliplr(sortedCnt(1:nShow)), 'FaceColor', [0.2 0.6 0.9]);
    set(gca, 'YTick', 1:nShow, 'YTickLabel', fliplr(sortedNames(1:nShow)));
    xlabel('Total selections across all walk-forward blocks & assets', 'FontSize', 11);
    title('Feature Selection Frequency - Hybrid ARIMA + RF Walk-Forward', 'FontSize', 13);
    grid minor;
    set(gca, 'GridAlpha', 0.3);

    imgDir = fullfile(baseDir, 'images');
    if ~exist(imgDir, 'dir'), mkdir(imgDir); end
    saveas(gcf, fullfile(imgDir, 'features_latest.png'));
end

% EMA (exponential moving average)
function e = ema_custom(x, span)
    x = x(:);  a = 2 / (span + 1);  e = nan(size(x));
    i0 = find(isfinite(x), 1);
    if isempty(i0), return, end
    e(i0) = x(i0);
    for t = i0+1:numel(x)
        if ~isfinite(x(t));  e(t) = e(t-1);
        else;                e(t) = a*x(t) + (1-a)*e(t-1);
        end
    end
end

% RSI (Wilder smoothing)
function r = rsi_wilder(C, n)
    C = C(:);  d = [NaN; diff(C)];
    r = 100 - 100 ./ (1 + wilder_smooth(max(d,0), n) ./ ...
                          max(wilder_smooth(max(-d,0), n), eps));
end

function s = wilder_smooth(x, n)
    x = x(:);  s = nan(size(x));
    if numel(x) < n, return, end
    s(n) = mean(x(1:n), 'omitnan');
    for t = n+1:numel(x)
        s(t) = (s(t-1)*(n-1) + x(t)) / n;
    end
end

% ADX / +DI / -DI
function [ADX, pDI, mDI] = adx_custom(H, L, C, n)
    H = H(:);  L = L(:);  C = C(:);
    up  = [NaN; diff(H)];       % H(t) - H(t-1)
    dn  = [NaN; -diff(L)];      % L(t-1) - L(t)
    pDM = (up > dn & up > 0) .* up;
    mDM = (dn > up & dn > 0) .* dn;
    Cp  = [NaN; C(1:end-1)];
    TR  = max([H-L, abs(H-Cp), abs(L-Cp)], [], 2, 'omitnan');
    TRs = wilder_smooth(fillmissing(TR,  'previous'), n);
    pDI = 100 * wilder_smooth(fillmissing(pDM, 'constant', 0), n) ./ max(TRs, eps);
    mDI = 100 * wilder_smooth(fillmissing(mDM, 'constant', 0), n) ./ max(TRs, eps);
    DX  = 100 * abs(pDI - mDI) ./ max(pDI + mDI, eps);
    ADX = wilder_smooth(fillmissing(DX, 'constant', 0), n);
end
