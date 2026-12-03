function RunFullAnalysis(baseDir, varargin)
%RUNFULLANALYSIS  Run or load all five universes and write every plot.
%
% Each universe is a separate walk-forward backtest (HybridARIMAForest_MultiAsset)
% with its own locked parameters. Results are cached in cache/*.mat; pass true for a
% universe's rerun flag to recompute it, otherwise the cache is loaded.
%
% USAGE
%   RunFullAnalysis()                                        % load caches, regenerate plots
%   RunFullAnalysis(pwd, true, false, false, false, false)   % re-run DAX daily only
%   RunFullAnalysis(pwd, true, true, true, true, true)       % re-run everything
%
% Flag order: DAX_D, SPMIB, DAX_W, SP500D, SP500W.
%
% OUTPUT
%   images/<UNIVERSE>/  equity, drawdown, monthly heatmap, rolling Sharpe, IC summary,
%                       per-stock equity / IC timeline / scatter
%   images/comparison/  cross-universe overlays and the total (production) portfolio

    if nargin < 1 || isempty(baseDir), baseDir = pwd; end
    rerun = false(1, 5);
    for k = 1:numel(varargin)
        if ~isempty(varargin{k}), rerun(k) = logical(varargin{k}); end
    end

    % tag, label, trainW, testW, nTreesGrid, minLeafGrid, rebalance period, production?
    U = {
        'DAX_D',  'DAX Daily',    500, 100, [50 100 200 300 400], [30 50 70 100 120], 21, true
        'SPMIB',  'SPMIB Daily',  500, 100, [50 100 200 300 400], [50 70 100 120 150], 21, true
        'DAX_W',  'DAX Weekly',   152,  56, [50 100 200 300],     [5 10 20 30 50],      4, true
        'SP500D', 'SP500 Daily',  750, 100, [50 100 200 300],     [100 120 150 200],   21, true
        'SP500W', 'SP500 Weekly', 152,  56, [20 30 50 100],       [20 30 50 75],        4, false
    };
    nU = size(U, 1);

    % One pool for all universes; 2 BLAS threads per worker are set inside the parfor.
    if any(rerun) && isempty(gcp('nocreate'))
        try
            parpool('local', feature('numcores'));
        catch me
            fprintf('parpool unavailable (%s); running serially.\n', me.message);
        end
    end

    imgBase  = fullfile(baseDir, 'images');
    cacheDir = fullfile(baseDir, 'cache');
    for d = [U(:,1); {'comparison'}]'
        if ~exist(fullfile(imgBase, d{1}), 'dir'), mkdir(fullfile(imgBase, d{1})); end
    end
    if ~exist(cacheDir, 'dir'), mkdir(cacheDir); end

    univ_R = cell(1, nU);
    for k = 1:nU
        [tag, lbl] = U{k, 1:2};
        cacheFile = fullfile(cacheDir, ['cache_' tag '.mat']);
        if rerun(k)
            fprintf('Running %s...\n', lbl);
            R = HybridARIMAForest_MultiAsset(baseDir, U{k,3}, U{k,4}, [], [], 5, 5, 0, ...
                U{k,5}, U{k,6}, 5, U{k,7}, tag);
            save(cacheFile, 'R');
        elseif exist(cacheFile, 'file')
            tmp = load(cacheFile);
            fn  = fieldnames(tmp);          % older caches use R_daxd, R_spmi, ...
            R   = tmp.(fn{1});
        else
            fprintf('Skipping %s (no cache; set its rerun flag to run).\n', lbl);
            continue
        end
        R.Portfolio = local_annualise(R.Portfolio);
        univ_R{k} = R;
    end

    fprintf('\nGenerating analysis plots...\n');
    for k = 1:nU
        if isempty(univ_R{k}), continue; end
        local_portfolio_dashboard(univ_R{k}, U{k,2}, fullfile(imgBase, U{k,1}));
        local_per_stock_analysis( univ_R{k},         fullfile(imgBase, U{k,1}));
    end

    cmpDir = fullfile(imgBase, 'comparison');
    avail  = ~cellfun(@isempty, univ_R);
    isProd = avail & [U{:,8}];
    if sum(avail) >= 2
        local_universe_comparison(univ_R(avail), U(avail,2)', cmpDir);
    end
    if sum(isProd) >= 2
        local_total_portfolio(univ_R(isProd), U(isProd,2)', cmpDir);
    end
    fprintf('\nAll plots saved to %s\n', imgBase);
end


function P = local_annualise(P)
%   Recompute Sharpe ratios with the observed bars per year, so caches written
%   before the weekly-annualisation fix report correct values.
    P.AnnScale  = sqrt(numel(P.Dates) / max(years(P.Dates(end) - P.Dates(1)), eps));
    bh          = diff(P.BH_EquityCurve);
    P.Sharpe    = mean(P.DailyNetRet) / max(std(P.DailyNetRet), eps) * P.AnnScale;
    P.BH_Sharpe = mean(bh) / max(std(bh), eps) * P.AnnScale;
end


%% PORTFOLIO DASHBOARD - equity + drawdown + monthly heatmap + rolling Sharpe
function local_portfolio_dashboard(R, label, saveDir)
    P      = R.Portfolio;
    net_v  = P.DailyNetRet;
    dates  = P.Dates;
    nV     = numel(net_v);

    cum_net   = P.NetEquityCurve;
    cum_gross = P.GrossEquityCurve;
    cum_bh    = P.BH_EquityCurve;
    xax       = 0:nV;

    %% 1. Equity curves
    fig = figure('Color','w','Visible','off');
    hold on;
    fill([xax, fliplr(xax)], [cum_gross', zeros(1,nV+1)], ...
        [0.2 0.9 0.4], 'FaceAlpha',0.08, 'EdgeColor','none');
    plot(xax, cum_net,   'b-',  'LineWidth',2.5, 'DisplayName','Net Strategy');
    plot(xax, cum_gross, 'g--', 'LineWidth',1.8, 'DisplayName','Gross Strategy');
    plot(xax, cum_bh,    'r-',  'LineWidth',2.0, 'DisplayName','B&H Equal-Weight');
    yline(0,'k--','LineWidth',1,'HandleVisibility','off');
    xlabel('OOS Day Index'); ylabel('Cumulative Return');
    title(sprintf('%s | Net Equity vs B&H', label), 'FontSize',13);
    legend('Location','best'); grid minor;
    set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
    saveas(fig, fullfile(saveDir,'equity.png')); close(fig);

    %% 2. Drawdown
    peak   = cummax(cum_net);
    drawdn = (cum_net - peak) * 100;
    max_dd = min(drawdn);
    fig = figure('Color','w','Visible','off');
    area(0:nV, drawdn, 'FaceColor',[0.85 0.2 0.2], 'FaceAlpha',0.45, ...
        'EdgeColor',[0.65 0.1 0.1], 'LineWidth',0.8);
    xlabel('OOS Day Index'); ylabel('Drawdown (%)');
    title(sprintf('%s | Drawdown  (max %.1f%%)', label, max_dd), 'FontSize',13);
    grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]);
    saveas(fig, fullfile(saveDir,'drawdown.png')); close(fig);

    %% 3. Monthly return heatmap
    if ~isempty(dates)
        [y, m, ~] = ymd(dates);
        years  = unique(y);
        nY     = numel(years);
        hmap   = nan(nY, 12);
        for yi = 1:nY
            for mi = 1:12
                mask = (y == years(yi)) & (m == mi);
                if any(mask), hmap(yi, mi) = sum(net_v(mask)) * 100; end
            end
        end
        clim_v = max(abs(hmap(:)), [], 'omitnan');
        if isnan(clim_v) || clim_v == 0, clim_v = 1; end

        fig = figure('Color','w','Visible','off', ...
            'Position',[50 50 max(900, nY*40+250) 420]);
        imagesc(hmap, 'AlphaData', ~isnan(hmap));
        set(gca, 'Color',[0.75 0.75 0.75]);
        colormap(gca, local_rwg_cmap(256));
        clim([-clim_v clim_v]);
        cb = colorbar; cb.Label.String = 'Monthly Return (%)';
        set(gca, 'XTick',1:12, ...
            'XTickLabel',{'Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'}, ...
            'YTick',1:nY, 'YTickLabel', string(years), 'FontSize',8);
        xlabel('Month'); ylabel('Year');
        title(sprintf('%s | Monthly Net Returns (%%)', label), 'FontSize',13);
        % Cell annotations
        for yi = 1:nY
            for mi = 1:12
                if ~isnan(hmap(yi,mi))
                    text(mi, yi, sprintf('%.1f', hmap(yi,mi)), ...
                        'HorizontalAlignment','center','FontSize',6,'Color','k');
                end
            end
        end
        saveas(fig, fullfile(saveDir,'monthly_heatmap.png')); close(fig);
    end

    %% 4. Rolling Sharpe
    rollW = min(round(P.AnnScale^2), floor(nV/4));   % ~1 year of bars
    if nV > rollW * 2
        roll_s = nan(nV,1);
        for t = rollW:nV
            w = net_v(t-rollW+1:t);
            roll_s(t) = mean(w) / max(std(w), eps) * P.AnnScale;
        end
        fig = figure('Color','w','Visible','off');
        plot(dates, roll_s, 'b-', 'LineWidth',1.5);
        yline(0,'k--','LineWidth',1);
        yline(P.Sharpe, 'b--', 'LineWidth',0.8, 'Alpha',0.5);
        xlabel('Date');
        ylabel(sprintf('Sharpe (%d-bar rolling)', rollW));
        title(sprintf('%s | Rolling Sharpe  (full-period = %.3f)', label, P.Sharpe), 'FontSize',13);
        grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]);
        saveas(fig, fullfile(saveDir,'rolling_sharpe.png')); close(fig);
    end

    fprintf('  [%s] Portfolio dashboard saved.\n', label);
end


%% PER-STOCK ANALYSIS - equity / IC timeline / scatter + IC summary bar
function local_per_stock_analysis(R, saveDir)
    nAssets  = numel(R.Assets);
    symbols  = {};
    ic_vals  = [];
    G_pos    = [0.18 0.62 0.27];   % green
    G_neg    = [0.78 0.18 0.18];   % red

    for a = 1:nAssets
        if isempty(R.Assets(a).Symbol), continue; end

        ticker = R.Assets(a).Symbol;
        pred   = sortrows(R.Assets(a).Predictions, 'Date');
        n      = height(pred);
        if n < 30, continue; end

        safe   = strrep(strrep(ticker, '.', '_'), ' ', '_');  % safe filename

        %% A. Single-stock signal equity
        sig_ret  = pred.ActRet .* (pred.ExpRet > 0);   % long when signal positive
        cum_sig  = [0; cumsum(sig_ret)];
        cum_bh_s = [0; cumsum(pred.ActRet)];
        final_excess = (cum_sig(end) - cum_bh_s(end)) * 100;

        fig = figure('Color','w','Visible','off');
        hold on;
        plot(0:n, cum_sig,  'b-', 'LineWidth',2.0, 'DisplayName','Signal (long/flat)');
        plot(0:n, cum_bh_s, 'r-', 'LineWidth',1.5, 'DisplayName','B&H');
        yline(0,'k--','LineWidth',0.8,'HandleVisibility','off');
        xlabel('OOS Day Index'); ylabel('Cumulative Return');
        title(sprintf('%s | Signal Equity  (vs B&H: %+.1f%%)', ticker, final_excess), 'FontSize',12);
        legend('Location','best'); grid minor;
        set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
        saveas(fig, fullfile(saveDir, sprintf('stock_%s_equity.png', safe))); close(fig);

        %% B. Per-block IC timeline
        blockW   = max(50, floor(n / max(floor(n/100), 5)));
        nBlocks  = floor(n / blockW);
        if nBlocks >= 4
            ic_b = nan(nBlocks,1);
            for b = 1:nBlocks
                idx = (b-1)*blockW+1 : min(b*blockW, n);
                if numel(idx) >= 15
                    ic_b(b) = corr(pred.ExpRet(idx), pred.ActRet(idx), ...
                        'type','Spearman','rows','complete');
                end
            end
            pct_pos = mean(ic_b >= 0, 'omitnan') * 100;
            fig = figure('Color','w','Visible','off');
            hold on;
            for b = 1:nBlocks
                if ~isnan(ic_b(b))
                    bar(b, ic_b(b), 'FaceColor', G_pos*(ic_b(b)>=0) + G_neg*(ic_b(b)<0), ...
                        'EdgeColor','none');
                end
            end
            yline(0,'k-','LineWidth',1);
            xlabel('Walk-Forward Block'); ylabel('IC (Spearman)');
            title(sprintf('%s | Per-Block IC  (%.0f%% positive)', ticker, pct_pos), 'FontSize',12);
            grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
            saveas(fig, fullfile(saveDir, sprintf('stock_%s_ic_timeline.png', safe))); close(fig);
        end

        %% C. ExpRet vs ActRet scatter
        nPts = min(5000, n);
        idx  = round(linspace(1, n, nPts));
        ex   = pred.ExpRet(idx) * 100;
        ax   = pred.ActRet(idx) * 100;
        ic_all = corr(pred.ExpRet, pred.ActRet, 'type','Spearman','rows','complete');

        fig = figure('Color','w','Visible','off');
        scatter(ex, ax, 6, [0.25 0.45 0.75], 'filled', 'MarkerFaceAlpha',0.25);
        hold on;
        p = polyfit(ex, ax, 1);
        xr = linspace(prctile(ex,1), prctile(ex,99), 100);
        plot(xr, polyval(p,xr), 'r-', 'LineWidth',2);
        xlabel('Predicted Return (%)'); ylabel('Actual Return (%)');
        title(sprintf('%s | Signal Quality  IC = %+.4f', ticker, ic_all), 'FontSize',12);
        grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
        saveas(fig, fullfile(saveDir, sprintf('stock_%s_scatter.png', safe))); close(fig);

        symbols{end+1} = ticker;
        ic_vals(end+1) = ic_all;
    end

    %% D. IC summary bar - all stocks
    if isempty(symbols), return; end
    [ic_s, si] = sort(ic_vals, 'descend');
    sym_s = symbols(si);
    fig = figure('Color','w','Visible','off', ...
        'Position',[100 100 max(500, numel(sym_s)*70+150) 380]);
    hold on;
    for i = 1:numel(ic_s)
        bar(i, ic_s(i), 'FaceColor', G_pos*(ic_s(i)>=0) + G_neg*(ic_s(i)<0), 'EdgeColor','none');
        text(i, ic_s(i) + sign(ic_s(i))*0.002, sprintf('%.4f',ic_s(i)), ...
            'HorizontalAlignment','center','FontSize',8,'Color','k');
    end
    yline(0,'k-','LineWidth',1.2);
    set(gca,'XTick',1:numel(sym_s),'XTickLabel',sym_s,'XTickLabelRotation',35,'FontSize',10);
    ylabel('Information Coefficient (Spearman)');
    title('Per-Stock IC - OOS Signal Quality', 'FontSize',13);
    grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
    saveas(fig, fullfile(saveDir,'ic_per_stock.png')); close(fig);

    fprintf('  [%s] Per-stock analysis saved (%d stocks).\n', R.UniverseTag, numel(symbols));
end


%% CROSS-UNIVERSE COMPARISON - all universes (cell-array interface)
function local_universe_comparison(all_R, labels, saveDir)
%   all_R  - cell array of Result structs
%   labels - cell array of display names (same length as all_R)
    N = numel(all_R);

    %% Text summary table
    fprintf('\n== Universe Comparison ========================================\n');
    hdr = sprintf('  %-22s', 'Metric');
    for k = 1:N, hdr = [hdr, sprintf('  %13s', labels{k})]; end  %#ok<AGROW>
    fprintf('%s\n', hdr);

    fields   = {'GrossPnL','NetPnL','Sharpe','BH_Sharpe'};
    mnames   = {'Gross Return (%)','Net Return (%)','Strategy Sharpe','B&H Sharpe'};
    is_pct   = [true true false false];
    for m = 1:4
        line = sprintf('  %-22s', mnames{m});
        for k = 1:N
            v = all_R{k}.Portfolio.(fields{m});
            if is_pct(m)
                line = [line, sprintf('  %12.2f%%', v*100)];  %#ok<AGROW>
            else
                line = [line, sprintf('  %13.4f',  v)];       %#ok<AGROW>
            end
        end
        fprintf('%s\n', line);
    end
    % B&H return row
    line = sprintf('  %-22s', 'B&H Return (%)');
    for k = 1:N
        line = [line, sprintf('  %12.2f%%', all_R{k}.Portfolio.BH_EquityCurve(end)*100)]; %#ok<AGROW>
    end
    fprintf('%s\n', line);
    fprintf('==============================================================\n');

    %% Normalised equity overlay - net curves solid, B&H dotted
    % 5 distinct colours: blue family (DAX), green (SPMIB), cyan (DAX_W),
    %                     red (SP500D), orange (SP500W)
    base_clrs = {[0.15 0.35 0.75], [0.10 0.58 0.28], [0.20 0.68 0.90], ...
                 [0.80 0.18 0.18], [0.92 0.48 0.12]};
    % Pad with neutrals if somehow N > 5
    while numel(base_clrs) < N
        base_clrs{end+1} = [0.5 0.5 0.5];
    end

    fig = figure('Color','w','Visible','off','Position',[100 100 1050 560]);
    hold on;
    for k = 1:N
        P  = all_R{k}.Portfolio;
        n  = numel(P.NetEquityCurve) - 1;
        xk = linspace(0, 1, n+1);
        plot(xk, P.NetEquityCurve, '-',  'Color', base_clrs{k}, 'LineWidth', 2.0, ...
            'DisplayName', [labels{k} ' Net']);
        plot(xk, P.BH_EquityCurve, ':', 'Color', base_clrs{k}, 'LineWidth', 1.4, ...
            'DisplayName', [labels{k} ' B&H']);
    end
    yline(0, 'k--', 'LineWidth', 0.8, 'HandleVisibility', 'off');
    xlabel('Normalised Time (0 = start, 1 = end of OOS period)');
    ylabel('Cumulative Return');
    title('Strategy vs B&H - All Universes (normalised time)', 'FontSize', 13);
    legend('Location', 'best', 'NumColumns', 2);
    grid minor; set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]); hold off;
    saveas(fig, fullfile(saveDir, 'universe_comparison.png')); close(fig);

    %% Sharpe comparison bar - Net + B&H paired per universe
    nBars  = 2 * N;
    snames = cell(1, nBars);
    svals  = zeros(1, nBars);
    clrs   = zeros(nBars, 3);
    for k = 1:N
        P = all_R{k}.Portfolio;
        snames{2*k-1} = [labels{k} ' Net'];
        snames{2*k}   = [labels{k} ' B&H'];
        svals(2*k-1)  = P.Sharpe;
        svals(2*k)    = P.BH_Sharpe;
        clrs(2*k-1,:) = base_clrs{k};
        clrs(2*k,:)   = min(base_clrs{k} + 0.28, 1);  % lighter tint for B&H bar
    end

    fig = figure('Color','w','Visible','off','Position',[100 100 max(700,nBars*55+150) 420]);
    b   = bar(svals, 'FaceColor', 'flat');
    for i = 1:nBars, b.CData(i,:) = clrs(i,:); end
    set(gca, 'XTick', 1:nBars, 'XTickLabel', snames, 'XTickLabelRotation', 30, 'FontSize', 8);
    ylabel('Annualised Sharpe Ratio');
    title('Sharpe Comparison - Strategy vs B&H, All Universes', 'FontSize', 13);
    grid minor; set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]);
    for i = 1:nBars
        offset = 0.015 * sign(svals(i) + eps);
        text(i, svals(i) + offset, sprintf('%.3f', svals(i)), ...
            'HorizontalAlignment', 'center', 'FontSize', 8);
    end
    saveas(fig, fullfile(saveDir, 'sharpe_comparison.png')); close(fig);

    fprintf('  [comparison] Cross-universe plots saved.\n');
end


%% TOTAL PORTFOLIO - equal-weight aggregate across all universes
function local_total_portfolio(all_R, labels, saveDir)
%   Combines all universes into a single equity curve using fixed 1/N capital
%   allocation.  Universes with weekly bars contribute on their reporting dates
%   only (0 return on other dates); daily universes contribute every trading day.
%   No re-running of models: uses cached Portfolio.DailyNetRet and
%   diff(Portfolio.BH_EquityCurve) for the B&H baseline.

    N = numel(all_R);

    %% Build date-aligned return matrix
    all_dates = all_R{1}.Portfolio.Dates;
    for k = 2:N
        all_dates = union(all_dates, all_R{k}.Portfolio.Dates);
    end
    nD = numel(all_dates);

    net_mat = zeros(nD, N);
    bh_mat  = zeros(nD, N);

    for k = 1:N
        P        = all_R{k}.Portfolio;
        bh_daily = diff(P.BH_EquityCurve);          % length = numel(P.Dates)
        [~, ia]  = ismember(P.Dates, all_dates);     % map universe dates -> master index
        net_mat(ia, k) = P.DailyNetRet;
        bh_mat(ia, k)  = bh_daily;
    end

    %% Equal-weight: each universe gets 1/N of total capital
    %  Weekly universes contribute 0 on non-reporting days -> their effective
    %  weight that day is simply 0, which is correct (no phantom return).
    total_net = sum(net_mat, 2) / N;
    total_bh  = sum(bh_mat,  2) / N;

    cum_net = [0; cumsum(total_net)];
    cum_bh  = [0; cumsum(total_bh)];
    peak    = cummax(cum_net);
    drawdn  = (cum_net - peak) * 100;
    max_dd  = min(drawdn);

    ann      = sqrt(nD / max(years(all_dates(end) - all_dates(1)), eps));
    shrp_net = mean(total_net) / max(std(total_net), eps) * ann;
    shrp_bh  = mean(total_bh)  / max(std(total_bh),  eps) * ann;

    excess_pp = (cum_net(end) - cum_bh(end)) * 100;

    %% Equity curve (date-axis)
    fig = figure('Color','w','Visible','off','Position',[100 100 1050 540]);
    hold on;
    plot(all_dates, cum_net(2:end), 'b-',  'LineWidth', 2.8, ...
        'DisplayName', sprintf('Total Net  (Sharpe %.3f)', shrp_net));
    plot(all_dates, cum_bh(2:end),  'r--', 'LineWidth', 2.0, ...
        'DisplayName', sprintf('Total B&H  (Sharpe %.3f)', shrp_bh));
    yline(0, 'k--', 'LineWidth', 0.8, 'HandleVisibility', 'off');
    xlabel('Date');
    ylabel('Cumulative Return');
    title(sprintf('Total Portfolio vs B&H  |  Net %+.1f%%  B&H %+.1f%%  (%+.1f pp)  MaxDD %.1f%%', ...
        cum_net(end)*100, cum_bh(end)*100, excess_pp, max_dd), 'FontSize', 13, 'Interpreter', 'none');
    legend('Location', 'best');
    grid minor; set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]); hold off;
    saveas(fig, fullfile(saveDir, 'total_portfolio_equity.png')); close(fig);

    %% Drawdown
    fig = figure('Color','w','Visible','off');
    area(all_dates, drawdn(2:end), 'FaceColor', [0.85 0.20 0.20], 'FaceAlpha', 0.45, ...
        'EdgeColor', [0.65 0.10 0.10], 'LineWidth', 0.8);
    xlabel('Date'); ylabel('Drawdown (%)');
    title(sprintf('Total Portfolio | Drawdown  (max %.1f%%)', max_dd), 'FontSize', 13);
    grid minor; set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]);
    saveas(fig, fullfile(saveDir, 'total_portfolio_drawdown.png')); close(fig);

    %% Per-universe contribution bars
    %   Shows each universe's standalone net cumulative return for context
    univ_net = zeros(1, N);
    univ_bh  = zeros(1, N);
    for k = 1:N
        univ_net(k) = all_R{k}.Portfolio.NetPnL  * 100;
        univ_bh(k)  = all_R{k}.Portfolio.BH_EquityCurve(end) * 100;
    end
    fig = figure('Color','w','Visible','off','Position',[100 100 700 400]);
    hold on;
    b1 = bar((1:N) - 0.2, univ_net, 0.35, 'FaceColor', [0.25 0.45 0.75]);
    b2 = bar((1:N) + 0.2, univ_bh,  0.35, 'FaceColor', [0.85 0.35 0.35]);
    set(gca, 'XTick', 1:N, 'XTickLabel', labels, 'XTickLabelRotation', 20, 'FontSize', 9);
    ylabel('Cumulative Return (%)');
    title('Per-Universe Net Return vs B&H', 'FontSize', 13);
    legend([b1 b2], {'Net Strategy', 'B&H'}, 'Location', 'best');
    yline(0, 'k-', 'LineWidth', 0.8, 'HandleVisibility', 'off');
    grid minor; set(gca, 'GridAlpha', 0.3, 'Color', [0.97 0.97 0.97]); hold off;
    saveas(fig, fullfile(saveDir, 'total_per_universe_returns.png')); close(fig);

    %% Console summary
    fprintf('\n== Total Portfolio  (1/%d each: %s)\n', N, strjoin(labels, ', '));
    fprintf('  Net Cumul. Return   : %+.2f%%\n',  cum_net(end)*100);
    fprintf('  B&H Cumul. Return   : %+.2f%%\n',  cum_bh(end)*100);
    fprintf('  Excess vs B&H       : %+.2f pp\n', excess_pp);
    fprintf('  Strategy Sharpe     : %.4f\n',      shrp_net);
    fprintf('  B&H Sharpe          : %.4f\n',      shrp_bh);
    fprintf('  Max Drawdown        : %.2f%%\n',    max_dd);
    fprintf('==========================================\n');
    fprintf('  [total] Total portfolio plots saved to %s\n', saveDir);
end


%% HELPER - Red-White-Green diverging colormap
function cmap = local_rwg_cmap(n)
    h    = floor(n/2);
    red  = [ones(h,1), linspace(0,1,h)', linspace(0,1,h)'];   % red -> white
    grn  = [linspace(1,0,n-h)', ones(n-h,1), linspace(1,0,n-h)'];  % white -> green
    cmap = [red; grn];
end
