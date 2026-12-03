function gen_portfolio_splits(baseDir)
%GEN_PORTFOLIO_SPLITS  Daily-only and weekly-only aggregate equity curves from cache/.
%   gen_portfolio_splits()   % uses pwd as the project root
    if nargin < 1 || isempty(baseDir), baseDir = pwd; end
    out = fullfile(baseDir, 'images', 'comparison');
    if ~exist(out, 'dir'), mkdir(out); end

    ld = @(tag) struct2cell(load(fullfile(baseDir, 'cache', ['cache_' tag '.mat'])));
    c = ld('DAX_D');  R_daxd = c{1};
    c = ld('SPMIB');  R_spmi = c{1};
    c = ld('DAX_W');  R_daxw = c{1};
    c = ld('SP500D'); R_sp5d = c{1};
    c = ld('SP500W'); R_sp5w = c{1};

    %% Daily total  (DAX_D + SPMIB + SP500D, 1/3 each)
    daily_R  = {R_daxd, R_spmi, R_sp5d};
    daily_lbl = {'DAX Daily','SPMIB Daily','SP500 Daily'};
    plot_total(daily_R, daily_lbl, 'Daily Universe Portfolio', ...
        fullfile(out,'total_daily_equity.png'), ...
        fullfile(out,'total_daily_drawdown.png'));

    %% Weekly total  (DAX_W + SP500W, 1/2 each)
    weekly_R  = {R_daxw, R_sp5w};
    weekly_lbl = {'DAX Weekly','SP500 Weekly'};
    plot_total(weekly_R, weekly_lbl, 'Weekly Universe Portfolio', ...
        fullfile(out,'total_weekly_equity.png'), ...
        fullfile(out,'total_weekly_drawdown.png'));

    fprintf('Done. Plots saved to %s\n', out);
end

function plot_total(all_R, labels, titleStr, equityFile, ddFile)
    N = numel(all_R);

    all_dates = all_R{1}.Portfolio.Dates;
    for k = 2:N
        all_dates = union(all_dates, all_R{k}.Portfolio.Dates);
    end
    nD = numel(all_dates);

    net_mat = zeros(nD, N);
    bh_mat  = zeros(nD, N);
    for k = 1:N
        P        = all_R{k}.Portfolio;
        bh_daily = diff(P.BH_EquityCurve);
        [~, ia]  = ismember(P.Dates, all_dates);
        net_mat(ia,k) = P.DailyNetRet;
        bh_mat(ia,k)  = bh_daily;
    end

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
    excess   = (cum_net(end) - cum_bh(end)) * 100;

    ttl = sprintf('%s  |  Net %+.1f%%  B&H %+.1f%%  (%+.1f pp)  Sharpe %.2f', ...
        titleStr, cum_net(end)*100, cum_bh(end)*100, excess, shrp_net);

    %% Equity
    fig = figure('Color','w','Visible','off','Position',[100 100 1050 520]);
    hold on;
    plot(all_dates, cum_net(2:end)*100, 'b-',  'LineWidth', 2.8, ...
        'DisplayName', sprintf('Net Strategy (Sharpe %.2f)', shrp_net));
    plot(all_dates, cum_bh(2:end)*100,  'r--', 'LineWidth', 2.0, ...
        'DisplayName', sprintf('B&H Equal-Weight (Sharpe %.2f)', shrp_bh));
    yline(0,'k--','LineWidth',0.8,'HandleVisibility','off');
    xlabel('Date'); ylabel('Cumulative Return (%)');
    title(ttl, 'FontSize', 12, 'Interpreter', 'none');
    legend('Location','best'); grid minor;
    set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]); hold off;
    saveas(fig, equityFile); close(fig);

    %% Drawdown
    fig = figure('Color','w','Visible','off','Position',[100 100 1050 400]);
    area(all_dates, drawdn(2:end), 'FaceColor',[0.85 0.20 0.20],'FaceAlpha',0.45, ...
        'EdgeColor',[0.65 0.10 0.10],'LineWidth',0.8);
    xlabel('Date'); ylabel('Drawdown (%)');
    title(sprintf('%s  |  Max Drawdown %.1f%%', titleStr, max_dd), ...
        'FontSize',12,'Interpreter','none');
    grid minor; set(gca,'GridAlpha',0.3,'Color',[0.97 0.97 0.97]);
    saveas(fig, ddFile); close(fig);
    fprintf('  Saved: %s\n', equityFile);
end
