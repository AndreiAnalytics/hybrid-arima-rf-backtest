function Results = GBTTrading(dataType, adress, fname, fname2, trainFrac, plotparam, ...
                               nTreesGrid, learnRateGrid, maxSplitsGrid, boostMethod, K)
%% GBTTrading  -  Static train/test split Gradient Boosted Trees classifier
%
% SYNTAX
%   Results = GBTTrading(dataType, adress, fname, fname2)
%   Results = GBTTrading(dataType, adress, fname, fname2, trainFrac, plotparam)
%   Results = GBTTrading(dataType, adress, fname, fname2, trainFrac, plotparam, ...
%                        nTreesGrid, learnRateGrid, maxSplitsGrid, boostMethod, K)
%
% DESCRIPTION
%   Loads OHLCV data, engineers 25-28 technical indicators, and fits a
%   Gradient Boosted Trees ensemble (fitcensemble) for binary direction
%   classification (UP=+1, DOWN=-1).
%
%   The best combination of (nTrees, LearnRate, MaxNumSplits) is selected
%   via forward-chaining blocked cross-validation maximising directional
%   accuracy.  The final model is retrained on the full training set and
%   evaluated on the held-out test window.
%
%   NOTE: GBT (tree-based) does NOT require feature standardisation.
%
% INPUTS
%   dataType      : 1 = CSV (SPMIB Mid Cap, with Volume)
%                   2 = MAT (DAX 30 daily or weekly, no Volume)
%                   3 = Simulated AR(1) price series
%   adress        : folder path string
%   fname         : file name string (unused for dataType==3)
%   fname2        : display name used in titles and printed output
%   trainFrac     : fraction of clean rows used for training  (default 0.7)
%   plotparam     : 1 = generate all figures (default), 0 = silent/batch mode
%   nTreesGrid    : boosting rounds to search  (default [50,100,200,300])
%   learnRateGrid : shrinkage values to search  (default [0.01,0.05,0.10])
%   maxSplitsGrid : max splits per weak learner (default [1,2,4])
%                   maxSplits=1 -> decision stump (most regularised)
%   boostMethod   : ensemble method string (default 'GentleBoost')
%                   options: 'GentleBoost' | 'AdaBoostM1' | 'LogitBoost'
%   K             : number of blocked CV folds  (default 10)
%
% OUTPUTS
%   Results : struct with fields
%     .Symbol      - fname2
%     .TrainAcc    - in-sample accuracy  (fraction)
%     .TestAcc     - OOS accuracy        (fraction)
%     .F1          - F1-score on test set
%     .AUC         - area under ROC curve
%     .GrossPnL    - mean gross PnL across h entry points  (€)
%     .NetPnL      - mean net   PnL across h entry points  (€)
%     .BestNTrees  - selected number of boosting rounds
%     .BestLR      - selected learning rate
%     .BestMS      - selected MaxNumSplits
%     .FeatImp     - [1 x nFeat] predictor importance vector
%     .FeatNames   - cell array of feature name strings
%
% EXAMPLE
%   r = GBTTrading(1, '/data/SPMIB/', 'MOL.MI.csv', 'MOL.MI');
%   r = GBTTrading(2, '/data/DAX/',   'BMW_Daily.mat', 'BMW', 0.7, 0, ...
%                  [100,200], [0.05,0.10], [1,2], 'GentleBoost', 5);
%
% See also: GBTTradingWalkForward, RandomForestTrading, LSTMTrading

    %% ---- defaults --------------------------------------------------------
    if nargin < 5  || isempty(trainFrac),     trainFrac     = 0.7;                    end
    if nargin < 6  || isempty(plotparam),     plotparam     = 1;                      end
    if nargin < 7  || isempty(nTreesGrid),    nTreesGrid    = [50, 100, 200, 300];    end
    if nargin < 8  || isempty(learnRateGrid), learnRateGrid = [0.01, 0.05, 0.10];     end
    if nargin < 9  || isempty(maxSplitsGrid), maxSplitsGrid = [1, 2, 4];              end
    if nargin < 10 || isempty(boostMethod),   boostMethod   = 'GentleBoost';          end
    if nargin < 11 || isempty(K),             K             = 10;                     end

    rng(1234);

    %% ---- fixed settings --------------------------------------------------
    annualizeScale = sqrt(252);
    h   = 5;   % holding period (bars)
    PaE = h;   % Purging & Embargo gap between train and test
    commission  = 0.001;   % € per share per side
    spread_bps  = 1;       % half bid-ask spread in bps per side

    %% ---- load data -------------------------------------------------------
    T = local_load_data(dataType, adress, fname);

    %% ---- target ----------------------------------------------------------
    Close    = T.Close;
    ret_d    = [NaN; diff(Close)./Close(1:end-1)];
    ret_h    = [Close(1+h:end)-Close(1:end-h); NaN(h,1)];
    logP     = log(Close);
    logRet_h = [logP(1+h:end)-logP(1:end-h); NaN(h,1)];
    y        = sign(logRet_h);  y(y==0) = -1;   % UP=+1, DOWN=-1

    %% ---- features --------------------------------------------------------
    [X, featNames] = build_features(T, dataType, ret_d, annualizeScale);

    %% ---- clean & split ---------------------------------------------------
    bad = any(~isfinite([X y]), 2);
    X(bad,:) = [];  y(bad) = [];  ret_h(bad) = [];
    dates      = T.Date(~bad);
    CloseClean = Close(~bad);

    n      = size(X, 1);
    nFeat  = size(X, 2);
    nTrain = floor(trainFrac * n);

    Xtr      = X(1:nTrain, :);           ytr      = y(1:nTrain);
    Xte      = X(nTrain+PaE+1:end, :);   yte      = y(nTrain+PaE+1:end);
    ret_h_te = ret_h(nTrain+PaE+1:end);
    datesTe  = dates(nTrain+PaE+1:end);
    CleanTe  = CloseClean(nTrain+PaE+1:end);

    % NOTE: GBT is tree-based - no standardisation required.

    %% ---- blocked CV: nTrees x LearnRate x MaxSplits ----------------------
    nTr       = numel(ytr);
    foldSize  = floor(nTr / K);
    foldStart = 1 + (0:K-1)*foldSize;
    foldEnd   = [foldStart(2:end)-1, nTr];

    bestDirAcc = -Inf;
    bestNTrees = nTreesGrid(1);
    bestLR     = learnRateGrid(1);
    bestMS     = maxSplitsGrid(1);

    fprintf('\n--- Blocked CV: GBT [%s] (%s) ---\n', boostMethod, fname2);

    for ni = 1:numel(nTreesGrid)
      for lri = 1:numel(learnRateGrid)
        for msi = 1:numel(maxSplitsGrid)
            nT = nTreesGrid(ni);
            lr = learnRateGrid(lri);
            ms = maxSplitsGrid(msi);
            dirF = nan(K, 1);

            for k = 1:K
                vIdx = foldStart(k):foldEnd(k);
                tIdx = 1:(foldStart(k)-PaE-1);
                if numel(tIdx) < 30; continue; end
                Xk = Xtr(tIdx,:);  yk = ytr(tIdx);
                Xv = Xtr(vIdx,:);  yv = ytr(vIdx);
                if numel(unique(yk)) < 2; continue; end
                try
                    t_templ = templateTree('MaxNumSplits', ms, 'Reproducible', true);
                    mdl = fitcensemble(Xk, yk, ...
                        'Method',            boostMethod, ...
                        'NumLearningCycles', nT, ...
                        'Learners',          t_templ, ...
                        'LearnRate',         lr, ...
                        'ClassNames',        [-1; 1]);
                    yhatv    = predict(mdl, Xv);
                    dirF(k)  = mean(yhatv == yv, 'omitnan');
                catch
                    dirF(k) = NaN;
                end
            end

            cvDA = mean(dirF, 'omitnan');
            if cvDA > bestDirAcc
                bestDirAcc = cvDA;
                bestNTrees = nT;  bestLR = lr;  bestMS = ms;
            end
        end
      end
    end

    fprintf('>>> Selected: nTrees=%d | LR=%.2f | MaxSplits=%d | CV DirAcc=%.4f\n', ...
        bestNTrees, bestLR, bestMS, bestDirAcc);

    %% ---- final model -----------------------------------------------------
    t_templ_f = templateTree('MaxNumSplits', bestMS, 'Reproducible', true);
    mdlFinal  = fitcensemble(Xtr, ytr, ...
        'Method',            boostMethod, ...
        'NumLearningCycles', bestNTrees, ...
        'Learners',          t_templ_f, ...
        'LearnRate',         bestLR, ...
        'ClassNames',        [-1; 1]);

    %% ---- OOS evaluation --------------------------------------------------
    [yhat_tr, ~]    = predict(mdlFinal, Xtr);
    [yhat_te, sc_te] = predict(mdlFinal, Xte);

    % P(UP): sigmoid on raw score (fitPosterior not supported for fitcensemble)
    classOrder = mdlFinal.ClassNames;
    upCol      = find(classOrder == 1);  if isempty(upCol); upCol = 2; end
    prob_up_te = 1 ./ (1 + exp(-sc_te(:, upCol)));

    acc_tr = mean(yhat_tr == ytr, 'omitnan');
    acc_te = mean(yhat_te == yte, 'omitnan');

    TP = sum(yhat_te == 1  & yte == 1);
    TN = sum(yhat_te == -1 & yte == -1);
    FP = sum(yhat_te == 1  & yte == -1);
    FN = sum(yhat_te == -1 & yte == 1);

    precision = TP / max(TP+FP, 1);
    recall    = TP / max(TP+FN, 1);
    f1        = 2*precision*recall / max(precision+recall, eps);

    % AUC
    yte_bin       = double(yte == 1);
    [~, sIdx]     = sort(prob_up_te, 'descend');
    lbls          = yte_bin(sIdx);
    nPos = sum(yte_bin);  nNeg = numel(yte_bin) - nPos;
    TPR  = [0; cumsum(lbls)   / max(nPos, 1)];
    FPR  = [0; cumsum(1-lbls) / max(nNeg, 1)];
    AUC  = trapz(FPR, TPR);

    %% ---- feature importance ----------------------------------------------
    featImp            = predictorImportance(mdlFinal);
    [sortedImp, srtIdx] = sort(featImp, 'descend');

    %% ---- loss curves per boosting round ----------------------------------
    trainLoss = loss(mdlFinal, Xtr, ytr, 'Mode', 'cumulative');
    testLoss  = loss(mdlFinal, Xte, yte, 'Mode', 'cumulative');

    %% ---- print -----------------------------------------------------------
    fprintf('\n--- Classification Performance (GBT - %s) ---\n', boostMethod);
    fprintf('nTrees         : %d\n',   bestNTrees);
    fprintf('LearnRate      : %.2f\n', bestLR);
    fprintf('MaxNumSplits   : %d\n',   bestMS);
    fprintf('Train Accuracy : %.2f%%\n', 100*acc_tr);
    fprintf('Test  Accuracy : %.2f%%\n', 100*acc_te);
    fprintf('F1-score  (UP) : %.4f\n',   f1);
    fprintf('AUC            : %.4f\n',   AUC);

    %% ---- PnL with transaction costs --------------------------------------
    CleanTe = CleanTe(1:numel(yhat_te));
    nYhat   = numel(yhat_te);
    cum_gross_all = cell(h,1);  cum_net_all = cell(h,1);
    gross_ends = zeros(h,1);    net_ends    = zeros(h,1);
    total_costs = zeros(h,1);   n_trades_all = zeros(h,1);

    for ei = 1:h
        idx_i    = ei:h:nYhat;
        sig_i    = double(yhat_te(idx_i));
        pnl_i    = sig_i .* ret_h_te(idx_i);
        cost_i   = 2*(commission + (spread_bps/1e4)*CleanTe(idx_i));
        net_i    = pnl_i - cost_i;
        cum_gross_all{ei} = [0; cumsum(pnl_i(1:end-1), 'omitnan')];
        cum_net_all{ei}   = [0; cumsum(net_i(1:end-1),  'omitnan')];
        gross_ends(ei)    = cum_gross_all{ei}(end);
        net_ends(ei)      = cum_net_all{ei}(end);
        total_costs(ei)   = sum(cost_i, 'omitnan');
        n_trades_all(ei)  = numel(idx_i);
    end
    tradeIdx = 1:h:nYhat;
    bh_te    = [0; CleanTe(tradeIdx(2:end)) - CleanTe(tradeIdx(1))];

    fprintf('\n--- Transaction Costs (mean across %d entry points) ---\n', h);
    fprintf('Avg trades : %.1f | Avg cost : %.4f €\n', mean(n_trades_all), mean(total_costs));
    fprintf('Gross P&L  : %.4f ± %.4f €\n', mean(gross_ends), std(gross_ends));
    fprintf('Net   P&L  : %.4f ± %.4f €\n', mean(net_ends),   std(net_ends));

    %% ---- plots -----------------------------------------------------------
    if plotparam
        % 1) Loss curve
        figure('Name', sprintf('GBT Loss - %s', fname2));
        plot(1:bestNTrees, trainLoss, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Train'); hold on;
        plot(1:bestNTrees, testLoss,  'r-', 'LineWidth', 1.5, 'DisplayName', 'Test');
        xlabel('Boosting Round'); ylabel('Classification Error');
        title(sprintf('GBT Loss - %s (%s, LR=%.2f, MS=%d)', fname2, boostMethod, bestLR, bestMS), 'FontSize', 13);
        legend('Location', 'northeast'); grid minor;

        % 2) Feature importance
        nShow = min(15, nFeat);
        figure('Name', sprintf('GBT FeatImp - %s', fname2));
        barh(fliplr(sortedImp(1:nShow)));
        set(gca, 'YTick', 1:nShow, 'YTickLabel', fliplr(featNames(srtIdx(1:nShow))));
        xlabel('Predictor Importance');
        title(sprintf('Feature Importance - GBT %s (nT=%d)', fname2, bestNTrees), 'FontSize', 13);
        grid minor;

        % 3) P(UP)
        figure('Name', sprintf('P(UP) GBT - %s', fname2));
        plot(datesTe, prob_up_te, 'b-', 'LineWidth', 1.0); hold on;
        yline(0.5, 'r--', 'LineWidth', 1.2);
        ylabel('P(UP)'); xlabel('Date');
        title(sprintf('P(UP) Test Period - GBT %s', fname2), 'FontSize', 13); grid minor;

        % 4) Equity curve
        plot_pnl(cum_gross_all, cum_net_all, bh_te, h, ...
            sprintf('OOS P&L - GBT %s (%d entry pts)', fname2, h));

        % 5) Confusion matrix
        figure('Name', sprintf('Confusion GBT - %s', fname2));
        confMat = [TP, FN; FP, TN];  imagesc(confMat);  colorbar;
        set(gca, 'XTick', [1 2], 'XTickLabel', {'Pred UP','Pred DOWN'}, ...
                 'YTick', [1 2], 'YTickLabel', {'Actual UP','Actual DOWN'});
        title(sprintf('Confusion Matrix - GBT %s', fname2), 'FontSize', 13);
        for i=1:2; for j=1:2
            text(j,i,num2str(confMat(i,j)),'HorizontalAlignment','center','FontSize',14,'FontWeight','bold');
        end; end

        % 6) ROC
        figure('Name', sprintf('ROC GBT - %s', fname2));
        plot(FPR, TPR, 'b-', 'LineWidth', 2.2); hold on;
        plot([0 1], [0 1], 'r--', 'LineWidth', 1.4);
        xlabel('FPR'); ylabel('TPR');
        title(sprintf('ROC - GBT %s | AUC=%.4f', fname2, AUC), 'FontSize', 13);
        legend(sprintf('Model (AUC=%.4f)', AUC), 'Random', 'Location', 'southeast'); grid minor;
    end

    %% ---- output struct ---------------------------------------------------
    Results.Symbol     = fname2;
    Results.TrainAcc   = acc_tr;
    Results.TestAcc    = acc_te;
    Results.F1         = f1;
    Results.AUC        = AUC;
    Results.GrossPnL   = mean(gross_ends);
    Results.NetPnL     = mean(net_ends);
    Results.BestNTrees = bestNTrees;
    Results.BestLR     = bestLR;
    Results.BestMS     = bestMS;
    Results.FeatImp    = featImp;
    Results.FeatNames  = featNames;

end  % GBTTrading

%% =========================================================================
%% LOCAL HELPER FUNCTIONS
%% =========================================================================

function T = local_load_data(dataType, adress, fname)
% LOCAL_LOAD_DATA  Load OHLCV into a standardised table.
    if dataType == 1
        T = readtable(fullfile(adress, fname));
        T.Date = datetime(T.Date);  T = sortrows(T, "Date");
        T.Volume = double(T.Volume);
        T.Volume(~isfinite(T.Volume) | T.Volume < 0) = 0;
    elseif dataType == 2
        raw  = load(fullfile(adress, fname));
        fn   = fieldnames(raw);
        data = raw.(fn{1});
        Date  = datetime(data(:,1), 'ConvertFrom', 'datenum', 'Format', 'yyyy-MM-dd');
        T = table(Date, data(:,2), data(:,3), data(:,4), data(:,5), ...
            'VariableNames', {'Date','Open','High','Low','Close'});
    else  % simulated
        n = 365*7;
        dates = (datetime("2018-01-01") + caldays(0:n-1))';
        dates(isweekend(dates)) = [];
        n2 = numel(dates);
        phi1=0.15; phi5=0.10; sigma=0.008; mu=0.001*randn;
        r = zeros(n2,1);
        for t = 2:n2
            r5 = 0;  if t > 5; r5 = r(t-5); end
            r(t) = mu + phi1*r(t-1) + phi5*r5 + sigma*randn;
        end
        price  = 100*cumprod(1+r);
        Open   = [price(1); price(1:end-1)] .* (1 + 0.0005*randn(n2,1));
        High   = max([Open price],[],2) .* (1 + abs(0.003*randn(n2,1)));
        Low    = min([Open price],[],2) .* (1 - abs(0.003*randn(n2,1)));
        Volume = round(1e6*abs(1 + 0.1*randn(n2,1)));
        T = table(dates, Open, High, Low, price, Volume, ...
            'VariableNames', {'Date','Open','High','Low','Close','Volume'});
        T.Volume = double(T.Volume);
        T.Volume(~isfinite(T.Volume)|T.Volume < 0) = 0;
    end
end

function [X, featNames] = build_features(T, dataType, ret_d, annualizeScale)
% BUILD_FEATURES  Compute 25 (DAX) or 28 (SPMIB/Sim) technical indicators.
%   Tree-based models (GBT, RF) use raw (unstandardised) features.
    H = T.High;  L = T.Low;  C = T.Close;
    if dataType ~= 2;  V = T.Volume;  end

    lag        = @(x,k) [nan(k,1); x(1:end-k)];
    movstd_nan = @(x,w) movstd(x, [w-1 0], "omitnan");

    SMA10  = movmean(C,[9 0],"omitnan");   SMA20  = movmean(C,[19 0],"omitnan");
    SMA50  = movmean(C,[49 0],"omitnan");  SMA100 = movmean(C,[99 0],"omitnan");
    EMA12  = ema_custom(C, 12);            EMA26  = ema_custom(C, 26);
    MACD_line   = EMA12 - EMA26;
    Signal_line = ema_custom(MACD_line, 9);
    MACD_hist   = MACD_line - Signal_line;
    MOM10  = C ./ lag(C, 10) - 1;
    RSI14  = rsi_wilder(C, 14);
    win    = 14;
    highH  = movmax(H,[win-1 0],"omitnan");
    lowL   = movmin(L,[win-1 0],"omitnan");
    StochK = 100*(C - lowL)  ./ max(highH - lowL, eps);
    StochD = movmean(StochK,[2 0],"omitnan");
    WillR  = -100*(highH - C) ./ max(highH - lowL, eps);
    SMA20b = movmean(C,[19 0],"omitnan");
    STD20  = movstd_nan(C, 20);
    Upper  = SMA20b + 2*STD20;   Lower = SMA20b - 2*STD20;
    BB_pctB  = (C - Lower) ./ max(Upper - Lower, eps);
    BB_width = (Upper - Lower)  ./ max(SMA20b, eps);
    TR    = max([H-L, abs(H-lag(C,1)), abs(L-lag(C,1))], [], 2, 'omitnan');
    ATR14 = movmean(TR,[13 0],"omitnan");
    rvol  = movstd_nan(ret_d, 20) * annualizeScale;
    [ADX14, PDI14, MDI14] = adx_custom(H, L, C, 14);
    LagR1=lag(ret_d,1); LagR2=lag(ret_d,2); LagR5=lag(ret_d,5); LagR10=lag(ret_d,10);

    if dataType ~= 2
        dir = sign(ret_d);  dir(isnan(dir)) = 0;
        OBV_raw   = cumsum(dir.*V,'omitnan');
        OBV_delta = [NaN; diff(OBV_raw)];
        OBV  = movsum(OBV_delta,[19 0],"omitnan") ./ max(movmean(V,[19 0],"omitnan"),eps);
        mfm  = ((C-L)-(H-C)) ./ max(H-L,eps);
        CMF20 = movsum(mfm.*V,[19 0],"omitnan") ./ max(movsum(V,[19 0],"omitnan"),eps);
        VPT   = movsum(V.*ret_d,[19 0],"omitnan") ./ max(movmean(V,[19 0],"omitnan"),eps);
        X = [RSI14,StochK,StochD,WillR,MOM10, ...
             SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1, ...
             EMA12./C-1,EMA26./C-1,MACD_line,Signal_line,MACD_hist, ...
             BB_pctB,BB_width,ATR14./C,rvol, ...
             OBV,CMF20,VPT,PDI14,MDI14,ADX14, ...
             LagR1,LagR2,LagR5,LagR10];
        featNames = {'RSI14','StochK','StochD','WilliamsR','MOM10', ...
            'SMA10rel','SMA20rel','SMA50rel','SMA100rel', ...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist', ...
            'BBpctB','BBwidth','ATR14rel','RollVol20', ...
            'OBV','CMF20','VPT','PlusDI14','MinusDI14','ADX14', ...
            'LagR1','LagR2','LagR5','LagR10'};
    else
        X = [RSI14,StochK,StochD,WillR,MOM10, ...
             SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1, ...
             EMA12./C-1,EMA26./C-1,MACD_line,Signal_line,MACD_hist, ...
             BB_pctB,BB_width,ATR14./C,rvol, ...
             PDI14,MDI14,ADX14,LagR1,LagR2,LagR5,LagR10];
        featNames = {'RSI14','StochK','StochD','WilliamsR','MOM10', ...
            'SMA10rel','SMA20rel','SMA50rel','SMA100rel', ...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist', ...
            'BBpctB','BBwidth','ATR14rel','RollVol20', ...
            'PlusDI14','MinusDI14','ADX14','LagR1','LagR2','LagR5','LagR10'};
    end
end

function plot_pnl(cga, cna, bh, h, ttl)
% PLOT_PNL  Equity curve with entry-point envelope.
    rl = numel(cga{1});
    mg = NaN(rl,h);  mn = NaN(rl,h);
    for ei=1:h
        lg = numel(cga{ei});  xi = linspace(1,lg,rl);
        mg(:,ei) = interp1(1:lg, cga{ei}, xi);
        mn(:,ei) = interp1(1:lg, cna{ei}, xi);
    end
    xax = 1:rl;
    ec  = [1 .35 .35; 1 .75 .10; .20 1 .40; 0 .85 1; .85 .40 1];
    clrG=[.20 1 .40]; clrN=[0 .85 1]; clrB=[1 .40 1];
    figure('Name','OOS PnL');
    fill([xax fliplr(xax)],[max(mg,[],2); flipud(min(mg,[],2))]', clrG,'FaceAlpha',.10,'EdgeColor','none'); hold on;
    fill([xax fliplr(xax)],[max(mn,[],2); flipud(min(mn,[],2))]', clrN,'FaceAlpha',.10,'EdgeColor','none');
    hL=gobjects(h,1);
    for ei=1:h; hL(ei)=plot(xax,mg(:,ei),'Color',[ec(ei,:) .7],'LineWidth',1); end
    hG=plot(xax,mean(mg,2,'omitnan'),'Color',clrG,'LineWidth',2.8);
    hN=plot(xax,mean(mn,2,'omitnan'),'Color',clrN,'LineWidth',2.8);
    bhr=interp1(1:numel(bh),bh,linspace(1,numel(bh),rl));
    hB=plot(xax,bhr,'-','Color',clrB,'LineWidth',2);
    yline(0,'k--');
    eL=arrayfun(@(i)sprintf('Gross entry %d',i),1:h,'UniformOutput',false);
    legend([hL;hG;hN;hB],[eL, ...
        sprintf('Gross mean (%.2f€)',mean(mg(end,:),'omitnan')), ...
        sprintf('Net   mean (%.2f€)',mean(mn(end,:),'omitnan')), ...
        sprintf('Buy & Hold (%.2f€)',bhr(end))],'Location','best','Color','none');
    grid minor;  ylabel('Cum PnL (€)');  xlabel('Trade index');  title(ttl,'FontSize',13);
end

function e = ema_custom(x, span)
    x=x(:); alpha=2/(span+1); e=nan(size(x));
    i0=find(isfinite(x),1,'first'); if isempty(i0); return; end
    e(i0)=x(i0);
    for t=i0+1:numel(x)
        if ~isfinite(x(t)); e(t)=e(t-1); else; e(t)=alpha*x(t)+(1-alpha)*e(t-1); end
    end
end

function r = rsi_wilder(C, n)
    C=C(:); d=[NaN;diff(C)]; up=max(d,0); dn=max(-d,0);
    r=100-100./(1+wilder_smooth(up,n)./max(wilder_smooth(dn,n),eps));
end

function s = wilder_smooth(x, n)
    x=x(:); s=nan(size(x)); if numel(x)<n; return; end
    s(n)=mean(x(1:n),'omitnan');
    for t=n+1:numel(x); s(t)=(s(t-1)*(n-1)+x(t))/n; end
end

function [ADX, plusDI, minusDI] = adx_custom(H, L, C, n)
    H=H(:); L=L(:); C=C(:);
    dH=[NaN;diff(H)]; dL=[NaN;diff(L)];
    plusDM  = (dH>dL).*max(dH,0);
    minusDM = (dL>dH).*max(-dL,0);
    Cp  = [NaN; C(1:end-1)];
    TR  = max([H-L, abs(H-Cp), abs(L-Cp)], [], 2, 'omitnan');
    TRs = wilder_smooth(fillmissing(TR,'previous'), n);
    plusDI  = 100*wilder_smooth(fillmissing(plusDM, 'constant',0), n)./max(TRs,eps);
    minusDI = 100*wilder_smooth(fillmissing(minusDM,'constant',0), n)./max(TRs,eps);
    DX  = 100*abs(plusDI-minusDI)./max(plusDI+minusDI,eps);
    ADX = wilder_smooth(fillmissing(DX,'constant',0), n);
end
