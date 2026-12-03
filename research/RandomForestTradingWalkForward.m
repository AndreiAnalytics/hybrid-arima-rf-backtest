function Results = RandomForestTradingWalkForward(dataType, adress, fname, fname2, ...
                                                   trainWindow, testWindow, h, plotparam, ...
                                                   nTreesGrid, minLeafGrid, K, ...
                                                   fixedNTrees, fixedMinLeaf)
%% RandomForestTradingWalkForward  -  Rolling walk-forward Random Forest classifier
%
% SYNTAX
%   Results = RandomForestTradingWalkForward(dataType, adress, fname, fname2)
%   Results = RandomForestTradingWalkForward(dataType, adress, fname, fname2, ...
%                 trainWindow, testWindow, h, plotparam, nTreesGrid, minLeafGrid, K)
%   Results = RandomForestTradingWalkForward(dataType, adress, fname, fname2, ...
%                 trainWindow, testWindow, h, plotparam, nTreesGrid, minLeafGrid, K, ...
%                 fixedNTrees, fixedMinLeaf)
%
% DESCRIPTION
%   Rolling walk-forward Random Forest (TreeBagger) classification.
%   Per block: best (nTrees, MinLeafSize) chosen via forward-chaining blocked
%   CV maximising directional accuracy.  Final model uses OOB prediction and
%   OOB permutation importance.  Feature importance is averaged across blocks.
%
%   Tree-based model: NO feature standardisation required.
%   parfor-compatible: TreeBagger is thread-safe.
%
% HYPERPARAMETER OVERRIDE
%   fixedNTrees / fixedMinLeaf - if non-empty, CV grid search is collapsed to
%   that single value (effectively skipping search for that parameter).
%   Both can be set simultaneously to fix the full configuration per block.
%   Useful for speed, ablation, or re-running with a known-good setup.
%
% INPUTS
%   dataType     : 1=CSV (SPMIB), 2=MAT (DAX), 3=Simulated
%   adress       : folder path
%   fname        : filename
%   fname2       : display name
%   trainWindow  : bars per training block    (default 252 daily / 152 weekly)
%   testWindow   : bars per test block        (default 63  daily / 56  weekly)
%   h            : holding period + PaE gap   (default 5   daily / 4   weekly)
%   plotparam    : 1=figures (default), 0=silent
%   nTreesGrid   : tree count grid for CV     (default [50,100,200])
%   minLeafGrid  : MinLeafSize grid for CV    (default [1,5,10,20])
%                  Larger values -> shallower trees -> less overfit, faster
%   K            : CV folds                   (default 10)
%   fixedNTrees  : scalar override for nTrees (default [], use CV)
%   fixedMinLeaf : scalar override for MinLeafSize (default [], use CV)
%
% OUTPUTS
%   Results : struct with fields
%     .Symbol, .Model, .TF
%     .DirAcc      - OOS directional accuracy (%)
%     .F1, .AUC
%     .GrossPnL, .NetPnL, .Sharpe
%     .OOB_mean    - mean OOB error across blocks
%     .NTrees_used - [nBlocks x 1] nTrees per block
%     .MLeaf_used  - [nBlocks x 1] MinLeafSize per block
%     .FeatImp_mean, .FeatNames
%
% EXAMPLE - original behaviour
%   r = RandomForestTradingWalkForward(2, '/data/DAX/', 'BMW_Weekly.mat', 'BMW');
%
% EXAMPLE - fix both hyperparameters
%   r = RandomForestTradingWalkForward(1, '/data/SPMIB/', 'MOL.MI.csv', 'MOL.MI', ...
%         252, 63, 5, 0, [], [], 10, 200, 5);
%
% See also: RandomForestTrading, GBTTradingWalkForward, LSTMTradingWalkForward

    rng(4321);

    %% ---- auto-detect TF -------------------------------------------------
    if contains(lower(fname), 'weekly')
        TF = 'Weekly';  annualizeScale = sqrt(52);
        defaultTrain=152;  defaultTest=56;  defaultH=4;
    else
        TF = 'Daily';   annualizeScale = sqrt(252);
        defaultTrain=252;  defaultTest=63;  defaultH=5;
    end

    %% ---- defaults -------------------------------------------------------
    if nargin < 5  || isempty(trainWindow),  trainWindow  = defaultTrain;         end
    if nargin < 6  || isempty(testWindow),   testWindow   = defaultTest;          end
    if nargin < 7  || isempty(h),            h            = defaultH;             end
    if nargin < 8  || isempty(plotparam),    plotparam    = 1;                    end
    if nargin < 9  || isempty(nTreesGrid),   nTreesGrid   = [50, 100, 200];       end
    if nargin < 10 || isempty(minLeafGrid),  minLeafGrid  = [1, 5, 10, 20];      end
    if nargin < 11 || isempty(K),            K            = 10;                   end
    if nargin < 12,  fixedNTrees  = [];  end
    if nargin < 13,  fixedMinLeaf = [];  end

    PaE          = h;
    commission   = 0.001;
    spread_bps   = 1;
    minObsNeeded = trainWindow + PaE + testWindow + 150;

    % Collapse grid to fixed value if override supplied
    if ~isempty(fixedNTrees);    nTreesGrid  = fixedNTrees;   end
    if ~isempty(fixedMinLeaf);   minLeafGrid = fixedMinLeaf;  end

    %% ---- load -----------------------------------------------------------
    T = local_load_data(dataType, adress, fname);
    if height(T) < minObsNeeded
        error('RF WF SKIP: Not enough rows (%d). Need ~%d for %s.', ...
              height(T), minObsNeeded, fname2);
    end

    %% ---- target ---------------------------------------------------------
    Close    = T.Close;
    ret_d    = [NaN; diff(Close)./Close(1:end-1)];
    ret_h    = [Close(1+h:end)-Close(1:end-h); NaN(h,1)];
    logP     = log(Close);
    logRet_h = [logP(1+h:end)-logP(1:end-h); NaN(h,1)];
    y        = sign(logRet_h);  y(y==0) = -1;

    %% ---- features -------------------------------------------------------
    [X, featNames] = build_features(T, dataType, ret_d, annualizeScale);

    %% ---- clean ----------------------------------------------------------
    bad        = any(~isfinite([X y]),2);
    X(bad,:)   = [];  y(bad) = [];  ret_h(bad) = [];
    dates      = T.Date(~bad);
    CloseClean = Close(~bad);
    nObs       = size(X,1);
    nFeat      = size(X,2);

    %% ---- blocks ---------------------------------------------------------
    blocks = {};
    i0     = trainWindow;
    while (i0+PaE+testWindow) <= nObs
        blocks{end+1} = struct( ...
            'tr',(i0-trainWindow+1):i0, ...
            'te',(i0+PaE+1):(i0+PaE+testWindow)); %#ok<AGROW>
        i0 = i0+testWindow;
    end
    nBlocks = numel(blocks);
    fprintf('\n--- RF Walk-Forward [%s | %s] ---\n', fname2, TF);
    fprintf('Blocks: %d  |  train=%d  test=%d  h=%d  K=%d\n', ...
        nBlocks, trainWindow, testWindow, h, K);
    if ~isempty(fixedNTrees)||~isempty(fixedMinLeaf)
        fprintf('Fixed params: nTrees=%s  MinLeaf=%s\n', ...
            num2str(nTreesGrid), num2str(minLeafGrid));
    end

    %% ---- storage --------------------------------------------------------
    res_pred   = cell(nBlocks,1);
    res_actual = cell(nBlocks,1);
    res_ret    = cell(nBlocks,1);
    res_te     = cell(nBlocks,1);
    res_scores = cell(nBlocks,1);
    res_imp    = zeros(nBlocks, nFeat);
    res_ntrees = nan(nBlocks,1);
    res_mleaf  = nan(nBlocks,1);
    res_oob    = nan(nBlocks,1);

    %% ---- parfor loop ----------------------------------------------------
    if isempty(gcp('nocreate'))
        try; parpool('local', min(4, nBlocks)); catch; end
    end

    parfor b = 1:nBlocks
        tr = blocks{b}.tr;  te = blocks{b}.te;
        Xtr_b = X(tr,:);  ytr_b = y(tr);
        Xte_b = X(te,:);  yte_b = y(te);

        nTr_b     = numel(ytr_b);
        foldSize  = floor(nTr_b/K);
        foldStart = 1+(0:K-1)*foldSize;
        foldEnd   = [foldStart(2:end)-1, nTr_b];

        bestDA_b = -Inf;
        bestNT_b = nTreesGrid(1);
        bestML_b = minLeafGrid(1);

        for ni = 1:numel(nTreesGrid)
          for li = 1:numel(minLeafGrid)
            nT = nTreesGrid(ni);  ml = minLeafGrid(li);
            dirF = nan(K,1);

            for k = 1:K
                vIdx = foldStart(k):foldEnd(k);
                tIdx = 1:(foldStart(k)-PaE-1);
                if numel(tIdx)<30; continue; end
                Xk = Xtr_b(tIdx,:);  yk = ytr_b(tIdx);
                Xv = Xtr_b(vIdx,:);  yv = ytr_b(vIdx);
                if numel(unique(yk))<2; continue; end
                try
                    mdl = TreeBagger(nT, Xk, yk, ...
                        'Method','classification', ...
                        'MinLeafSize',ml, ...
                        'OOBPrediction','off', ...
                        'NumPrint',0);
                    yhatv   = str2double(predict(mdl, Xv));
                    dirF(k) = mean(yhatv==yv,'omitnan');
                catch
                    dirF(k) = NaN;
                end
            end

            cvDA = mean(dirF,'omitnan');
            if cvDA > bestDA_b
                bestDA_b = cvDA;  bestNT_b = nT;  bestML_b = ml;
            end
          end
        end

        res_ntrees(b) = bestNT_b;
        res_mleaf(b)  = bestML_b;

        % Final model - OOB on for importance + error tracking
        mdlF = TreeBagger(bestNT_b, Xtr_b, ytr_b, ...
            'Method','classification', ...
            'MinLeafSize',bestML_b, ...
            'OOBPrediction','on', ...
            'OOBPredictorImportance','on', ...
            'NumPrint',0);

        oobE_b         = oobError(mdlF);
        res_oob(b)     = oobE_b(end);
        res_imp(b,:)   = mdlF.OOBPermutedPredictorDeltaError;

        [yhat_cell, sc_b] = predict(mdlF, Xte_b);
        yhat_b   = str2double(yhat_cell);
        classOrd = str2double(mdlF.ClassNames);
        upC      = find(classOrd==1);  if isempty(upC); upC=2; end

        res_scores{b} = sc_b(:, upC);
        res_pred{b}   = yhat_b;
        res_actual{b} = yte_b;
        res_ret{b}    = ret_h(te);
        res_te{b}     = te;

        fprintf('Block %d/%d | nT=%d MinLeaf=%d | OOB=%.4f | CV DirAcc=%.4f\n', ...
            b, nBlocks, bestNT_b, bestML_b, res_oob(b), bestDA_b);
    end

    %% ---- collect --------------------------------------------------------
    oos_pred   = nan(nObs,1);
    oos_actual = nan(nObs,1);
    oos_scores = nan(nObs,1);
    retall     = [];
    teAll      = [];

    for b = 1:nBlocks
        te = blocks{b}.te;
        oos_pred(te)   = res_pred{b};
        oos_actual(te) = res_actual{b};
        oos_scores(te) = res_scores{b};
        retall         = [retall; res_ret{b}]; %#ok<AGROW>
        teAll          = [teAll,  res_te{b}];  %#ok<AGROW>
    end

    featImp_mean = mean(res_imp,1);
    featImp_mean = featImp_mean / max(sum(featImp_mean),eps);
    [sortedImp, sortIdx] = sort(featImp_mean,'descend');

    %% ---- evaluation -----------------------------------------------------
    teAll  = teAll(:);
    yhat   = oos_pred(teAll);
    ytrue  = oos_actual(teAll);
    acc_te = mean(yhat==ytrue,'omitnan');

    TP=sum(yhat==1 &ytrue==1);  TN=sum(yhat==-1&ytrue==-1);
    FP=sum(yhat==1 &ytrue==-1); FN=sum(yhat==-1&ytrue==1);
    precision=TP/max(TP+FP,1); recall=TP/max(TP+FN,1);
    f1=2*precision*recall/max(precision+recall,eps);

    prob_wf  = oos_scores(teAll);
    yte_bin  = double(ytrue==1);
    [~,sIdx] = sort(prob_wf,'descend');  lbls=yte_bin(sIdx);
    nPos=sum(yte_bin); nNeg=numel(yte_bin)-nPos;
    TPR=[0;cumsum(lbls)  /max(nPos,1)];
    FPR=[0;cumsum(1-lbls)/max(nNeg,1)];
    AUC=trapz(FPR,TPR);

    fprintf('\n--- OOS Walk-Forward Results (%s | %s) ---\n', fname2, TF);
    fprintf('Test points : %d\n',    numel(ytrue));
    fprintf('Accuracy    : %.2f%%\n', 100*acc_te);
    fprintf('F1-score    : %.4f\n',   f1);
    fprintf('AUC         : %.4f\n',   AUC);
    fprintf('OOB mean    : %.4f\n',   mean(res_oob,'omitnan'));

    fprintf('\nHyperparameter frequency across %d blocks:\n', nBlocks);
    for ni=1:numel(nTreesGrid)
        cnt=sum(res_ntrees==nTreesGrid(ni));
        fprintf('  nTrees=%-4d : %d blocks (%.0f%%)\n',nTreesGrid(ni),cnt,100*cnt/nBlocks);
    end
    for li=1:numel(minLeafGrid)
        cnt=sum(res_mleaf==minLeafGrid(li));
        fprintf('  MinLeaf=%-4d : %d blocks (%.0f%%)\n',minLeafGrid(li),cnt,100*cnt/nBlocks);
    end

    fprintf('\nFeature importance (top 10, mean across blocks):\n');
    for i=1:min(10,nFeat)
        fprintf('  %-14s : %.6f\n',featNames{sortIdx(i)},sortedImp(i));
    end

    %% ---- PnL ------------------------------------------------------------
    CleanTe     = CloseClean(teAll);
    nYhat       = numel(yhat);
    cum_gross_all=cell(h,1); cum_net_all=cell(h,1);
    gross_ends=zeros(h,1);   net_ends=zeros(h,1);
    total_costs=zeros(h,1);  n_trades_all=zeros(h,1);

    for ei=1:h
        idx_i  = ei:h:nYhat;
        pnl_i  = yhat(idx_i).*retall(idx_i);
        cost_i = 2*(commission+(spread_bps/1e4)*CleanTe(idx_i));
        net_i  = pnl_i-cost_i;
        cum_gross_all{ei}=[0;cumsum(pnl_i(1:end-1),'omitnan')];
        cum_net_all{ei}  =[0;cumsum(net_i(1:end-1), 'omitnan')];
        gross_ends(ei)   =cum_gross_all{ei}(end);
        net_ends(ei)     =cum_net_all{ei}(end);
        total_costs(ei)  =sum(cost_i,'omitnan');
        n_trades_all(ei) =numel(idx_i);
    end
    tradeIdx=1:h:nYhat;
    bh_te=[0;CleanTe(tradeIdx(2:end))-CleanTe(tradeIdx(1))];

    sigVec  = yhat;
    retVec  = sigVec.*retall./max(CleanTe,eps);
    costVec = 2*(commission+(spread_bps/1e4))./max(CleanTe,eps);
    netRetV = retVec-costVec;
    shrp    = mean(netRetV,'omitnan')/max(std(netRetV,'omitnan'),eps)*annualizeScale;

    fprintf('\n--- Transaction Costs (mean across %d entry points) ---\n',h);
    fprintf('Avg trades : %.1f  |  Avg cost : %.4f €\n',mean(n_trades_all),mean(total_costs));
    fprintf('Gross P&L  : %.4f ± %.4f €\n',mean(gross_ends),std(gross_ends));
    fprintf('Net   P&L  : %.4f ± %.4f €\n',mean(net_ends),  std(net_ends));
    fprintf('Sharpe     : %.4f\n',shrp);

    %% ---- plots ----------------------------------------------------------
    if plotparam
        % 1) Equity curve
        plot_pnl(cum_gross_all, cum_net_all, bh_te, h, ...
            sprintf('OOS P&L WF - RF %s (%s)', fname2, TF));

        % 2) Confusion matrix
        figure('Name',sprintf('Confusion RF WF - %s',fname2));
        confMat=[TP,FN;FP,TN]; imagesc(confMat); colorbar;
        set(gca,'XTick',[1 2],'XTickLabel',{'Pred UP','Pred DOWN'}, ...
                 'YTick',[1 2],'YTickLabel',{'Actual UP','Actual DOWN'});
        title(sprintf('Confusion Matrix - RF WF %s',fname2),'FontSize',13);
        for i=1:2; for j=1:2
            text(j,i,num2str(confMat(i,j)),'HorizontalAlignment','center','FontSize',14,'FontWeight','bold');
        end; end

        % 3) nTrees per block
        figure('Name',sprintf('RF WF nTrees - %s',fname2));
        bar(res_ntrees); xlabel('Block'); ylabel('nTrees');
        title(sprintf('nTrees per block - %s',fname2),'FontSize',13); grid minor;

        % 4) MinLeaf per block
        figure('Name',sprintf('RF WF MinLeaf - %s',fname2));
        bar(res_mleaf); xlabel('Block'); ylabel('MinLeafSize');
        title(sprintf('MinLeafSize per block - %s',fname2),'FontSize',13); grid minor;

        % 5) OOB error per block
        figure('Name',sprintf('RF WF OOB - %s',fname2));
        plot(1:nBlocks, res_oob,'b-o','MarkerSize',5,'LineWidth',1.4);
        xlabel('Block'); ylabel('OOB Error');
        title(sprintf('OOB Error per block - %s',fname2),'FontSize',13); grid minor;

        % 6) Feature importance
        nShow=min(15,nFeat);
        figure('Name',sprintf('RF WF FeatImp - %s',fname2));
        barh(fliplr(sortedImp(1:nShow)));
        set(gca,'YTick',1:nShow,'YTickLabel',fliplr(featNames(sortIdx(1:nShow))));
        xlabel('Mean OOB Importance (normalised)');
        title(sprintf('Feature Importance (mean WF blocks) - RF %s',fname2),'FontSize',13);
        grid minor;

        % 7) ROC / AUC
        figure('Name',sprintf('ROC RF WF - %s',fname2));
        plot(FPR,TPR,'b-','LineWidth',2.2); hold on;
        plot([0 1],[0 1],'r--','LineWidth',1.4);
        xlabel('False Positive Rate'); ylabel('True Positive Rate');
        title(sprintf('ROC - RF WF %s (%s) | AUC=%.4f',fname2,TF,AUC),'FontSize',13);
        legend(sprintf('Model (AUC=%.4f)',AUC),'Random','Location','southeast');
        grid minor;
    end

    %% ---- output struct --------------------------------------------------
    Results.Symbol       = fname2;
    Results.Model        = 'RF';
    Results.TF           = TF;
    Results.DirAcc       = acc_te*100;
    Results.F1           = f1;
    Results.AUC          = AUC;
    Results.GrossPnL     = mean(gross_ends);
    Results.NetPnL       = mean(net_ends);
    Results.Sharpe       = shrp;
    Results.OOB_mean     = mean(res_oob,'omitnan');
    Results.NTrees_used  = res_ntrees;
    Results.MLeaf_used   = res_mleaf;
    Results.FeatImp_mean = featImp_mean;
    Results.FeatNames    = featNames;

end  % RandomForestTradingWalkForward

%% =========================================================================
%% LOCAL HELPER FUNCTIONS
%% =========================================================================
function T=local_load_data(dataType,adress,fname)
    if dataType==1
        T=readtable(fullfile(adress,fname)); T.Date=datetime(T.Date); T=sortrows(T,"Date");
        T.Volume=double(T.Volume); T.Volume(~isfinite(T.Volume)|T.Volume<0)=0;
    elseif dataType==2
        raw=load(fullfile(adress,fname)); fn=fieldnames(raw); data=raw.(fn{1});
        Date=datetime(data(:,1),'ConvertFrom','datenum','Format','yyyy-MM-dd');
        T=table(Date,data(:,2),data(:,3),data(:,4),data(:,5),'VariableNames',{'Date','Open','High','Low','Close'});
    else
        n=365*7; dates=(datetime("2018-01-01")+caldays(0:n-1))'; dates(isweekend(dates))=[]; n2=numel(dates);
        phi1=0.15; phi5=0.10; sigma=0.008; mu=0.001*randn; r=zeros(n2,1);
        for t=2:n2;r5=0;if t>5;r5=r(t-5);end;r(t)=mu+phi1*r(t-1)+phi5*r5+sigma*randn;end
        p=100*cumprod(1+r); Op=[p(1);p(1:end-1)].*(1+5e-4*randn(n2,1));
        Hi=max([Op p],[],2).*(1+abs(3e-3*randn(n2,1))); Lo=min([Op p],[],2).*(1-abs(3e-3*randn(n2,1)));
        Vo=round(1e6*abs(1+0.1*randn(n2,1)));
        T=table(dates,Op,Hi,Lo,p,Vo,'VariableNames',{'Date','Open','High','Low','Close','Volume'});
        T.Volume=double(T.Volume); T.Volume(~isfinite(T.Volume)|T.Volume<0)=0;
    end
end
function [X,featNames]=build_features(T,dataType,ret_d,annualizeScale)
    H=T.High;L=T.Low;C=T.Close; if dataType~=2;V=T.Volume;end
    lag=@(x,k)[nan(k,1);x(1:end-k)]; movstd_nan=@(x,w)movstd(x,[w-1 0],"omitnan");
    SMA10=movmean(C,[9 0],"omitnan"); SMA20=movmean(C,[19 0],"omitnan");
    SMA50=movmean(C,[49 0],"omitnan"); SMA100=movmean(C,[99 0],"omitnan");
    EMA12=ema_custom(C,12); EMA26=ema_custom(C,26); ML=EMA12-EMA26;
    SigL=ema_custom(ML,9); MH=ML-SigL;
    MOM10=C./lag(C,10)-1; RSI14=rsi_wilder(C,14);
    hH=movmax(H,[13 0],"omitnan"); lL=movmin(L,[13 0],"omitnan");
    SK=100*(C-lL)./max(hH-lL,eps); SD=movmean(SK,[2 0],"omitnan"); WR=-100*(hH-C)./max(hH-lL,eps);
    SMA20b=movmean(C,[19 0],"omitnan"); STD20=movstd_nan(C,20); Up=SMA20b+2*STD20; Lo2=SMA20b-2*STD20;
    BBp=(C-Lo2)./max(Up-Lo2,eps); BBw=(Up-Lo2)./max(SMA20b,eps);
    TR=max([H-L,abs(H-lag(C,1)),abs(L-lag(C,1))],[],2,'omitnan'); ATR14=movmean(TR,[13 0],"omitnan");
    rv=movstd_nan(ret_d,20)*annualizeScale; [ADX14,PDI,MDI]=adx_custom(H,L,C,14);
    LR1=lag(ret_d,1);LR2=lag(ret_d,2);LR5=lag(ret_d,5);LR10=lag(ret_d,10);
    if dataType~=2
        dv=sign(ret_d);dv(isnan(dv))=0; OBVd=[NaN;diff(cumsum(dv.*V,'omitnan'))];
        OBV=movsum(OBVd,[19 0],"omitnan")./max(movmean(V,[19 0],"omitnan"),eps);
        CMF=movsum(((C-L)-(H-C))./max(H-L,eps).*V,[19 0],"omitnan")./max(movsum(V,[19 0],"omitnan"),eps);
        VPT=movsum(V.*ret_d,[19 0],"omitnan")./max(movmean(V,[19 0],"omitnan"),eps);
        X=[RSI14,SK,SD,WR,MOM10,SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1,...
           EMA12./C-1,EMA26./C-1,ML,SigL,MH,BBp,BBw,ATR14./C,rv,OBV,CMF,VPT,PDI,MDI,ADX14,LR1,LR2,LR5,LR10];
        featNames={'RSI14','StochK','StochD','WilliamsR','MOM10','SMA10rel','SMA20rel','SMA50rel','SMA100rel',...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist','BBpctB','BBwidth','ATR14rel','RollVol20',...
            'OBV','CMF20','VPT','PlusDI14','MinusDI14','ADX14','LagR1','LagR2','LagR5','LagR10'};
    else
        X=[RSI14,SK,SD,WR,MOM10,SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1,...
           EMA12./C-1,EMA26./C-1,ML,SigL,MH,BBp,BBw,ATR14./C,rv,PDI,MDI,ADX14,LR1,LR2,LR5,LR10];
        featNames={'RSI14','StochK','StochD','WilliamsR','MOM10','SMA10rel','SMA20rel','SMA50rel','SMA100rel',...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist','BBpctB','BBwidth','ATR14rel','RollVol20',...
            'PlusDI14','MinusDI14','ADX14','LagR1','LagR2','LagR5','LagR10'};
    end
end
function plot_pnl(cga,cna,bh,h,ttl)
    rl=numel(cga{1}); mg=NaN(rl,h); mn=NaN(rl,h);
    for ei=1:h;lg=numel(cga{ei});xi=linspace(1,lg,rl);
        mg(:,ei)=interp1(1:lg,cga{ei},xi);mn(:,ei)=interp1(1:lg,cna{ei},xi);end
    xax=1:rl; ec=[1 .35 .35;1 .75 .1;.2 1 .4;0 .85 1;.85 .4 1];
    clrG=[.2 1 .4];clrN=[0 .85 1];clrB=[1 .4 1];
    figure('Name','OOS PnL');
    fill([xax fliplr(xax)],[max(mg,[],2);flipud(min(mg,[],2))]',clrG,'FaceAlpha',.1,'EdgeColor','none');hold on;
    fill([xax fliplr(xax)],[max(mn,[],2);flipud(min(mn,[],2))]',clrN,'FaceAlpha',.1,'EdgeColor','none');
    hL=gobjects(h,1); for ei=1:h;hL(ei)=plot(xax,mg(:,ei),'Color',[ec(ei,:) .7],'LineWidth',1);end
    hG=plot(xax,mean(mg,2,'omitnan'),'Color',clrG,'LineWidth',2.8);
    hN=plot(xax,mean(mn,2,'omitnan'),'Color',clrN,'LineWidth',2.8);
    bhr=interp1(1:numel(bh),bh,linspace(1,numel(bh),rl));hB=plot(xax,bhr,'-','Color',clrB,'LineWidth',2);
    yline(0,'k--','LineWidth',1); eL=arrayfun(@(i)sprintf('Gross entry %d',i),1:h,'UniformOutput',false);
    legend([hL;hG;hN;hB],[eL,sprintf('Gross mean (%.2f €)',mean(mg(end,:),'omitnan')),...
        sprintf('Net   mean (%.2f €)',mean(mn(end,:),'omitnan')),sprintf('Buy & Hold (%.2f €)',bhr(end))],...
        'Location','best','TextColor','k','Color','none','EdgeColor',[.4 .4 .4]);
    grid minor; set(gca,'GridColor',[.4 .4 .4],'GridAlpha',.3);
    ylabel('Cumulative P&L (€)','FontSize',11); xlabel('Trade index','FontSize',11); title(ttl,'FontSize',13);
end
function e=ema_custom(x,span);x=x(:);a=2/(span+1);e=nan(size(x));i0=find(isfinite(x),1);
    if isempty(i0);return;end;e(i0)=x(i0);
    for t=i0+1:numel(x);if ~isfinite(x(t));e(t)=e(t-1);else;e(t)=a*x(t)+(1-a)*e(t-1);end;end;end
function r=rsi_wilder(C,n);C=C(:);d=[NaN;diff(C)];
    r=100-100./(1+wilder_smooth(max(d,0),n)./max(wilder_smooth(max(-d,0),n),eps));end
function s=wilder_smooth(x,n);x=x(:);s=nan(size(x));if numel(x)<n;return;end
    s(n)=mean(x(1:n),'omitnan');for t=n+1:numel(x);s(t)=(s(t-1)*(n-1)+x(t))/n;end;end
function [ADX,pDI,mDI]=adx_custom(H,L,C,n)
    H=H(:);L=L(:);C=C(:);dH=[NaN;diff(H)];dL=[NaN;diff(L)];
    pDM=(dH>dL).*max(dH,0);mDM=(dL>dH).*max(-dL,0);Cp=[NaN;C(1:end-1)];
    TR=max([H-L,abs(H-Cp),abs(L-Cp)],[],2,'omitnan');
    TRs=wilder_smooth(fillmissing(TR,'previous'),n);
    pDI=100*wilder_smooth(fillmissing(pDM,'constant',0),n)./max(TRs,eps);
    mDI=100*wilder_smooth(fillmissing(mDM,'constant',0),n)./max(TRs,eps);
    DX=100*abs(pDI-mDI)./max(pDI+mDI,eps);ADX=wilder_smooth(fillmissing(DX,'constant',0),n);end
