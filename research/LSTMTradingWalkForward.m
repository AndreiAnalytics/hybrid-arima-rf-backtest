function Results = LSTMTradingWalkForward(dataType, adress, fname, fname2, ...
                                           trainWindow, testWindow, h, plotparam, ...
                                           hiddenUnitsGrid, seqLenGrid, dropoutGrid, ...
                                           maxEpochs, miniBatchSize, valPatience, ...
                                           tempScale, thresh_up, thresh_dn, K, ...
                                           fixedHU, fixedSL, fixedDO)
%% LSTMTradingWalkForward  -  Rolling walk-forward LSTM binary classifier
%
% NOTE ON FILE STRUCTURE
%   Must be saved as a function file.  MATLAB requires the function keyword
%   at the top level to allow local helpers (build3DSeq, build_lstm_layers,
%   squeeze_to_cell) at the bottom of the same file.
%
% SYNTAX
%   Results = LSTMTradingWalkForward(dataType, adress, fname, fname2)
%   Results = LSTMTradingWalkForward(dataType, adress, fname, fname2, ...
%                 trainWindow, testWindow, h, plotparam, ...
%                 hiddenUnitsGrid, seqLenGrid, dropoutGrid, ...
%                 maxEpochs, miniBatchSize, valPatience, ...
%                 tempScale, thresh_up, thresh_dn, K)
%   Results = LSTMTradingWalkForward(..., fixedHU, fixedSL, fixedDO)
%
% DESCRIPTION
%   Rolling walk-forward LSTM classification.  Per block:
%     1. Standardise features on training window only.
%     2. Build 3D sequence tensors [nFeat x seqLen x nSamples].
%     3. CV selects best (HiddenUnits, SeqLen, Dropout) - 15-epoch quick
%        training per fold.
%     4. Final model trained with early stopping (ValidationPatience).
%     5. Softmax -> temperature scaling -> thresholded signal.
%   SEQUENTIAL loop (trainNetwork is NOT thread-safe -> no parfor).
%
% HYPERPARAMETER OVERRIDE
%   fixedHU / fixedSL / fixedDO - if non-empty, CV search is collapsed to
%   that single value.  Provide all three to skip CV entirely every block.
%   Useful when CV is too slow for the number of blocks, or to run a tuned
%   ablation (e.g. try HU=64 fixed while still searching SeqLen).
%
%   tempScale, thresh_up, thresh_dn are ALSO exposed as arguments so you can
%   tune probability calibration and the long/short thresholds without editing
%   the file.  This is particularly important for LSTM because softmax tends
%   to be overconfident; increasing tempScale (T > 1) softens probabilities.
%
% INPUTS
%   dataType        : 1=CSV (SPMIB), 2=MAT (DAX), 3=Simulated
%   adress          : folder path
%   fname           : filename
%   fname2          : display name
%   trainWindow     : bars per training block  (default 252 daily / 152 weekly)
%   testWindow      : bars per test block      (default 132 daily / 52  weekly)
%                     NOTE: LSTM uses a longer testWindow than RF/GBT because
%                     building 3D sequences consumes seqLen bars at the start.
%   h               : holding period + PaE     (default 5   daily / 4   weekly)
%   plotparam       : 1=figures (default), 0=silent
%   hiddenUnitsGrid : LSTM units to search     (default [16,32])
%   seqLenGrid      : lookback window to search (default [5,10])
%   dropoutGrid     : dropout rates to search  (default [0,0.2])
%   maxEpochs       : final model training epochs (default 80)
%   miniBatchSize   : (default 32)
%   valPatience     : early stopping patience  (default 8)
%   tempScale       : temperature T for softmax calibration (default 3)
%                     T=1: raw softmax.  T>1: softer/more conservative.
%                     Typical tuning range: [1.5, 5].
%   thresh_up       : go long  if P(UP) >= thresh_up (default 0.55)
%   thresh_dn       : go short if P(UP) <= thresh_dn (default 0.45)
%                     Widen gap (e.g. 0.60/0.40) for fewer, higher-conviction trades.
%                     Narrow (0.51/0.49) for always-in strategy.
%   K               : CV folds (default 5 - smaller than RF/GBT because LSTM
%                     CV is much slower)
%   fixedHU         : scalar override for HiddenUnits (default [], use CV)
%   fixedSL         : scalar override for SeqLen      (default [], use CV)
%   fixedDO         : scalar override for Dropout     (default [], use CV)
%
% OUTPUTS
%   Results : struct with fields
%     .Symbol, .Model, .TF
%     .DirAcc      - OOS directional accuracy (%) using hard 0.5 threshold
%     .F1, .AUC
%     .GrossPnL, .NetPnL, .Sharpe
%     .HU_used     - [nBlocks x 1] HiddenUnits selected per block
%     .SL_used     - [nBlocks x 1] SeqLen selected per block
%     .DO_used     - [nBlocks x 1] Dropout selected per block
%     .Epochs_used - [nBlocks x 1] actual epochs (early stopping)
%
% REQUIREMENTS
%   Deep Learning Toolbox (trainNetwork, lstmLayer, etc.)
%
% EXAMPLE - original behaviour
%   r = LSTMTradingWalkForward(1, '/data/SPMIB/', 'CRL.MI.csv', 'CRL.MI');
%
% EXAMPLE - fix all three LSTM hyperparameters, tune thresholds
%   r = LSTMTradingWalkForward(2, '/data/DAX/', 'BMW_Weekly.mat', 'BMW', ...
%         152, 52, 4, 0, [], [], [], 80, 32, 8, 2.0, 0.60, 0.40, 5, 32, 10, 0.2);
%
% EXAMPLE - fix only hidden units, still search seqLen and dropout
%   r = LSTMTradingWalkForward(1, '/data/SPMIB/', 'MOL.MI.csv', 'MOL.MI', ...
%         [], [], [], 0, [], [], [], [], [], [], [], [], [], [], 64, [], []);
%
% See also: LSTMTrading, GBTTradingWalkForward, RandomForestTradingWalkForward

    rng(4321);

    %% ---- auto-detect TF -------------------------------------------------
    if contains(lower(fname),'weekly')
        TF='Weekly'; annualizeScale=sqrt(52);
        defaultTrain=152; defaultTest=52; defaultH=4;
    else
        TF='Daily'; annualizeScale=sqrt(252);
        defaultTrain=252; defaultTest=132; defaultH=5;
    end

    %% ---- defaults -------------------------------------------------------
    if nargin < 5  || isempty(trainWindow),     trainWindow     = defaultTrain;       end
    if nargin < 6  || isempty(testWindow),      testWindow      = defaultTest;        end
    if nargin < 7  || isempty(h),               h               = defaultH;           end
    if nargin < 8  || isempty(plotparam),       plotparam       = 1;                  end
    if nargin < 9  || isempty(hiddenUnitsGrid), hiddenUnitsGrid = [16, 32];           end
    if nargin < 10 || isempty(seqLenGrid),      seqLenGrid      = [5, 10];            end
    if nargin < 11 || isempty(dropoutGrid),     dropoutGrid     = [0, 0.2];           end
    if nargin < 12 || isempty(maxEpochs),       maxEpochs       = 80;                 end
    if nargin < 13 || isempty(miniBatchSize),   miniBatchSize   = 32;                 end
    if nargin < 14 || isempty(valPatience),     valPatience     = 8;                  end
    if nargin < 15 || isempty(tempScale),       tempScale       = 3;                  end
    if nargin < 16 || isempty(thresh_up),       thresh_up       = 0.55;               end
    if nargin < 17 || isempty(thresh_dn),       thresh_dn       = 0.45;               end
    if nargin < 18 || isempty(K),               K               = 5;                  end
    if nargin < 19, fixedHU = []; end
    if nargin < 20, fixedSL = []; end
    if nargin < 21, fixedDO = []; end

    % Collapse grids to fixed scalars if overrides supplied
    if ~isempty(fixedHU);  hiddenUnitsGrid = fixedHU;  end
    if ~isempty(fixedSL);  seqLenGrid      = fixedSL;  end
    if ~isempty(fixedDO);  dropoutGrid     = fixedDO;  end

    PaE          = h;
    commission   = 0.001;
    spread_bps   = 1;
    minObsNeeded = trainWindow + PaE + testWindow + 150;

    %% ---- load data ------------------------------------------------------
    T = local_load_data(dataType, adress, fname);
    if height(T) < minObsNeeded
        error('LSTM WF SKIP: Not enough rows (%d). Need ~%d for %s.', ...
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
    [X, ~] = build_features(T, dataType, ret_d, annualizeScale);
    nFeat  = size(X,2);

    %% ---- clean ----------------------------------------------------------
    bad        = any(~isfinite([X y]),2);
    X(bad,:)   = [];  y(bad) = [];  ret_h(bad) = [];
    dates      = T.Date(~bad);
    CloseClean = Close(~bad);
    nObs       = size(X,1);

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
    fprintf('\n--- LSTM Walk-Forward [%s | %s] ---\n', fname2, TF);
    fprintf('Blocks: %d  |  train=%d  test=%d  h=%d  K=%d\n', ...
        nBlocks, trainWindow, testWindow, h, K);
    fprintf('tempScale=%.1f  thresh_up=%.2f  thresh_dn=%.2f\n', ...
        tempScale, thresh_up, thresh_dn);
    if ~isempty(fixedHU)||~isempty(fixedSL)||~isempty(fixedDO)
        fprintf('Fixed params: HU=%s  SL=%s  DO=%s\n', ...
            num2str(hiddenUnitsGrid), num2str(seqLenGrid), num2str(dropoutGrid));
    end

    %% ---- storage --------------------------------------------------------
    all_sig   = nan(nObs,1);
    all_prob  = nan(nObs,1);
    all_ytrue = nan(nObs,1);
    all_ret   = nan(nObs,1);
    all_close = nan(nObs,1);
    all_dates = NaT(nObs,1);
    teIdxAll  = [];

    hu_used = nan(nBlocks,1);
    sl_used = nan(nBlocks,1);
    do_used = nan(nBlocks,1);
    ep_used = nan(nBlocks,1);

    %% ---- sequential walk-forward loop -----------------------------------
    % LSTM (trainNetwork) is NOT thread-safe -> must use a sequential for loop.
    for b = 1:nBlocks
        tr = blocks{b}.tr;  te = blocks{b}.te;
        Xtr_b = X(tr,:);  ytr_b = y(tr);
        Xte_b = X(te,:);  yte_b = y(te);

        % Standardise on training window only
        mu_b = mean(Xtr_b,1,'omitnan');
        sd_b = std(Xtr_b,0,1,'omitnan');  sd_b(sd_b==0) = 1;
        Ztr_b = (Xtr_b - mu_b) ./ sd_b;
        Zte_b = (Xte_b - mu_b) ./ sd_b;

        % ---- CV -----------------------------------------------------------
        bestDA_b = -Inf;
        bestHU_b = hiddenUnitsGrid(1);
        bestSL_b = seqLenGrid(1);
        bestDO_b = dropoutGrid(1);

        for hi = 1:numel(hiddenUnitsGrid)
          for si = 1:numel(seqLenGrid)
            for di = 1:numel(dropoutGrid)
                HU = hiddenUnitsGrid(hi);
                SL = seqLenGrid(si);
                DO = dropoutGrid(di);

                [X3D_cv, labs_cv, ~] = build3DSeq(Ztr_b, ytr_b, SL);
                nTrSeq = size(X3D_cv,3);
                if nTrSeq < K*10; continue; end

                foldSize  = floor(nTrSeq/K);
                foldStart = 1+(0:K-1)*foldSize;
                foldEnd   = [foldStart(2:end)-1, nTrSeq];
                dirF      = nan(K,1);

                for k = 1:K
                    vIdx = foldStart(k):foldEnd(k);
                    tIdx = 1:(foldStart(k)-PaE-1);
                    if numel(tIdx)<20; continue; end
                    Xk = X3D_cv(:,:,tIdx);  yk = labs_cv(tIdx);
                    Xv = X3D_cv(:,:,vIdx);  yv = labs_cv(vIdx);
                    if numel(unique(string(yk)))<2; continue; end
                    try
                        lrs = build_lstm_layers(nFeat, HU, DO);
                        opts = trainingOptions('adam','MaxEpochs',15, ...
                            'MiniBatchSize',miniBatchSize, ...
                            'Shuffle','every-epoch', ...
                            'Verbose',false,'Plots','none');
                        net    = trainNetwork(squeeze_to_cell(Xk), yk, lrs, opts);
                        yhatv  = classify(net, squeeze_to_cell(Xv), 'MiniBatchSize', miniBatchSize);
                        dirF(k)= mean(yhatv==yv,'omitnan');
                    catch
                        dirF(k) = NaN;
                    end
                end

                cvDA = mean(dirF,'omitnan');
                if cvDA > bestDA_b
                    bestDA_b = cvDA;
                    bestHU_b = HU;  bestSL_b = SL;  bestDO_b = DO;
                end
            end
          end
        end

        hu_used(b) = bestHU_b;
        sl_used(b) = bestSL_b;
        do_used(b) = bestDO_b;

        % ---- final model for this block ----------------------------------
        [X3D_tr, labs_tr, ~] = build3DSeq(Ztr_b, ytr_b, bestSL_b);
        nTrF    = size(X3D_tr,3);
        nVal_b  = floor(0.15*nTrF);
        valIdx_b= (nTrF-nVal_b+1):nTrF;
        trIdx_b = 1:(nTrF-nVal_b);

        XtrCell_b  = squeeze_to_cell(X3D_tr(:,:,trIdx_b));
        ytrCat_b   = labs_tr(trIdx_b);
        XvalCell_b = squeeze_to_cell(X3D_tr(:,:,valIdx_b));
        yvalCat_b  = labs_tr(valIdx_b);

        lrs_f  = build_lstm_layers(nFeat, bestHU_b, bestDO_b);
        opts_f = trainingOptions('adam', ...
            'MaxEpochs',          maxEpochs, ...
            'MiniBatchSize',      miniBatchSize, ...
            'ValidationData',     {XvalCell_b, yvalCat_b}, ...
            'ValidationFrequency',10, ...
            'ValidationPatience', valPatience, ...
            'Shuffle',            'every-epoch', ...
            'Verbose',            false, ...
            'Plots',              'none');

        [net_b, info_b] = trainNetwork(XtrCell_b, ytrCat_b, lrs_f, opts_f);
        ep_used(b) = numel(info_b.TrainingLoss);

        % ---- build test sequences ----------------------------------------
        % Prepend last (seqLen-1) rows of train set so first test bar has a
        % full lookback window.  This matches the original script exactly.
        nLookBack  = bestSL_b - 1;
        Zfull_b    = [(Xtr_b(end-nLookBack+1:end,:)-mu_b)./sd_b; Zte_b];
        yfull_b    = [ytr_b(end-nLookBack+1:end); yte_b];
        [X3D_te_b, ~, idx_te_b] = build3DSeq(Zfull_b, yfull_b, bestSL_b);
        keepMask   = idx_te_b > nLookBack;
        X3D_te_b   = X3D_te_b(:,:,keepMask);
        XteCell_b  = squeeze_to_cell(X3D_te_b);

        % ---- classify & calibrate ----------------------------------------
        yhat_b = classify(net_b, XteCell_b, 'MiniBatchSize', miniBatchSize);
        sc_b   = activations(net_b, XteCell_b, 'softmax', ...
                     'MiniBatchSize', miniBatchSize, 'OutputAs', 'rows');
        classNames_b = net_b.Layers(end).Classes;
        upC_b = find(double(string(classNames_b))==1);
        if isempty(upC_b); upC_b=2; end
        prob_raw_b = sc_b(:, upC_b);

        % Temperature scaling: logit -> divide by T -> sigmoid
        p_b     = max(min(prob_raw_b(:),1-1e-7),1e-7);
        logit_b = log(p_b./(1-p_b));
        prob_b  = 1./(1+exp(-logit_b/tempScale));

        % Thresholded signal
        sig_b = zeros(size(prob_b));
        sig_b(prob_b >= thresh_up) =  1;
        sig_b(prob_b <= thresh_dn) = -1;

        nTe_b  = numel(te);
        sig_b  = sig_b(1:nTe_b);
        prob_b = prob_b(1:nTe_b);

        all_sig(te)   = sig_b;
        all_prob(te)  = prob_b;
        all_ytrue(te) = yte_b;
        all_ret(te)   = ret_h(te);
        all_close(te) = CloseClean(te);
        all_dates(te) = dates(te);
        teIdxAll      = [teIdxAll, te]; %#ok<AGROW>

        fprintf('Block %d/%d | HU=%d SL=%d DO=%.1f | Epochs=%d | CV DirAcc=%.4f\n', ...
            b, nBlocks, bestHU_b, bestSL_b, bestDO_b, ep_used(b), bestDA_b);
    end

    %% ---- collect --------------------------------------------------------
    teIdxAll = unique(teIdxAll(:));
    sig_v    = all_sig(teIdxAll);
    prob_v   = all_prob(teIdxAll);
    ytrue_v  = all_ytrue(teIdxAll);
    ret_v    = all_ret(teIdxAll);
    close_v  = all_close(teIdxAll);
    dates_v  = all_dates(teIdxAll);

    % Hard-threshold accuracy uses 0.5 (classifier output, not signal)
    yhat_class = ones(size(prob_v));  yhat_class(prob_v<0.5) = -1;
    acc_te = mean(yhat_class==ytrue_v,'omitnan');

    TP=sum(yhat_class==1 &ytrue_v==1);  TN=sum(yhat_class==-1&ytrue_v==-1);
    FP=sum(yhat_class==1 &ytrue_v==-1); FN=sum(yhat_class==-1&ytrue_v==1);
    precision=TP/max(TP+FP,1); recall=TP/max(TP+FN,1);
    f1=2*precision*recall/max(precision+recall,eps);

    yte_bin  = double(ytrue_v==1);
    [~,sIdx] = sort(prob_v,'descend');  lbls=yte_bin(sIdx);
    nPos=sum(yte_bin); nNeg=numel(yte_bin)-nPos;
    TPR=[0;cumsum(lbls)  /max(nPos,1)];
    FPR=[0;cumsum(1-lbls)/max(nNeg,1)];
    AUC=trapz(FPR,TPR);

    fprintf('\n--- OOS Walk-Forward Results (%s | %s) ---\n', fname2, TF);
    fprintf('Test points : %d\n',    numel(ytrue_v));
    fprintf('Accuracy    : %.2f%%\n', 100*acc_te);
    fprintf('F1-score    : %.4f\n',   f1);
    fprintf('AUC         : %.4f\n',   AUC);
    fprintf('Avg epochs  : %.1f\n',   mean(ep_used,'omitnan'));

    fprintf('\nHyperparameter frequency across %d blocks:\n', nBlocks);
    for hi=1:numel(hiddenUnitsGrid)
        cnt=sum(hu_used==hiddenUnitsGrid(hi));
        fprintf('  HU=%-3d : %d blocks (%.0f%%)\n',hiddenUnitsGrid(hi),cnt,100*cnt/nBlocks);
    end
    for si=1:numel(seqLenGrid)
        cnt=sum(sl_used==seqLenGrid(si));
        fprintf('  SL=%-3d : %d blocks (%.0f%%)\n',seqLenGrid(si),cnt,100*cnt/nBlocks);
    end
    for di=1:numel(dropoutGrid)
        cnt=sum(abs(do_used-dropoutGrid(di))<1e-9);
        fprintf('  DO=%.1f : %d blocks (%.0f%%)\n',dropoutGrid(di),cnt,100*cnt/nBlocks);
    end

    %% ---- PnL ------------------------------------------------------------
    nTe = numel(sig_v);
    cum_gross_all=cell(h,1); cum_net_all=cell(h,1);
    gross_ends=zeros(h,1);   net_ends=zeros(h,1);
    total_costs=zeros(h,1);  n_trades_all=zeros(h,1);

    for ei = 1:h
        idx_i  = ei:h:nTe;
        pnl_i  = sig_v(idx_i) .* ret_v(idx_i);
        cost_i = 2*(commission + (spread_bps/1e4)*close_v(idx_i));
        net_i  = pnl_i - abs(sig_v(idx_i)).*cost_i;
        cum_gross_all{ei} = [0; cumsum(pnl_i(1:end-1),'omitnan')];
        cum_net_all{ei}   = [0; cumsum(net_i(1:end-1), 'omitnan')];
        gross_ends(ei)    = cum_gross_all{ei}(end);
        net_ends(ei)      = cum_net_all{ei}(end);
        total_costs(ei)   = sum(abs(sig_v(idx_i)).*cost_i,'omitnan');
        n_trades_all(ei)  = sum(sig_v(idx_i)~=0);
    end
    tradeIdx = 1:h:nTe;
    bh_te    = [0; close_v(tradeIdx(2:end)) - close_v(tradeIdx(1))];

    retVec  = sig_v .* ret_v ./ max(close_v,eps);
    costVec = 2*(commission+(spread_bps/1e4)) ./ max(close_v,eps);
    netRetV = retVec - abs(sig_v).*costVec;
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
            sprintf('OOS P&L WF - LSTM %s (%s)', fname2, TF));

        % 2) Confusion matrix
        figure('Name',sprintf('Confusion LSTM WF - %s',fname2));
        confMat=[TP,FN;FP,TN]; imagesc(confMat); colorbar;
        set(gca,'XTick',[1 2],'XTickLabel',{'Pred UP','Pred DOWN'}, ...
                 'YTick',[1 2],'YTickLabel',{'Actual UP','Actual DOWN'});
        title(sprintf('Confusion Matrix - LSTM WF %s',fname2),'FontSize',13);
        for i=1:2; for j=1:2
            text(j,i,num2str(confMat(i,j)),'HorizontalAlignment','center','FontSize',14,'FontWeight','bold');
        end; end

        % 3) HiddenUnits per block
        figure('Name',sprintf('LSTM WF HU - %s',fname2));
        bar(hu_used); xlabel('Block'); ylabel('Hidden Units');
        title(sprintf('HiddenUnits per block - %s',fname2),'FontSize',13); grid minor;

        % 4) SeqLen per block
        figure('Name',sprintf('LSTM WF SeqLen - %s',fname2));
        bar(sl_used); xlabel('Block'); ylabel('Sequence Length');
        title(sprintf('SeqLen per block - %s',fname2),'FontSize',13); grid minor;

        % 5) Epochs per block (early stopping effect)
        figure('Name',sprintf('LSTM WF Epochs - %s',fname2));
        bar(ep_used(~isnan(ep_used))); xlabel('Block'); ylabel('Epochs');
        title(sprintf('Epochs used per block (early stopping) - %s',fname2),'FontSize',13); grid minor;

        % 6) P(UP) over time
        figure('Name',sprintf('P(UP) LSTM WF - %s',fname2));
        plot(dates_v, prob_v,'b-','LineWidth',0.8); hold on;
        yline(thresh_up,'g--','LineWidth',1.2,'DisplayName',sprintf('Long %.2f',thresh_up));
        yline(thresh_dn,'r--','LineWidth',1.2,'DisplayName',sprintf('Short %.2f',thresh_dn));
        yline(0.5,'k:','LineWidth',1);
        ylabel(sprintf('P(UP) [T=%.1f]',tempScale)); xlabel('Date');
        title(sprintf('P(UP) - LSTM WF %s (%s)',fname2,TF),'FontSize',13);
        legend('P(UP)','Long thr','Short thr','Location','best'); grid minor;

        % 7) ROC
        figure('Name',sprintf('ROC LSTM WF - %s',fname2));
        plot(FPR,TPR,'b-','LineWidth',2.2); hold on;
        plot([0 1],[0 1],'r--','LineWidth',1.4);
        xlabel('False Positive Rate'); ylabel('True Positive Rate');
        title(sprintf('ROC - LSTM WF %s (%s) | AUC=%.4f',fname2,TF,AUC),'FontSize',13);
        legend(sprintf('Model (AUC=%.4f)',AUC),'Random','Location','southeast');
        grid minor;
    end

    %% ---- output struct --------------------------------------------------
    Results.Symbol      = fname2;
    Results.Model       = 'LSTM';
    Results.TF          = TF;
    Results.DirAcc      = acc_te*100;
    Results.F1          = f1;
    Results.AUC         = AUC;
    Results.GrossPnL    = mean(gross_ends);
    Results.NetPnL      = mean(net_ends);
    Results.Sharpe      = shrp;
    Results.HU_used     = hu_used;
    Results.SL_used     = sl_used;
    Results.DO_used     = do_used;
    Results.Epochs_used = ep_used;

end  % LSTMTradingWalkForward

%% =========================================================================
%% LOCAL HELPER FUNCTIONS
%% =========================================================================

function layers = build_lstm_layers(nFeat, HU, DO)
% BUILD_LSTM_LAYERS  Construct the LSTM layer stack for trainNetwork.
%   sequenceInputLayer -> lstmLayer(HU,'last') -> dropout -> FC(2) -> softmax -> output
    layers = [
        sequenceInputLayer(nFeat,'Name','input','Normalization','none')
        lstmLayer(HU,'Name','lstm','OutputMode','last')
        dropoutLayer(DO,'Name','drop')
        fullyConnectedLayer(2,'Name','fc')
        softmaxLayer('Name','softmax')
        classificationLayer('Name','output')];
end

function Xcell = squeeze_to_cell(X3D)
% SQUEEZE_TO_CELL  Convert [nFeat x seqLen x nSamples] -> cell{nSamples}([nFeat x seqLen]).
    nS=size(X3D,3); Xcell=cell(nS,1);
    for i=1:nS; Xcell{i}=squeeze(X3D(:,:,i)); end
end

function [X3D, labs, idx_out] = build3DSeq(Xz, y, seqLen)
% BUILD3DSEQ  Slide a window of length seqLen over standardised matrix Xz.
%   Each output sample i uses rows [i-seqLen+1 : i] as its feature sequence.
%   Labels are categorical(y(seqLen:end)).
    n       = size(Xz,1);
    idx_out = (seqLen:n)';
    nS      = numel(idx_out);
    X3D     = zeros(size(Xz,2), seqLen, nS, 'single');
    for i = 1:nS
        X3D(:,:,i) = Xz(idx_out(i)-seqLen+1:idx_out(i),:)';
    end
    labs = categorical(y(idx_out));
end

function T = local_load_data(dataType, adress, fname)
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
    legend([hL;hG;hN;hB],[eL,...
        sprintf('Gross mean (%.2f €)',mean(mg(end,:),'omitnan')),...
        sprintf('Net   mean (%.2f €)',mean(mn(end,:),'omitnan')),...
        sprintf('Buy & Hold (%.2f €)',bhr(end))],...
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
