function Results = LSTMTrading(dataType, adress, fname, fname2, trainFrac, plotparam, ...
                                hiddenUnitsGrid, seqLenGrid, dropoutGrid, ...
                                maxEpochs, miniBatchSize, valPatience, tempScale, ...
                                thresh_up, thresh_dn, K)
%% LSTMTrading  -  Static train/test split LSTM binary classifier
%
% NOTE ON FILE STRUCTURE
%   This file must be saved as a function file (not a plain script).
%   MATLAB requires the function keyword at the top level to allow local
%   helper functions (build3DSeq, build_lstm_layers, squeeze_to_cell) to
%   be defined at the bottom of the same file.
%
% SYNTAX
%   Results = LSTMTrading(dataType, adress, fname, fname2)
%   Results = LSTMTrading(dataType, adress, fname, fname2, trainFrac, plotparam)
%   Results = LSTMTrading(dataType, adress, fname, fname2, trainFrac, plotparam, ...
%                         hiddenUnitsGrid, seqLenGrid, dropoutGrid, ...
%                         maxEpochs, miniBatchSize, valPatience, tempScale, ...
%                         thresh_up, thresh_dn, K)
%
% DESCRIPTION
%   Loads OHLCV data, engineers 25-28 standardised technical indicators,
%   and fits an LSTM sequence-to-label classifier for binary direction
%   classification (UP=+1, DOWN=-1).
%
%   Architecture per configuration:
%       sequenceInputLayer(nFeat) -> lstmLayer(HU,'last') ->
%       dropoutLayer(DO) -> fullyConnectedLayer(2) ->
%       softmaxLayer -> classificationLayer
%
%   Hyperparameter selection:
%       Best (HiddenUnits, SeqLen, Dropout) is chosen by forward-chaining
%       blocked CV (MaxDirAcc) with 15-epoch quick training inside each fold.
%
%   Probability calibration:
%       Temperature scaling (T > 1 softens softmax overconfidence).
%       Thresholded signal: long if P(UP)>=thresh_up, short if <=thresh_dn.
%
%   NOTE: LSTM requires feature standardisation (done on train set only).
%
% INPUTS
%   dataType        : 1=CSV (SPMIB), 2=MAT (DAX), 3=Simulated
%   adress          : folder path
%   fname           : file name
%   fname2          : display name
%   trainFrac       : training fraction  (default 0.7)
%   plotparam       : 1=figures (default), 0=silent
%   hiddenUnitsGrid : LSTM hidden units to search  (default [16,32,64])
%   seqLenGrid      : sequence length (lookback window)  (default [5,10,20])
%   dropoutGrid     : dropout rates  (default [0, 0.2])
%   maxEpochs       : max training epochs for final model  (default 100)
%   miniBatchSize   : mini-batch size  (default 32)
%   valPatience     : early stopping patience in epochs  (default 10)
%   tempScale       : temperature T for softmax scaling  (default 3)
%                     T=1: raw softmax; T>1: softer probabilities
%   thresh_up       : P(UP) threshold to go long  (default 0.55)
%   thresh_dn       : P(UP) threshold to go short  (default 0.45)
%   K               : blocked CV folds  (default 5)
%
% OUTPUTS
%   Results : struct with fields
%     .Symbol    - fname2
%     .TestAcc   - OOS accuracy (raw classifier, no threshold)
%     .F1        - F1-score
%     .AUC       - area under ROC
%     .GrossPnL  - mean gross PnL (€)
%     .NetPnL    - mean net   PnL (€)
%     .BestHU    - selected hidden units
%     .BestSL    - selected sequence length
%     .BestDO    - selected dropout
%
% REQUIREMENTS
%   Deep Learning Toolbox (for trainNetwork, lstmLayer, etc.)
%
% EXAMPLE
%   r = LSTMTrading(1, '/data/SPMIB/', 'CRL.MI.csv', 'CRL.MI');
%   r = LSTMTrading(2, '/data/DAX/', 'BMW_Daily.mat', 'BMW', 0.7, 0, ...
%                   [32,64], [5,10], [0,0.2], 80, 32, 8, 3, 0.55, 0.45, 5);
%
% See also: LSTMTradingWalkForward, GBTTrading, RandomForestTrading

    %% ---- defaults --------------------------------------------------------
    if nargin < 5  || isempty(trainFrac),      trainFrac      = 0.7;           end
    if nargin < 6  || isempty(plotparam),      plotparam      = 1;             end
    if nargin < 7  || isempty(hiddenUnitsGrid),hiddenUnitsGrid= [16, 32, 64];  end
    if nargin < 8  || isempty(seqLenGrid),     seqLenGrid     = [5, 10, 20];   end
    if nargin < 9  || isempty(dropoutGrid),    dropoutGrid    = [0, 0.2];      end
    if nargin < 10 || isempty(maxEpochs),      maxEpochs      = 100;           end
    if nargin < 11 || isempty(miniBatchSize),  miniBatchSize  = 32;            end
    if nargin < 12 || isempty(valPatience),    valPatience    = 10;            end
    if nargin < 13 || isempty(tempScale),      tempScale      = 3;             end
    if nargin < 14 || isempty(thresh_up),      thresh_up      = 0.55;          end
    if nargin < 15 || isempty(thresh_dn),      thresh_dn      = 0.45;          end
    if nargin < 16 || isempty(K),              K              = 5;             end

    rng(1234);

    %% ---- fixed settings --------------------------------------------------
    annualizeScale = sqrt(252);
    h   = 5;
    PaE = h;
    commission = 0.001;
    spread_bps = 1;

    %% ---- load data -------------------------------------------------------
    T        = local_load_data(dataType, adress, fname);
    Close    = T.Close;
    ret_d    = [NaN; diff(Close)./Close(1:end-1)];
    ret_h    = [Close(1+h:end)-Close(1:end-h); NaN(h,1)];
    logP     = log(Close);
    logRet_h = [logP(1+h:end)-logP(1:end-h); NaN(h,1)];
    y        = sign(logRet_h);  y(y==0) = -1;

    [X, ~] = build_features(T, dataType, ret_d, annualizeScale);

    %% ---- clean -----------------------------------------------------------
    bad = any(~isfinite([X y]), 2);
    X(bad,:) = [];  y(bad) = [];  ret_h(bad) = [];
    dates      = T.Date(~bad);
    CloseClean = Close(~bad);
    n     = size(X,1);
    nFeat = size(X,2);
    nTrain= floor(trainFrac*n);

    % Standardise on train set only - LSTM is sensitive to feature scale
    mu_z = mean(X(1:nTrain,:), 1, 'omitnan');
    sd_z = std( X(1:nTrain,:), 0, 1, 'omitnan');
    sd_z(sd_z == 0) = 1;
    Xz = (X - mu_z) ./ sd_z;

    %% ---- blocked CV ------------------------------------------------------
    fprintf('\n--- Blocked CV: LSTM (%s) ---\n', fname2);

    Xtr_z = Xz(1:nTrain,:);   ytr = y(1:nTrain);
    bestDirAcc = -Inf;
    bestHU = hiddenUnitsGrid(1);  bestSL = seqLenGrid(1);  bestDO = dropoutGrid(1);

    for hi = 1:numel(hiddenUnitsGrid)
      for si = 1:numel(seqLenGrid)
        for di = 1:numel(dropoutGrid)
            HU = hiddenUnitsGrid(hi);  SL = seqLenGrid(si);  DO = dropoutGrid(di);
            [X3D_cv, labs_cv, ~] = build3DSeq(Xtr_z, ytr, SL);
            nTrSeq    = size(X3D_cv, 3);
            foldSize  = floor(nTrSeq / K);
            foldStart = 1+(0:K-1)*foldSize;
            foldEnd   = [foldStart(2:end)-1, nTrSeq];
            dirF = nan(K,1);

            for k = 1:K
                vIdx = foldStart(k):foldEnd(k);
                tIdx = 1:(foldStart(k)-PaE-1);
                if numel(tIdx) < 30; continue; end
                Xk = X3D_cv(:,:,tIdx);  yk = labs_cv(tIdx);
                Xv = X3D_cv(:,:,vIdx);  yv = labs_cv(vIdx);
                if numel(unique(string(yk))) < 2; continue; end
                try
                    lrs  = build_lstm_layers(nFeat, HU, DO);
                    opts = trainingOptions('adam', 'MaxEpochs', 20, ...
                        'MiniBatchSize', miniBatchSize, ...
                        'Shuffle', 'every-epoch', 'Verbose', false, 'Plots', 'none');
                    net  = trainNetwork(squeeze_to_cell(Xk), yk, lrs, opts);
                    yhatv = classify(net, squeeze_to_cell(Xv), 'MiniBatchSize', miniBatchSize);
                    dirF(k) = mean(yhatv == yv, 'omitnan');
                catch
                    dirF(k) = NaN;
                end
            end
            cvDA = mean(dirF, 'omitnan');
            if cvDA > bestDirAcc
                bestDirAcc = cvDA;  bestHU = HU;  bestSL = SL;  bestDO = DO;
            end
        end
      end
    end

    fprintf('>>> Selected: HU=%d | SL=%d | DO=%.1f | CV DirAcc=%.4f\n', ...
        bestHU, bestSL, bestDO, bestDirAcc);

    %% ---- final model -----------------------------------------------------
    [X3D_all, labs_all, idx_all] = build3DSeq(Xz, y, bestSL);
    trainMask = idx_all <= nTrain;
    testMask  = idx_all >  nTrain + PaE;

    X3D_tr_f = X3D_all(:,:,trainMask);  y_tr_f = labs_all(trainMask);
    nTrF     = sum(trainMask);
    nVal     = floor(0.15 * nTrF);
    valIdx   = (nTrF-nVal+1):nTrF;  trIdx = 1:(nTrF-nVal);

    XtrCell  = squeeze_to_cell(X3D_tr_f(:,:,trIdx));   ytrCat  = y_tr_f(trIdx);
    XvalCell = squeeze_to_cell(X3D_tr_f(:,:,valIdx));   yvalCat = y_tr_f(valIdx);

    layers_f = build_lstm_layers(nFeat, bestHU, bestDO);
    opts_f   = trainingOptions('adam', ...
        'MaxEpochs',          maxEpochs, ...
        'MiniBatchSize',      miniBatchSize, ...
        'ValidationData',     {XvalCell, yvalCat}, ...
        'ValidationFrequency',10, ...
        'ValidationPatience', valPatience, ...
        'Shuffle',            'every-epoch', ...
        'Verbose',            true, ...
        'Plots',              'none');

    fprintf('\nTraining final LSTM...\n');
    [netFinal, info] = trainNetwork(XtrCell, ytrCat, layers_f, opts_f);

    %% ---- OOS evaluation --------------------------------------------------
    X3D_te   = X3D_all(:,:,testMask);
    y_te     = labs_all(testMask);
    idx_te   = idx_all(testMask);
    XteCell  = squeeze_to_cell(X3D_te);

    yhat_te  = classify(netFinal, XteCell, 'MiniBatchSize', miniBatchSize);
    sc_te    = activations(netFinal, XteCell, 'softmax', ...
                   'MiniBatchSize', miniBatchSize, 'OutputAs', 'rows');

    classNames = netFinal.Layers(end).Classes;
    upCol      = find(double(string(classNames)) == 1);
    if isempty(upCol); upCol = 2; end
    prob_raw   = sc_te(:, upCol);

    % Temperature scaling: logit -> scale -> sigmoid
    p_raw      = max(min(prob_raw(:), 1-1e-7), 1e-7);
    logit      = log(p_raw ./ (1-p_raw));
    prob_up_te = 1 ./ (1 + exp(-logit / tempScale));

    % Thresholded signal
    sig_te = zeros(size(prob_up_te));
    sig_te(prob_up_te >= thresh_up) =  1;
    sig_te(prob_up_te <= thresh_dn) = -1;

    yteVec  = double(string(y_te));
    yhatVec = double(string(yhat_te));
    acc_te  = mean(yhatVec == yteVec, 'omitnan');

    TP = sum(yhatVec==1 & yteVec==1);  TN = sum(yhatVec==-1 & yteVec==-1);
    FP = sum(yhatVec==1 & yteVec==-1); FN = sum(yhatVec==-1 & yteVec==1);
    precision = TP/max(TP+FP,1);  recall = TP/max(TP+FN,1);
    f1 = 2*precision*recall/max(precision+recall,eps);

    % AUC
    yte_bin  = double(yteVec==1);
    [~,sIdx] = sort(prob_up_te,'descend'); lbls=yte_bin(sIdx);
    nPos=sum(yte_bin); nNeg=numel(yte_bin)-nPos;
    TPR=[0;cumsum(lbls)  /max(nPos,1)];
    FPR=[0;cumsum(1-lbls)/max(nNeg,1)];
    AUC=trapz(FPR,TPR);

    fprintf('\n--- Classification Performance (LSTM) ---\n');
    fprintf('HU=%d | SL=%d | DO=%.1f | T=%.1f\n', bestHU, bestSL, bestDO, tempScale);
    fprintf('Test Accuracy  : %.2f%%\n', 100*acc_te);
    fprintf('F1-score  (UP) : %.4f\n',   f1);
    fprintf('AUC            : %.4f\n',   AUC);

    %% ---- PnL -------------------------------------------------------------
    ret_h_te = ret_h(idx_te);
    CleanTe  = CloseClean(idx_te);
    datesTe  = dates(idx_te);
    nTe      = numel(sig_te);
    cum_gross_all=cell(h,1); cum_net_all=cell(h,1);
    gross_ends=zeros(h,1);   net_ends=zeros(h,1);
    total_costs=zeros(h,1);  n_trades_all=zeros(h,1);

    for ei = 1:h
        idx_i  = ei:h:nTe;
        pnl_i  = sig_te(idx_i) .* ret_h_te(idx_i);
        cost_i = 2*(commission + (spread_bps/1e4)*CleanTe(idx_i));
        net_i  = pnl_i - abs(sig_te(idx_i)).*cost_i;
        cum_gross_all{ei} = [0; cumsum(pnl_i(1:end-1),'omitnan')];
        cum_net_all{ei}   = [0; cumsum(net_i(1:end-1), 'omitnan')];
        gross_ends(ei)    = cum_gross_all{ei}(end);
        net_ends(ei)      = cum_net_all{ei}(end);
        total_costs(ei)   = sum(abs(sig_te(idx_i)).*cost_i,'omitnan');
        n_trades_all(ei)  = sum(sig_te(idx_i) ~= 0);
    end
    tradeIdx = 1:h:nTe;
    bh_te    = [0; CleanTe(tradeIdx(2:end)) - CleanTe(tradeIdx(1))];

    fprintf('\n--- Transaction Costs (mean across %d entry points) ---\n',h);
    fprintf('Avg trades : %.1f | Avg cost : %.4f €\n',mean(n_trades_all),mean(total_costs));
    fprintf('Gross P&L  : %.4f ± %.4f €\n',mean(gross_ends),std(gross_ends));
    fprintf('Net   P&L  : %.4f ± %.4f €\n',mean(net_ends),  std(net_ends));

    %% ---- plots -----------------------------------------------------------
    if plotparam
        % 1) Training loss
        figure('Name',sprintf('LSTM Loss - %s',fname2));
        if ~isempty(info.TrainingLoss)
            plot(info.TrainingLoss,'b-','LineWidth',1.5,'DisplayName','Train'); hold on;
            if ~isempty(info.ValidationLoss)
                vI=find(~isnan(info.ValidationLoss));
                plot(vI,info.ValidationLoss(vI),'r-o','MarkerSize',4,'LineWidth',1.5,'DisplayName','Val');
            end
            xlabel('Iteration'); ylabel('Loss');
            title(sprintf('LSTM Training - %s (HU=%d,SL=%d,DO=%.1f)',fname2,bestHU,bestSL,bestDO),'FontSize',13);
            legend('Location','northeast'); grid minor;
        end

        % 2) P(UP) with thresholds
        figure('Name',sprintf('P(UP) LSTM - %s',fname2));
        plot(datesTe,prob_up_te,'b-','LineWidth',1.0); hold on;
        yline(thresh_up,'g--','LineWidth',1.2,'DisplayName',sprintf('Long %.2f',thresh_up));
        yline(thresh_dn,'r--','LineWidth',1.2,'DisplayName',sprintf('Short %.2f',thresh_dn));
        yline(0.5,'k:','LineWidth',1.0);
        ylabel('P(UP) - temperature scaled'); xlabel('Date');
        title(sprintf('P(UP) Test Period - LSTM %s (T=%.1f)',fname2,tempScale),'FontSize',13);
        legend('Location','best'); grid minor;

        % 3) Equity curve
        plot_pnl(cum_gross_all, cum_net_all, bh_te, h, ...
            sprintf('OOS P&L - LSTM %s (%d entry pts)',fname2,h));

        % 4) Confusion matrix
        figure('Name',sprintf('Confusion LSTM - %s',fname2));
        confMat=[TP,FN;FP,TN]; imagesc(confMat); colorbar;
        set(gca,'XTick',[1 2],'XTickLabel',{'Pred UP','Pred DOWN'}, ...
                 'YTick',[1 2],'YTickLabel',{'Actual UP','Actual DOWN'});
        title(sprintf('Confusion Matrix - LSTM %s',fname2),'FontSize',13);
        for i=1:2; for j=1:2
            text(j,i,num2str(confMat(i,j)),'HorizontalAlignment','center','FontSize',14,'FontWeight','bold');
        end; end

        % 5) ROC
        figure('Name',sprintf('ROC LSTM - %s',fname2));
        plot(FPR,TPR,'b-','LineWidth',2.2); hold on; plot([0 1],[0 1],'r--','LineWidth',1.4);
        xlabel('FPR'); ylabel('TPR');
        title(sprintf('ROC - LSTM %s | AUC=%.4f',fname2,AUC),'FontSize',13);
        legend(sprintf('Model (AUC=%.4f)',AUC),'Random','Location','southeast'); grid minor;
    end

    %% ---- output struct ---------------------------------------------------
    Results.Symbol   = fname2;
    Results.TestAcc  = acc_te;
    Results.F1       = f1;
    Results.AUC      = AUC;
    Results.GrossPnL = mean(gross_ends);
    Results.NetPnL   = mean(net_ends);
    Results.BestHU   = bestHU;
    Results.BestSL   = bestSL;
    Results.BestDO   = bestDO;

end  % LSTMTrading

%% =========================================================================
%% LOCAL HELPER FUNCTIONS
%% =========================================================================

function layers = build_lstm_layers(nFeat, HU, DO)
% BUILD_LSTM_LAYERS  Construct the LSTM layer stack.
%   sequenceInputLayer -> lstmLayer(last) -> dropout -> FC(2) -> softmax -> output
    layers = [
        sequenceInputLayer(nFeat, 'Name','input','Normalization','none')
        lstmLayer(HU, 'Name','lstm','OutputMode','last')
        dropoutLayer(DO, 'Name','drop')
        fullyConnectedLayer(2, 'Name','fc')
        softmaxLayer('Name','softmax')
        classificationLayer('Name','output')];
end

function Xcell = squeeze_to_cell(X3D)
% SQUEEZE_TO_CELL  Convert [nFeat x seqLen x nSamples] to cell of [nFeat x seqLen].
    nS = size(X3D,3);  Xcell = cell(nS,1);
    for i = 1:nS;  Xcell{i} = squeeze(X3D(:,:,i));  end
end

function [X3D, labs, idx_out] = build3DSeq(Xz, y, seqLen)
% BUILD3DSEQ  Slide a window of length seqLen over Xz to form a 3D tensor.
%   Each sample i uses rows [i-seqLen+1 : i] of Xz as the feature sequence.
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
        for t=2:n2; r5=0; if t>5;r5=r(t-5);end; r(t)=mu+phi1*r(t-1)+phi5*r5+sigma*randn; end
        p=100*cumprod(1+r); Op=[p(1);p(1:end-1)].*(1+5e-4*randn(n2,1));
        Hi=max([Op p],[],2).*(1+abs(3e-3*randn(n2,1))); Lo=min([Op p],[],2).*(1-abs(3e-3*randn(n2,1)));
        Vo=round(1e6*abs(1+0.1*randn(n2,1)));
        T=table(dates,Op,Hi,Lo,p,Vo,'VariableNames',{'Date','Open','High','Low','Close','Volume'});
        T.Volume=double(T.Volume); T.Volume(~isfinite(T.Volume)|T.Volume<0)=0;
    end
end

function [X,featNames]=build_features(T,dataType,ret_d,annualizeScale)
    H=T.High; L=T.Low; C=T.Close;
    if dataType~=2; V=T.Volume; end
    lag=@(x,k)[nan(k,1);x(1:end-k)]; movstd_nan=@(x,w)movstd(x,[w-1 0],"omitnan");
    SMA10=movmean(C,[9 0],"omitnan"); SMA20=movmean(C,[19 0],"omitnan");
    SMA50=movmean(C,[49 0],"omitnan"); SMA100=movmean(C,[99 0],"omitnan");
    EMA12=ema_custom(C,12); EMA26=ema_custom(C,26);
    ML=EMA12-EMA26; SL=ema_custom(ML,9); MH=ML-SL;
    MOM10=C./lag(C,10)-1; RSI14=rsi_wilder(C,14);
    hH=movmax(H,[13 0],"omitnan"); lL=movmin(L,[13 0],"omitnan");
    SK=100*(C-lL)./max(hH-lL,eps); SD=movmean(SK,[2 0],"omitnan"); WR=-100*(hH-C)./max(hH-lL,eps);
    SMA20b=movmean(C,[19 0],"omitnan"); STD20=movstd_nan(C,20); Up=SMA20b+2*STD20; Lo2=SMA20b-2*STD20;
    BBp=(C-Lo2)./max(Up-Lo2,eps); BBw=(Up-Lo2)./max(SMA20b,eps);
    TR=max([H-L,abs(H-lag(C,1)),abs(L-lag(C,1))],[],2,'omitnan'); ATR14=movmean(TR,[13 0],"omitnan");
    rv=movstd_nan(ret_d,20)*annualizeScale;
    [ADX14,PDI,MDI]=adx_custom(H,L,C,14);
    LR1=lag(ret_d,1); LR2=lag(ret_d,2); LR5=lag(ret_d,5); LR10=lag(ret_d,10);
    if dataType~=2
        dv=sign(ret_d); dv(isnan(dv))=0; OBVd=[NaN;diff(cumsum(dv.*V,'omitnan'))];
        OBV=movsum(OBVd,[19 0],"omitnan")./max(movmean(V,[19 0],"omitnan"),eps);
        CMF=movsum(((C-L)-(H-C))./max(H-L,eps).*V,[19 0],"omitnan")./max(movsum(V,[19 0],"omitnan"),eps);
        VPT=movsum(V.*ret_d,[19 0],"omitnan")./max(movmean(V,[19 0],"omitnan"),eps);
        X=[RSI14,SK,SD,WR,MOM10,SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1,...
           EMA12./C-1,EMA26./C-1,ML,SL,MH,BBp,BBw,ATR14./C,rv,OBV,CMF,VPT,PDI,MDI,ADX14,LR1,LR2,LR5,LR10];
        featNames={'RSI14','StochK','StochD','WilliamsR','MOM10','SMA10rel','SMA20rel','SMA50rel','SMA100rel',...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist','BBpctB','BBwidth','ATR14rel','RollVol20',...
            'OBV','CMF20','VPT','PlusDI14','MinusDI14','ADX14','LagR1','LagR2','LagR5','LagR10'};
    else
        X=[RSI14,SK,SD,WR,MOM10,SMA10./C-1,SMA20./C-1,SMA50./C-1,SMA100./C-1,...
           EMA12./C-1,EMA26./C-1,ML,SL,MH,BBp,BBw,ATR14./C,rv,PDI,MDI,ADX14,LR1,LR2,LR5,LR10];
        featNames={'RSI14','StochK','StochD','WilliamsR','MOM10','SMA10rel','SMA20rel','SMA50rel','SMA100rel',...
            'EMA12rel','EMA26rel','MACD','MACDsig','MACDhist','BBpctB','BBwidth','ATR14rel','RollVol20',...
            'PlusDI14','MinusDI14','ADX14','LagR1','LagR2','LagR5','LagR10'};
    end
end

function plot_pnl(cga,cna,bh,h,ttl)
    rl=numel(cga{1}); mg=NaN(rl,h); mn=NaN(rl,h);
    for ei=1:h; lg=numel(cga{ei}); xi=linspace(1,lg,rl);
        mg(:,ei)=interp1(1:lg,cga{ei},xi); mn(:,ei)=interp1(1:lg,cna{ei},xi); end
    xax=1:rl; ec=[1 .35 .35;1 .75 .1;.2 1 .4;0 .85 1;.85 .4 1];
    clrG=[.2 1 .4]; clrN=[0 .85 1]; clrB=[1 .4 1];
    figure('Name','OOS PnL');
    fill([xax fliplr(xax)],[max(mg,[],2);flipud(min(mg,[],2))]',clrG,'FaceAlpha',.1,'EdgeColor','none'); hold on;
    fill([xax fliplr(xax)],[max(mn,[],2);flipud(min(mn,[],2))]',clrN,'FaceAlpha',.1,'EdgeColor','none');
    hL=gobjects(h,1); for ei=1:h; hL(ei)=plot(xax,mg(:,ei),'Color',[ec(ei,:) .7],'LineWidth',1); end
    hG=plot(xax,mean(mg,2,'omitnan'),'Color',clrG,'LineWidth',2.8);
    hN=plot(xax,mean(mn,2,'omitnan'),'Color',clrN,'LineWidth',2.8);
    bhr=interp1(1:numel(bh),bh,linspace(1,numel(bh),rl)); hB=plot(xax,bhr,'-','Color',clrB,'LineWidth',2);
    yline(0,'k--'); eL=arrayfun(@(i)sprintf('Gross entry %d',i),1:h,'UniformOutput',false);
    legend([hL;hG;hN;hB],[eL,sprintf('Gross mean(%.2f€)',mean(mg(end,:),'omitnan')),...
        sprintf('Net mean(%.2f€)',mean(mn(end,:),'omitnan')),sprintf('B&H(%.2f€)',bhr(end))],...
        'Location','best','Color','none'); grid minor;
    ylabel('Cum PnL (€)'); xlabel('Trade index'); title(ttl,'FontSize',13);
end

function e=ema_custom(x,span); x=x(:); a=2/(span+1); e=nan(size(x)); i0=find(isfinite(x),1);
    if isempty(i0);return;end; e(i0)=x(i0);
    for t=i0+1:numel(x); if ~isfinite(x(t));e(t)=e(t-1);else;e(t)=a*x(t)+(1-a)*e(t-1);end; end; end
function r=rsi_wilder(C,n); C=C(:); d=[NaN;diff(C)];
    r=100-100./(1+wilder_smooth(max(d,0),n)./max(wilder_smooth(max(-d,0),n),eps)); end
function s=wilder_smooth(x,n); x=x(:); s=nan(size(x)); if numel(x)<n;return;end
    s(n)=mean(x(1:n),'omitnan'); for t=n+1:numel(x); s(t)=(s(t-1)*(n-1)+x(t))/n; end; end
function [ADX,pDI,mDI]=adx_custom(H,L,C,n)
    H=H(:);L=L(:);C=C(:); dH=[NaN;diff(H)]; dL=[NaN;diff(L)];
    pDM=(dH>dL).*max(dH,0); mDM=(dL>dH).*max(-dL,0); Cp=[NaN;C(1:end-1)];
    TR=max([H-L,abs(H-Cp),abs(L-Cp)],[],2,'omitnan');
    TRs=wilder_smooth(fillmissing(TR,'previous'),n);
    pDI=100*wilder_smooth(fillmissing(pDM,'constant',0),n)./max(TRs,eps);
    mDI=100*wilder_smooth(fillmissing(mDM,'constant',0),n)./max(TRs,eps);
    DX=100*abs(pDI-mDI)./max(pDI+mDI,eps); ADX=wilder_smooth(fillmissing(DX,'constant',0),n); end
