%% test_NewModels_OneStock.m
% =========================================================================
% VALIDATION SCRIPT - run before the full batch
% Tests ONE stock from each universe through all 3 models x 2 versions
% to catch field mismatches, path errors, and logic bugs early.
%
% Stocks used:
%   SPMIB Daily  : CRL.MI.csv          (mid-size, has volume)
%   DAX Daily    : first _Daily.mat found
%   DAX Weekly   : first _Weekly.mat found
%
% Expected output per stock:
%   6 rows in allResults (GBT-A, RF-A, LSTM-A, GBT-B, RF-B, LSTM-B)
%   No SKIP messages
%   struct2table works without field-mismatch error
% =========================================================================

clear; clc; close all;
rng(42);
tic

%% ---- Paths --------------------------------------------------------------
dataRoot  = fullfile(fileparts(mfilename('fullpath')), '..', 'Data');
spmibPath = fullfile(dataRoot, 'SPMIB Mid Cap');
daxPath   = fullfile(dataRoot, 'DAX 30');

%% ---- File discovery (same logic as main script) -------------------------
spmibFiles  = dir(fullfile(spmibPath, '*.csv'));
daxAllFiles = dir(fullfile(daxPath,   '*.mat'));
daxDFiles   = daxAllFiles(~cellfun(@(n) contains(lower(n),'weekly'), {daxAllFiles.name}));
daxWFiles   = daxAllFiles( cellfun(@(n) contains(lower(n),'weekly'), {daxAllFiles.name}));

fprintf('Files - SPMIB: %d | DAX Daily: %d | DAX Weekly: %d\n', ...
    numel(spmibFiles), numel(daxDFiles), numel(daxWFiles));

% Pick test stocks
% SPMIB: use CRL.MI if present, otherwise first file
spmibIdx = find(strcmpi({spmibFiles.name},'CRL.MI.csv'),1);
if isempty(spmibIdx); spmibIdx = 1; end

testStocks = {
    1, spmibPath, spmibFiles(spmibIdx).name, ...
        strrep(spmibFiles(spmibIdx).name,'.csv','');    % SPMIB
    2, daxPath,   daxDFiles(1).name, ...
        regexprep(daxDFiles(1).name,'_Daily\.mat$','','ignorecase');   % DAX Daily
    2, daxPath,   daxWFiles(1).name, ...
        regexprep(daxWFiles(1).name,'_Weekly\.mat$','','ignorecase');  % DAX Weekly
};

%% ---- Hyperparameter sets (same as main script) --------------------------

% Version A - original
GBT_A  = struct('nTreesGrid',50, 'lrGrid',0.05, 'msGrid',1, ...
                'boostMethod','GentleBoost','K',2);
RF_A   = struct('nTreesGrid',50, 'minLeafGrid',10, 'K',2);
LSTM_A = struct('huGrid',16, 'slGrid',5, 'doGrid',0, ...
                'maxEpochs',10,'miniBatch',32,'patience',2, ...
                'tempScale',3,'thresh_up',0.55,'thresh_dn',0.45,'K',2);
 
GBT_B  = struct('nTreesGrid',50, 'lrGrid',0.05, 'msGrid',1, ...
                'boostMethod','LogitBoost','K',2);
RF_B   = struct('nTreesGrid',50, 'minLeafGrid',10, 'K',2);
LSTM_B = struct('huGrid',16, 'slGrid',5, 'doGrid',0, ...
                'maxEpochs',10,'miniBatch',32,'patience',2, ...
                'tempScale',2,'thresh_up',0.58,'thresh_dn',0.42,'K',2);
%% =========================================================================
%% MAIN TEST LOOP
%% =========================================================================
allResults = [];
nSkip      = 0;

for si = 1:size(testStocks,1)
    dataType = testStocks{si,1};
    path     = testStocks{si,2};
    fname    = testStocks{si,3};
    fname2   = testStocks{si,4};

    fprintf('\n%s\n[%d/3] %s\n%s\n', repmat('=',1,60), si, fname2, repmat('=',1,60));

    configs = {'A', GBT_A, RF_A, LSTM_A; 'B', GBT_B, RF_B, LSTM_B};

    for vi = 1:2
        ver   = configs{vi,1};
        gbtP  = configs{vi,2};
        rfP   = configs{vi,3};
        lstmP = configs{vi,4};

        %% ---- GBT --------------------------------------------------------
        fprintf('\n  >> GBT Version %s\n', ver);
        try
            r = GBTTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], 0, ...
                gbtP.nTreesGrid, gbtP.lrGrid, gbtP.msGrid, gbtP.boostMethod, gbtP.K);
            r.Version = ver;
            allResults = cat_result(allResults, normalise_result(r));
            fprintf('     OK - DirAcc=%.1f%%  NetPnL=%.2f€  AUC=%.3f\n', ...
                r.DirAcc, r.NetPnL, r.AUC);
        catch ME
            fprintf('     SKIP: %s\n', ME.message);
            nSkip = nSkip + 1;
        end

        %% ---- RF ---------------------------------------------------------
        fprintf('\n  >> RF  Version %s\n', ver);
        try
            r = RandomForestTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], 0, ...
                rfP.nTreesGrid, rfP.minLeafGrid, rfP.K);
            r.Version = ver;
            allResults = cat_result(allResults, normalise_result(r));
            fprintf('     OK - DirAcc=%.1f%%  NetPnL=%.2f€  AUC=%.3f  OOB=%.4f\n', ...
                r.DirAcc, r.NetPnL, r.AUC, r.OOB_mean);
        catch ME
            fprintf('     SKIP: %s\n', ME.message);
            nSkip = nSkip + 1;
        end

        %% ---- LSTM -------------------------------------------------------
        fprintf('\n  >> LSTM Version %s\n', ver);
        try
            r = LSTMTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], 0, ...
                lstmP.huGrid, lstmP.slGrid, lstmP.doGrid, ...
                lstmP.maxEpochs, lstmP.miniBatch, lstmP.patience, ...
                lstmP.tempScale, lstmP.thresh_up, lstmP.thresh_dn, lstmP.K);
            r.Version = ver;
            allResults = cat_result(allResults, normalise_result(r));
            fprintf('     OK - DirAcc=%.1f%%  NetPnL=%.2f€  AUC=%.3f\n', ...
                r.DirAcc, r.NetPnL, r.AUC);
        catch ME
            fprintf('     SKIP: %s\n', ME.message);
            nSkip = nSkip + 1;
        end
    end
end

%% =========================================================================
%% VALIDATION CHECKS
%% =========================================================================
fprintf('\n%s\n  VALIDATION SUMMARY\n%s\n', repmat('=',1,60), repmat('=',1,60));
fprintf('Total rows collected : %d  (expected 18 = 3 stocks x 3 models x 2 versions)\n', numel(allResults));
fprintf('Skipped              : %d\n', nSkip);

% Check struct2table works
try
    T = struct2table(allResults);
    fprintf('struct2table         : OK (%d rows x %d cols)\n', height(T), width(T));
    disp(T(:, {'Symbol','Model','TF','Version','DirAcc','NetPnL','Sharpe','AUC','OOB_mean'}));
catch ME
    fprintf('struct2table         : FAILED - %s\n', ME.message);
end

% Check no all-NaN columns for the key metrics
keyFields = {'DirAcc','NetPnL','Sharpe','AUC'};
for f = keyFields
    nValid = sum(isfinite(T.(f{1})));
    fprintf('%-10s finite values: %d/%d\n', f{1}, nValid, height(T));
end

%% =========================================================================
%% ANALYSIS SMOKE TEST
%% Tests every section of run_NewModels_Research.m on the 18-row mini table.
%% If anything errors here it will also error in the full batch.
%% =========================================================================
fprintf('\n%s\n  ANALYSIS SMOKE TEST\n%s\n',repmat('-',1,60),repmat('-',1,60));
nFail = 0;

% Build Universe column (same logic as main script)
symbols  = T.Symbol;
models   = T.Model;
tfs      = T.TF;
versions = T.Version;

universe = cell(height(T),1);
for i = 1:height(T)
    if strcmp(tfs{i},'Weekly');       universe{i} = 'DAX Weekly';
    elseif strcmp(tfs{i},'Daily') && ~contains(symbols{i},'.')
                                      universe{i} = 'DAX Daily';
    else;                             universe{i} = 'SPMIB Daily';
    end
end
T.Universe = universe;

% 1) Summary table loop
try
    mdlList = {'GBT','RF','LSTM'};
    uniList = {'SPMIB Daily','DAX Daily','DAX Weekly'};
    verList = {'A','B'};
    for mi=1:3; for ui=1:3; for vi=1:2
        mask = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,verList{vi});
        if sum(mask)>0
            mean(T.DirAcc(mask),'omitnan');
        end
    end; end; end
    fprintf('[OK] Summary table loop\n');
catch ME; fprintf('[FAIL] Summary table loop: %s\n',ME.message); nFail=nFail+1; end

% 2) Figure 1 - scatter DirAcc vs NetPnL
try
    f=figure('Visible','off');
    hold on;
    clrMap = containers.Map({'GBT','RF','LSTM'},{[.85 .30 .10],[.10 .55 .85],[.13 .70 .13]});
    mkrMap = containers.Map({'SPMIB Daily','DAX Daily','DAX Weekly'},{'o','s','^'});
    maskA  = strcmp(versions,'A');  TA = T(maskA,:);
    for mi=1:3; for ui=1:3
        m=strcmp(TA.Model,mdlList{mi})&strcmp(TA.Universe,uniList{ui});
        if sum(m)>0
            scatter(TA.DirAcc(m),TA.NetPnL(m),50,clrMap(mdlList{mi}),mkrMap(uniList{ui}),'filled');
        end
    end; end
    close(f);
    fprintf('[OK] Figure 1 - scatter DirAcc vs NetPnL\n');
catch ME; fprintf('[FAIL] Figure 1: %s\n',ME.message); nFail=nFail+1; end

% 3) Figure 3 - bar DirAcc grid
try
    da_grid=nan(3,3,2);
    for mi=1:3;for ui=1:3;for vi=1:2
        m=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,verList{vi});
        if sum(m)>0; da_grid(mi,ui,vi)=mean(T.DirAcc(m),'omitnan'); end
    end;end;end
    reshape(da_grid(:,:,1),1,9);   % just check reshape works
    fprintf('[OK] Figure 3 - DirAcc bar grid\n');
catch ME; fprintf('[FAIL] Figure 3: %s\n',ME.message); nFail=nFail+1; end

% 4) Figure 5 - per-stock sort
try
    uniqS=unique(symbols);
    arrayfun(@(s) mean(T.NetPnL(strcmp(symbols,s{1})&strcmp(versions,'A')),'omitnan'), uniqS);
    fprintf('[OK] Figure 5 - per-stock sort\n');
catch ME; fprintf('[FAIL] Figure 5: %s\n',ME.message); nFail=nFail+1; end

% 5) Clustering
try
    TA2=T(strcmp(versions,'A'),:);
    sharpeW=TA2.Sharpe; lo=prctile(sharpeW,5); hi=prctile(sharpeW,95);
    sharpeW=min(max(sharpeW,lo),hi);
    features=[TA2.DirAcc,sharpeW,TA2.NetPnL];
    bad=any(~isfinite(features),2); TA2(bad,:)=[]; features(bad,:)=[];
    mu_f=mean(features,1); sd_f=std(features,0,1); sd_f(sd_f==0)=1;
    Z=(features-mu_f)./sd_f;
    rng(42); [idx,~]=kmeans(Z,3,'Replicates',5,'Distance','sqeuclidean');
    fprintf('[OK] Clustering (k=3, n=%d)\n',numel(idx));
catch ME; fprintf('[FAIL] Clustering: %s\n',ME.message); nFail=nFail+1; end

% 6) Delta table
try
    for mi=1:3;for ui=1:3
        mA=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,'A');
        mB=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,'B');
        if sum(mA)>0&&sum(mB)>0
            mean(T.DirAcc(mB),'omitnan')-mean(T.DirAcc(mA),'omitnan');
        end
    end;end
    fprintf('[OK] Delta table (A vs B)\n');
catch ME; fprintf('[FAIL] Delta table: %s\n',ME.message); nFail=nFail+1; end

%% ---- Final verdict -------------------------------------------------------
fprintf('\nElapsed: %.1f s\n', toc);
if nSkip==0 && nFail==0
    fprintf('\n>>> ALL CHECKS PASSED - safe to run the full batch script.\n\n');
elseif nSkip>0 && nFail==0
    fprintf('\n>>> Analysis OK but %d models skipped - investigate skips before full batch.\n\n',nSkip);
else
    fprintf('\n>>> %d model skips + %d analysis failures - fix before running full batch.\n\n',nSkip,nFail);
end

%% =========================================================================
%% LOCAL HELPERS  (identical to run_NewModels_Research.m)
%% =========================================================================

function r = normalise_result(r)
% Strip variable-length array fields; ensure all scalar/string fields exist.
    commonScalar = {'DirAcc','F1','AUC','GrossPnL','NetPnL','Sharpe','OOB_mean'};
    for f = commonScalar
        if ~isfield(r,f{1}); r.(f{1}) = NaN; end
    end
    commonStr = {'Symbol','Model','TF','Version'};
    for f = commonStr
        if ~isfield(r,f{1}); r.(f{1}) = ''; end
    end
    arrayFields = {'NTrees_used','LR_used','MS_used','MLeaf_used', ...
                   'HU_used','SL_used','DO_used','Epochs_used', ...
                   'FeatImp_mean','FeatNames'};
    for f = arrayFields
        if isfield(r,f{1}); r = rmfield(r,f{1}); end
    end
end

function out = cat_result(existing, newRow)
% Safe struct-array concat - fills missing fields with NaN/'' on both sides.
    if isempty(existing)
        out = newRow;
        return;
    end
    fE = fieldnames(existing);
    fN = fieldnames(newRow);
    for f = fN'
        if ~ismember(f{1},fE)
            if isnumeric(newRow.(f{1}))
                [existing.(f{1})] = deal(NaN);
            else
                [existing.(f{1})] = deal('');
            end
        end
    end
    for f = fE'
        if ~ismember(f{1},fN)
            if isnumeric(existing(1).(f{1}))
                newRow.(f{1}) = NaN;
            else
                newRow.(f{1}) = '';
            end
        end
    end
    out = [existing; newRow];
end