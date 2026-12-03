%% run_NewModels_Research.m
% =========================================================================
% Walk-Forward Research Script
% Models  : GBT (GentleBoost), Random Forest (TreeBagger), LSTM (trainNetwork)
% Universe: SPMIB Mid Cap (daily) | DAX 30 daily | DAX 30 weekly
% Versions: Version A (original params) | Version B (tuned params)
%
% OUTPUT
%   - allResults.mat  - full struct array
%   - T_full table    - all runs
%   - 6 comparison figures  (scatter + bar + table)
%   - ClusterResults_NewModels.mat
%
% DATA STRUCTURE (confirmed)
%   SPMIB : Data/SPMIB Mid Cap/*.csv
%           dataType=1, TF='Daily'
%   DAX   : Data/DAX 30/*.mat
%           Daily files  contain '_Daily'  in name  -> TF='Daily',  dataType=2
%           Weekly files contain '_Weekly' in name  -> TF='Weekly', dataType=2
%           Both in same folder - split by contains(lower(name),'weekly')
% =========================================================================

clear; clc; close all;
rng(42);
tic

%% =========================================================================
%% 1. PATHS & FILE DISCOVERY
%% =========================================================================
dataRoot  = fullfile(fileparts(mfilename('fullpath')), '..', 'Data');
spmibPath = fullfile(dataRoot, 'SPMIB Mid Cap');
daxPath   = fullfile(dataRoot, 'DAX 30');


plotparam = 0;   % 0 = silent batch.  Set 1 to see plots per stock.

spmibFiles = dir(fullfile(spmibPath, '*.csv'));
daxAllFiles= dir(fullfile(daxPath,   '*.mat'));

% Split DAX daily vs weekly by filename
daxDFiles  = daxAllFiles(~cellfun(@(n) contains(lower(n),'weekly'), {daxAllFiles.name}));
daxWFiles  = daxAllFiles( cellfun(@(n) contains(lower(n),'weekly'), {daxAllFiles.name}));

fprintf('Files found - SPMIB: %d | DAX Daily: %d | DAX Weekly: %d\n', ...
    numel(spmibFiles), numel(daxDFiles), numel(daxWFiles));

%% =========================================================================
%% 2. HYPERPARAMETER SETS
%% =========================================================================

% ---- Version A: EXACT prof params - do not change ----
% GBT:  3x3x3 = 27 combos, K=10
% RF:   3x4   = 12 combos, K=10  (prof had nTrees=[50,100,200,500])
% LSTM: 3x3x2 = 18 combos, K=5, 100 epochs
GBT_A  = struct('nTreesGrid',   [50,100,200], ...
                'lrGrid',       [0.01,0.05,0.10], ...
                'msGrid',       [1,2,4], ...
                'boostMethod',  'GentleBoost', ...
                'K',            10);

RF_A   = struct('nTreesGrid',   [50,100,200,500], ...
                'minLeafGrid',  [1,5,10,20], ...
                'K',            10);

LSTM_A = struct('huGrid',       [16,32,64], ...
                'slGrid',       [5,10,20], ...
                'doGrid',       [0,0.2], ...
                'maxEpochs',    100, ...
                'miniBatch',    32, ...
                'patience',     10, ...
                'tempScale',    3, ...
                'thresh_up',    0.55, ...
                'thresh_dn',    0.45, ...
                'K',            5);

% ---- Version B: Tuned - smarter values, not more of them ----
%
% GBT: drop lr=0.01 (too slow to converge, always loses CV),
%      drop nTrees=50 (underfits), keep 100/200/300 + lr=0.05/0.10
%      LogitBoost for better probability calibration
%      -> 3x2x2 = 12 combos (was 4x4x3=48), K=5
%
% RF:  drop minLeaf=1 (overfits on short SPMIB series),
%      drop nTrees=50, keep 100/200/300 + minLeaf=5/10/20
%      -> 3x3 = 9 combos (was 4x5=20), K=5
%
% LSTM: drop HU=16 (underpowered), keep 32/64
%       drop seqLen=15 for daily (too long relative to trainWindow),
%       keep 5/10 daily, 10/15 weekly handled by TF auto-detect
%       tighter thresholds: 0.58/0.42 -> fewer but higher-conviction trades
%       tempScale=2 -> softer probs, better calibration
%       -> 2x2x2 = 8 combos, K=3, epochs=50, patience=5
GBT_B  = struct('nTreesGrid',   [100,200,300], ...
                'lrGrid',       [0.05,0.10], ...
                'msGrid',       [1,2], ...
                'boostMethod',  'LogitBoost', ...
                'K',            5);

RF_B   = struct('nTreesGrid',   [100,200,300], ...
                'minLeafGrid',  [5,10,20], ...
                'K',            5);

LSTM_B = struct('huGrid',       [32,64], ...
                'slGrid',       [5,10], ...
                'doGrid',       [0,0.2], ...
                'maxEpochs',    50, ...
                'miniBatch',    32, ...
                'patience',     5, ...
                'tempScale',    2, ...
                'thresh_up',    0.58, ...
                'thresh_dn',    0.42, ...
                'K',            3);

%% =========================================================================
%% 3. HELPER - run one stock through all models + both param sets
%% =========================================================================
function rowArr = run_stock(dataType, path, fname, fname2, TF, plotparam, ...
                            GBT_A, RF_A, LSTM_A, GBT_B, RF_B, LSTM_B)
% Runs GBT + RF + LSTM (Version A and B) on one stock.
% Returns a struct array (up to 6 rows - 3 models x 2 versions).
% Skips silently on error.
% All result structs are normalised to the same field set before concatenation
% so that [rowArr; r] never throws a field-mismatch error.

    rowArr = [];

    configs = {'A', GBT_A, RF_A, LSTM_A; 'B', GBT_B, RF_B, LSTM_B};

    for vi = 1:2
        ver   = configs{vi,1};
        gbtP  = configs{vi,2};
        rfP   = configs{vi,3};
        lstmP = configs{vi,4};

        % GBT
        try
            r = GBTTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], plotparam, ...
                gbtP.nTreesGrid, gbtP.lrGrid, gbtP.msGrid, ...
                gbtP.boostMethod, gbtP.K);
            r.Version = ver;
            rowArr = cat_result(rowArr, normalise_result(r));
        catch ME
            fprintf('  GBT-%s SKIP (%s): %s\n', ver, fname2, ME.message);
        end

        % Random Forest
        try
            r = RandomForestTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], plotparam, ...
                rfP.nTreesGrid, rfP.minLeafGrid, rfP.K);
            r.Version = ver;
            rowArr = cat_result(rowArr, normalise_result(r));
        catch ME
            fprintf('  RF-%s SKIP (%s): %s\n', ver, fname2, ME.message);
        end

        % LSTM
        try
            r = LSTMTradingWalkForward(dataType, path, fname, fname2, ...
                [], [], [], plotparam, ...
                lstmP.huGrid, lstmP.slGrid, lstmP.doGrid, ...
                lstmP.maxEpochs, lstmP.miniBatch, lstmP.patience, ...
                lstmP.tempScale, lstmP.thresh_up, lstmP.thresh_dn, lstmP.K);
            r.Version = ver;
            rowArr = cat_result(rowArr, normalise_result(r));
        catch ME
            fprintf('  LSTM-%s SKIP (%s): %s\n', ver, fname2, ME.message);
        end
    end
end

function r = normalise_result(r)
% NORMALISE_RESULT  Ensure every result struct has the same scalar/string
% fields used by the analysis section.  Model-specific extras (FeatImp,
% NTrees_used, HU_used, etc.) are kept but array fields that differ in size
% across models are removed so struct2table / concatenation works cleanly.

    % --- required common fields (fill with NaN / '' if absent) ---
    commonScalar = {'DirAcc','F1','AUC','GrossPnL','NetPnL','Sharpe'};
    for f = commonScalar
        if ~isfield(r, f{1}); r.(f{1}) = NaN; end
    end
    commonStr = {'Symbol','Model','TF','Version'};
    for f = commonStr
        if ~isfield(r, f{1}); r.(f{1}) = ''; end
    end

    % --- remove array fields that differ in length across models ---
    % (these can't be columns in a flat table and cause concat errors)
    arrayFields = {'NTrees_used','LR_used','MS_used', ...
                   'NTrees_used','MLeaf_used', ...
                   'HU_used','SL_used','DO_used','Epochs_used', ...
                   'FeatImp_mean','FeatNames'};
    for f = arrayFields
        if isfield(r, f{1}); r = rmfield(r, f{1}); end
    end
    % OOB_mean is a scalar unique to RF - keep it, fill NaN elsewhere
    if ~isfield(r,'OOB_mean'); r.OOB_mean = NaN; end
end

function out = cat_result(existing, newRow)
% CAT_RESULT  Safe struct-array concatenation.
% If existing is empty just return newRow.
% Otherwise add any missing fields (as NaN/'') to both sides before [;].
    if isempty(existing)
        out = newRow;
        return;
    end
    % Merge field sets: add missing fields to each side
    fE = fieldnames(existing);
    fN = fieldnames(newRow);
    for f = fN'
        if ~ismember(f{1}, fE)
            % field in newRow but not in existing - add NaN column to existing
            if isnumeric(newRow.(f{1}))
                [existing.(f{1})] = deal(NaN);
            else
                [existing.(f{1})] = deal('');
            end
        end
    end
    for f = fE'
        if ~ismember(f{1}, fN)
            if isnumeric(existing(1).(f{1}))
                newRow.(f{1}) = NaN;
            else
                newRow.(f{1}) = '';
            end
        end
    end
    out = [existing; newRow];
end

%% =========================================================================
%% 4. MAIN BATCH LOOP
%% =========================================================================
allResults = [];

%% ---- SPMIB Mid Cap - Daily ----
fprintf('\n========== SPMIB Mid Cap - Daily ==========\n');
for i = 1:numel(spmibFiles)
    fname = spmibFiles(i).name;
    if contains(lower(fname),'dividend'); continue; end
    fname2 = strrep(fname,'.csv','');
    fprintf('\n[SPMIB %d/%d] %s\n', i, numel(spmibFiles), fname2);
    rows = run_stock(1, spmibPath, fname, fname2, 'Daily', plotparam, ...
                     GBT_A, RF_A, LSTM_A, GBT_B, RF_B, LSTM_B);
    allResults = [allResults; rows]; %#ok<AGROW>
end

%% ---- DAX 30 - Daily ----
fprintf('\n========== DAX 30 - Daily ==========\n');
for i = 1:numel(daxDFiles)
    fname  = daxDFiles(i).name;
    fname2 = regexprep(fname, '_Daily\.mat$', '', 'ignorecase');
    fprintf('\n[DAX-D %d/%d] %s\n', i, numel(daxDFiles), fname2);
    rows = run_stock(2, daxPath, fname, fname2, 'Daily', plotparam, ...
                     GBT_A, RF_A, LSTM_A, GBT_B, RF_B, LSTM_B);
    allResults = [allResults; rows]; %#ok<AGROW>
end

%% ---- DAX 30 - Weekly ----
fprintf('\n========== DAX 30 - Weekly ==========\n');
for i = 1:numel(daxWFiles)
    fname  = daxWFiles(i).name;
    fname2 = regexprep(fname, '_Weekly\.mat$', '', 'ignorecase');
    fprintf('\n[DAX-W %d/%d] %s\n', i, numel(daxWFiles), fname2);
    rows = run_stock(2, daxPath, fname, fname2, 'Weekly', plotparam, ...
                     GBT_A, RF_A, LSTM_A, GBT_B, RF_B, LSTM_B);
    allResults = [allResults; rows]; %#ok<AGROW>
end

%% =========================================================================
%% 5. BUILD TABLE
%% =========================================================================
T = struct2table(allResults);
save('NewModels_Results.mat', 'allResults', 'T');
fprintf('\nSaved %d rows to NewModels_Results.mat\n', height(T));

% Convenience column vectors
symbols  = T.Symbol;
models   = T.Model;      % 'GBT' | 'RF' | 'LSTM'
tfs      = T.TF;         % 'Daily' | 'Weekly'
versions = T.Version;    % 'A' | 'B'

% Universe label (SPMIB Daily / DAX Daily / DAX Weekly)
universe = cell(height(T),1);
for i = 1:height(T)
    if strcmp(tfs{i},'Weekly')
        universe{i} = 'DAX Weekly';
    elseif any(strcmp(symbols{i}, {spmibFiles.name}))   % rough check
        universe{i} = 'SPMIB Daily';
    else
        % Check if symbol matches a DAX name
        daxNames = cellfun(@(f) regexprep(f,'_Daily\.mat$','','ignorecase'), ...
                           {daxDFiles.name}, 'UniformOutput', false);
        if any(strcmp(symbols{i}, daxNames))
            universe{i} = 'DAX Daily';
        else
            universe{i} = 'SPMIB Daily';   % fallback
        end
    end
end
T.Universe = universe;

%% =========================================================================
%% 6. SUMMARY TABLE (printed)
%% =========================================================================
fprintf('\n%s\n', repmat('=',1,70));
fprintf('  SUMMARY: Mean metrics by Model x Universe x Version\n');
fprintf('%s\n', repmat('=',1,70));

mdlList = {'GBT','RF','LSTM'};
uniList = {'SPMIB Daily','DAX Daily','DAX Weekly'};
verList = {'A','B'};

for mi = 1:numel(mdlList)
  for ui = 1:numel(uniList)
    for vi = 1:numel(verList)
        mask = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,verList{vi});
        if sum(mask)==0; continue; end
        fprintf('%-5s | %-12s | Ver %s | n=%3d | DirAcc=%5.1f%% | NetPnL=%7.2f€ | Sharpe=%6.3f | AUC=%.3f\n', ...
            mdlList{mi}, uniList{ui}, verList{vi}, sum(mask), ...
            mean(T.DirAcc(mask),'omitnan'), ...
            mean(T.NetPnL(mask),'omitnan'), ...
            mean(T.Sharpe(mask),'omitnan'), ...
            mean(T.AUC(mask),'omitnan'));
    end
  end
end

%% =========================================================================
%% 7. FIGURE 1 - Scatter: DirAcc vs NetPnL (Version A, coloured by model)
%% =========================================================================
maskA = strcmp(versions,'A');
TA    = T(maskA,:);

clrMap = containers.Map({'GBT','RF','LSTM'}, ...
    {[0.85 0.30 0.10], [0.10 0.55 0.85], [0.13 0.70 0.13]});
mkrMap = containers.Map({'SPMIB Daily','DAX Daily','DAX Weekly'}, ...
    {'o','s','^'});

figure('Name','Scatter: DirAcc vs NetPnL (Version A, all universes)','Position',[50 50 900 600]);
hold on;
for mi = 1:numel(mdlList)
  for ui = 1:numel(uniList)
    m = strcmp(TA.Model,mdlList{mi}) & strcmp(TA.Universe,uniList{ui});
    if sum(m)==0; continue; end
    scatter(TA.DirAcc(m), TA.NetPnL(m), 50, clrMap(mdlList{mi}), ...
        mkrMap(uniList{ui}), 'filled', 'MarkerFaceAlpha', 0.65, ...
        'DisplayName', sprintf('%s | %s', mdlList{mi}, uniList{ui}));
  end
end
xline(50, 'k--', 'LineWidth', 1.2);
yline(0,  'k--', 'LineWidth', 1.2);
xlabel('Directional Accuracy (%)', 'FontSize', 12);
ylabel('Net PnL (€)', 'FontSize', 12);
title('Scatter: DirAcc vs Net PnL - Version A (GBT | RF | LSTM)', 'FontSize', 14);
legend('Location', 'best', 'FontSize', 8); grid minor;

%% =========================================================================
%% 8. FIGURE 2 - Scatter: DirAcc vs NetPnL, Version A vs B overlaid (GBT only)
%% =========================================================================
figure('Name','Scatter: Ver A vs B - GBT (DirAcc vs NetPnL)','Position',[80 80 900 600]);
hold on;
verClr = containers.Map({'A','B'},{[0.40 0.40 0.40],[0.85 0.20 0.20]});
for vi = 1:numel(verList)
    m = strcmp(T.Model,'GBT') & strcmp(T.Version,verList{vi});
    scatter(T.DirAcc(m), T.NetPnL(m), 55, verClr(verList{vi}), 'filled', ...
        'MarkerFaceAlpha', 0.7, 'DisplayName', sprintf('GBT Version %s',verList{vi}));
end
xline(50,'k--','LineWidth',1.2); yline(0,'k--','LineWidth',1.2);
xlabel('Directional Accuracy (%)','FontSize',12);
ylabel('Net PnL (€)','FontSize',12);
title('GBT - Version A vs Version B (DirAcc vs Net PnL)','FontSize',14);
legend('FontSize',10); grid minor;

%% =========================================================================
%% 9. FIGURE 3 - Bar: Mean DirAcc per Model x Universe x Version
%% =========================================================================
nM = numel(mdlList);  nU = numel(uniList);  nV = numel(verList);

da_grid = nan(nM, nU, nV);
for mi=1:nM; for ui=1:nU; for vi=1:nV
    m = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,verList{vi});
    if sum(m)>0; da_grid(mi,ui,vi) = mean(T.DirAcc(m),'omitnan'); end
end; end; end

figure('Name','Bar: Mean DirAcc - Model x Universe x Version','Position',[110 110 1100 520]);
nGroups = nM*nU;   % 9 groups
xpos    = 1:nGroups;
bw      = 0.38;
barValsA = reshape(da_grid(:,:,1), 1, nGroups);
barValsB = reshape(da_grid(:,:,2), 1, nGroups);

bar(xpos-bw/2, barValsA, bw, 'FaceColor', [0.50 0.50 0.50], 'DisplayName','Version A');
hold on;
bar(xpos+bw/2, barValsB, bw, 'FaceColor', [0.20 0.60 0.85], 'DisplayName','Version B');
yline(50,'k--','LineWidth',1.2,'DisplayName','50% baseline');

xLabels = arrayfun(@(mi,ui) sprintf('%s\n%s',mdlList{mi},uniList{ui}), ...
    repmat((1:nM)',1,nU)', repmat(1:nU,nM,1)', 'UniformOutput',false);
set(gca,'XTick',xpos,'XTickLabel',xLabels(:),'XTickLabelRotation',30,'FontSize',8);
ylabel('Mean Directional Accuracy (%)','FontSize',12);
title('Mean DirAcc - Model x Universe x Version A vs B','FontSize',14);
legend('Location','southeast'); grid minor;
ylim([max(0,min(barValsA,barValsB,'omitnan')-3), max(barValsA,barValsB,'omitnan')+3]);

%% =========================================================================
%% 10. FIGURE 4 - Bar: Mean Net PnL per Model x Universe x Version
%% =========================================================================
pnl_grid = nan(nM, nU, nV);
for mi=1:nM; for ui=1:nU; for vi=1:nV
    m = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,verList{vi});
    if sum(m)>0; pnl_grid(mi,ui,vi) = mean(T.NetPnL(m),'omitnan'); end
end; end; end

figure('Name','Bar: Mean Net PnL - Model x Universe x Version','Position',[140 140 1100 520]);
bwP     = 0.38;
pnlA    = reshape(pnl_grid(:,:,1),1,nGroups);
pnlB    = reshape(pnl_grid(:,:,2),1,nGroups);

bar(xpos-bwP/2, pnlA, bwP, 'FaceColor', [0.50 0.50 0.50], 'DisplayName','Version A');
hold on;
bar(xpos+bwP/2, pnlB, bwP, 'FaceColor', [0.85 0.30 0.10], 'DisplayName','Version B');
yline(0,'k--','LineWidth',1.2);

set(gca,'XTick',xpos,'XTickLabel',xLabels(:),'XTickLabelRotation',30,'FontSize',8);
ylabel('Mean Net PnL (€)','FontSize',12);
title('Mean Net PnL - Model x Universe x Version A vs B','FontSize',14);
legend('Location','best'); grid minor;

%% =========================================================================
%% 11. FIGURE 5 - Per-stock bar: top 15 best and worst by mean NetPnL (Version A)
%% =========================================================================
uniqStocks = unique(symbols);
meanPnL_s  = arrayfun(@(s) mean(T.NetPnL(strcmp(symbols,s{1}) & strcmp(versions,'A')),'omitnan'), ...
                       uniqStocks);
[sortedPnL, si] = sort(meanPnL_s,'descend');
sortedStocks    = uniqStocks(si);

nShow = 15;
topIdx = 1:min(nShow,numel(sortedPnL));
botIdx = max(1,numel(sortedPnL)-nShow+1):numel(sortedPnL);

figure('Name','Top/Bottom stocks by mean Net PnL (Version A)','Position',[170 170 1100 460]);

subplot(1,2,1);
pnlTop = sortedPnL(topIdx);
bh = bar(pnlTop,'FaceColor','flat');
bh.CData = repmat([0.13 0.70 0.13],numel(pnlTop),1);
set(gca,'XTick',1:numel(topIdx),'XTickLabel',sortedStocks(topIdx),'XTickLabelRotation',45,'FontSize',7);
yline(0,'k--'); ylabel('Mean Net PnL (€)','FontSize',11);
title('Top 15 stocks','FontSize',13); grid minor;

subplot(1,2,2);
pnlBot = sortedPnL(botIdx);
bh2 = bar(pnlBot,'FaceColor','flat');
bh2.CData = repmat([0.85 0.15 0.15],numel(pnlBot),1);
set(gca,'XTick',1:numel(botIdx),'XTickLabel',sortedStocks(botIdx),'XTickLabelRotation',45,'FontSize',7);
yline(0,'k--'); ylabel('Mean Net PnL (€)','FontSize',11);
title('Bottom 15 stocks','FontSize',13); grid minor;

sgtitle('Mean Net PnL per Stock - all models (Version A)','FontSize',14);

%% =========================================================================
%% 12. FIGURE 6 - Scatter: AUC vs DirAcc, coloured by model (Version A)
%% =========================================================================
figure('Name','Scatter: AUC vs DirAcc (Version A)','Position',[200 200 900 550]);
hold on;
for mi = 1:numel(mdlList)
    m = strcmp(TA.Model,mdlList{mi});
    scatter(TA.DirAcc(m), TA.AUC(m), 55, clrMap(mdlList{mi}), 'filled', ...
        'MarkerFaceAlpha',0.65, 'DisplayName', mdlList{mi});
end
xline(50,'k--','LineWidth',1.2); yline(0.5,'k:','LineWidth',1.2);
xlabel('Directional Accuracy (%)','FontSize',12);
ylabel('AUC','FontSize',12);
title('AUC vs Directional Accuracy - Version A (all universes)','FontSize',14);
legend('FontSize',11); grid minor;

%% =========================================================================
%% 13. CLUSTERING (Version A, k=3)
%% =========================================================================
TA2 = T(strcmp(versions,'A'),:);

% Winsorise Sharpe at 5th/95th to prevent outliers dominating
sharpeW = TA2.Sharpe;
lo = prctile(sharpeW,5);  hi = prctile(sharpeW,95);
sharpeW = min(max(sharpeW,lo),hi);

features = [TA2.DirAcc, sharpeW, TA2.NetPnL];
bad = any(~isfinite(features),2);
if any(bad)
    fprintf('Clustering: removing %d rows with non-finite features.\n',sum(bad));
    TA2(bad,:) = [];  features(bad,:) = [];
end

mu_f = mean(features,1);  sd_f = std(features,0,1);  sd_f(sd_f==0)=1;
Z    = (features-mu_f)./sd_f;

rng(42);
[idx, centroids] = kmeans(Z, 3, 'Replicates',20,'Distance','sqeuclidean');
centroidsRaw = centroids.*sd_f + mu_f;
[~, rankOrd]    = sort(centroidsRaw(:,3),'descend');

clusterNames = cell(3,1);
clusterNames{rankOrd(1)} = 'Good';
clusterNames{rankOrd(2)} = 'Normal';
clusterNames{rankOrd(3)} = 'Bad';

clusterLabel = clusterNames(idx);
TA2.Cluster  = clusterLabel;

fprintf('\n%s\n  CLUSTERING (k=3, Version A)\n%s\n',repmat('=',1,60),repmat('=',1,60));
clrC = containers.Map({'Good','Normal','Bad'}, ...
    {[0.13 0.70 0.13],[0.20 0.45 0.85],[0.85 0.15 0.15]});
for c = 1:3
    lbl  = clusterNames{c};
    mask = idx==c;
    fprintf('\n--- %s (n=%d) ---\n',lbl,sum(mask));
    fprintf('  Centroid: DirAcc=%.1f%% | Sharpe=%.3f | NetPnL=%.2f€\n', ...
        centroidsRaw(c,1), centroidsRaw(c,2), centroidsRaw(c,3));
end

% Scatter cluster - Net PnL vs DirAcc
dotLabels = strcat(TA2.Symbol,'|',TA2.Model,'|',TA2.TF);
addTxt = @(xs,ys,labs) arrayfun(@(j) text(xs(j),ys(j),['  ' labs{j}], ...
    'FontSize',5,'Interpreter','none'),1:numel(xs));

figure('Name','Cluster: Net PnL vs DirAcc (Version A)','Position',[230 230 900 580]);
hold on;
for c = 1:3
    m = idx==c;
    scatter(TA2.DirAcc(m),TA2.NetPnL(m),55,clrC(clusterNames{c}),'filled', ...
        'DisplayName',clusterNames{c},'MarkerFaceAlpha',0.75);
    addTxt(TA2.DirAcc(m),TA2.NetPnL(m),dotLabels(m));
end
xline(50,'k--','LineWidth',1.2); yline(0,'k--','LineWidth',1.2);
xlabel('Directional Accuracy (%)','FontSize',12);
ylabel('Net PnL (€)','FontSize',12);
title('Cluster: Net PnL vs DirAcc - GBT | RF | LSTM (Version A)','FontSize',14);
legend('Location','best'); grid minor;

save('ClusterResults_NewModels.mat','TA2','idx','clusterNames','centroidsRaw');
fprintf('\nCluster results saved to ClusterResults_NewModels.mat\n');

%% =========================================================================
%% 14. PRINTED COMPARISON TABLE: Version A vs B per model
%% =========================================================================
fprintf('\n%s\n  VERSION A vs B - Mean improvement\n%s\n', ...
    repmat('-',1,70),repmat('-',1,70));
fprintf('%-5s | %-12s | ΔDirAcc  | ΔNetPnL  | ΔSharpe\n','Model','Universe');
fprintf('%s\n',repmat('-',1,70));
for mi = 1:numel(mdlList)
  for ui = 1:numel(uniList)
    mA = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,'A');
    mB = strcmp(models,mdlList{mi}) & strcmp(universe,uniList{ui}) & strcmp(versions,'B');
    if sum(mA)==0 || sum(mB)==0; continue; end
    dDA  = mean(T.DirAcc(mB),'omitnan') - mean(T.DirAcc(mA),'omitnan');
    dPnL = mean(T.NetPnL(mB),'omitnan') - mean(T.NetPnL(mA),'omitnan');
    dSh  = mean(T.Sharpe(mB),'omitnan') - mean(T.Sharpe(mA),'omitnan');
    fprintf('%-5s | %-12s | %+6.2f%%  | %+7.2f€  | %+7.3f\n', ...
        mdlList{mi}, uniList{ui}, dDA, dPnL, dSh);
  end
end

fprintf('\n\nTotal run time: %.1f min\n',toc/60);