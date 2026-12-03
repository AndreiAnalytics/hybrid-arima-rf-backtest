%% plot_NewModels_Results.m
% =========================================================================
% Standalone plotting script - runs on T already in workspace.
% load('NewModels_Results.mat') first if needed.
% =========================================================================

close all;

if ~exist('T','var')
    error('T not found. Run run_NewModels_Research.m first or load NewModels_Results.mat');
end
fprintf('Plotting %d rows...\n', height(T));

symbols  = T.Symbol;
models   = T.Model;
versions = T.Version;
universe = T.Universe;

mdlList = {'GBT','RF','LSTM'};
uniList = {'SPMIB Daily','DAX Daily','DAX Weekly'};
verList = {'A','B'};

clrGBT  = [0.85 0.30 0.10];
clrRF   = [0.10 0.55 0.85];
clrLSTM = [0.13 0.70 0.13];
clrMap  = containers.Map({'GBT','RF','LSTM'},{clrGBT,clrRF,clrLSTM});
clrVerA = [0.55 0.55 0.55];
clrVerB = [0.20 0.55 0.85];

maskA = strcmp(versions,'A');
TA    = T(maskA,:);

%% =========================================================================
%% FIGURE 1 - Scatter: DirAcc vs NetPnL, Version A
%% colour=model, marker shape=universe
%% =========================================================================
mkrList = {'o','s','^'};
figure('Name','Fig1: DirAcc vs NetPnL (Version A)','Position',[50 50 950 600]);
hold on;
hLeg=[]; legLbl={};
for mi=1:3
    for ui=1:3
        m=strcmp(TA.Model,mdlList{mi})&strcmp(TA.Universe,uniList{ui});
        if sum(m)==0; continue; end
        h=scatter(TA.DirAcc(m),TA.NetPnL(m),55,clrMap(mdlList{mi}),mkrList{ui},...
            'filled','MarkerFaceAlpha',0.65);
        hLeg(end+1)=h; legLbl{end+1}=sprintf('%s | %s',mdlList{mi},uniList{ui}); %#ok
    end
end
xline(50,'k--','LineWidth',1.2,'HandleVisibility','off');
yline(0, 'k--','LineWidth',1.2,'HandleVisibility','off');
xlabel('Directional Accuracy (%)','FontSize',12); ylabel('Net PnL (€)','FontSize',12);
title('DirAcc vs Net PnL - Version A  (colour=model, shape=universe)','FontSize',13);
legend(hLeg,legLbl,'Location','best','FontSize',8); grid minor;

%% =========================================================================
%% FIGURE 2 - Scatter: Version A vs B, one panel per model
%% =========================================================================
figure('Name','Fig2: Version A vs B per model','Position',[80 80 1300 420]);
for mi=1:3
    subplot(1,3,mi); hold on;
    for vi=1:2
        m=strcmp(T.Model,mdlList{mi})&strcmp(T.Version,verList{vi});
        if sum(m)==0; continue; end
        mkr='o'; if vi==2; mkr='s'; end
        alph=0.45+0.25*(vi==2);
        scatter(T.DirAcc(m),T.NetPnL(m),45,clrMap(mdlList{mi}),mkr,...
            'filled','MarkerFaceAlpha',alph,'DisplayName',sprintf('Ver %s',verList{vi}));
    end
    xline(50,'k--','LineWidth',1.1,'HandleVisibility','off');
    yline(0, 'k--','LineWidth',1.1,'HandleVisibility','off');
    xlabel('DirAcc (%)','FontSize',10); ylabel('Net PnL (€)','FontSize',10);
    title(mdlList{mi},'FontSize',12);
    legend('Location','best','FontSize',8); grid minor;
end
sgtitle('Version A (circles) vs Version B (squares) - per model','FontSize',13);

%% =========================================================================
%% FIGURES 3-5 - Bar charts: one PANEL per model, x-axis=Universe, A vs B
%% =========================================================================
metrics    = {'DirAcc',  'NetPnL',  'Sharpe'};
metricLbls = {'Mean Directional Accuracy (%)','Mean Net PnL (€)','Mean Annualised Sharpe'};
figTitles  = {'Mean DirAcc - Version A vs B', ...
              'Mean Net PnL - Version A vs B', ...
              'Mean Sharpe - Version A vs B'};
hlines     = {50, 0, 0};

for fi=1:3
    figure('Name',sprintf('Fig%d: %s',fi+2,metrics{fi}),'Position',[100+fi*25 100+fi*25 1200 430]);
    for mi=1:3
        subplot(1,3,mi);
        % collect [nUni x 2] matrix
        vals=nan(3,2);
        for ui=1:3; for vi=1:2
            m=strcmp(T.Model,mdlList{mi})&strcmp(T.Universe,uniList{ui})&strcmp(T.Version,verList{vi});
            if sum(m)>0; vals(ui,vi)=mean(T.(metrics{fi})(m),'omitnan'); end
        end; end

        xpos=1:3; bw=0.38;
        bar(xpos-bw/2,vals(:,1),bw,'FaceColor',clrVerA,'DisplayName','Version A'); hold on;
        bar(xpos+bw/2,vals(:,2),bw,'FaceColor',clrVerB,'DisplayName','Version B');
        yline(hlines{fi},'k--','LineWidth',1.2,'HandleVisibility','off');
        set(gca,'XTick',1:3,'XTickLabel',{'SPMIB','DAX Daily','DAX Weekly'},...
            'XTickLabelRotation',15,'FontSize',8);
        ylabel(metricLbls{fi},'FontSize',9);
        title(mdlList{mi},'FontSize',12);
        if mi==1; legend('Location','best','FontSize',8); end

        % Safe ylim
        allV=vals(isfinite(vals));
        if numel(allV)>=2
            if fi==1
                ylim([max(44,min(allV)-1), min(56,max(allV)+1)]);
            else
                pad=max(abs(allV))*0.15; pad=max(pad,0.5);
                yl=[min(allV)-pad, max(allV)+pad];
                if yl(1)<yl(2); ylim(yl); end
            end
        end
        grid minor;
    end
    sgtitle(figTitles{fi},'FontSize',13);
end

%% =========================================================================
%% FIGURE 6 - Top 15 / Bottom 15 stocks, Version A
%% =========================================================================
uniqS=unique(symbols); meanP=nan(numel(uniqS),1);
for i=1:numel(uniqS)
    m=strcmp(symbols,uniqS{i})&strcmp(versions,'A');
    if sum(m)>0; meanP(i)=mean(T.NetPnL(m),'omitnan'); end
end
valid=isfinite(meanP); uniqS=uniqS(valid); meanP=meanP(valid);
[~,si]=sort(meanP,'descend'); sS=uniqS(si); sP=meanP(si);
nSh=min(15,numel(sP));

figure('Name','Fig6: Top/Bottom stocks','Position',[200 200 1200 460]);
subplot(1,2,1);
bh=bar(sP(1:nSh),'FaceColor','flat');
bh.CData=repmat([0.13 0.70 0.13],nSh,1);
set(gca,'XTick',1:nSh,'XTickLabel',sS(1:nSh),'XTickLabelRotation',45,'FontSize',7);
yline(0,'k--'); ylabel('Mean Net PnL (€)','FontSize',11);
title('Top 15 - best stocks','FontSize',12); grid minor;

subplot(1,2,2);
bh2=bar(sP(end-nSh+1:end),'FaceColor','flat');
bh2.CData=repmat([0.85 0.15 0.15],nSh,1);
set(gca,'XTick',1:nSh,'XTickLabel',sS(end-nSh+1:end),'XTickLabelRotation',45,'FontSize',7);
yline(0,'k--'); ylabel('Mean Net PnL (€)','FontSize',11);
title('Bottom 15 - worst stocks','FontSize',12); grid minor;
sgtitle('Mean Net PnL per stock - all models, Version A','FontSize',13);

%% =========================================================================
%% FIGURE 7 - AUC vs DirAcc, Version A
%% =========================================================================
figure('Name','Fig7: AUC vs DirAcc','Position',[230 230 900 550]);
hold on; hL7=[]; lL7={};
for mi=1:3
    m=strcmp(TA.Model,mdlList{mi});
    if sum(m)==0; continue; end
    h=scatter(TA.DirAcc(m),TA.AUC(m),55,clrMap(mdlList{mi}),'filled','MarkerFaceAlpha',0.65);
    hL7(end+1)=h; lL7{end+1}=mdlList{mi}; %#ok
end
xline(50,'k--','LineWidth',1.2,'HandleVisibility','off');
yline(0.5,'k:','LineWidth',1.2,'HandleVisibility','off');
xlabel('Directional Accuracy (%)','FontSize',12); ylabel('AUC','FontSize',12);
title('AUC vs DirAcc - Version A','FontSize',13);
legend(hL7,lL7,'FontSize',11,'Location','best'); grid minor;

%% =========================================================================
%% FIGURE 8 - Clustering: 3-panel informative breakdown
%% Panel 1: scatter coloured by cluster
%% Panel 2: stacked bar - cluster composition by model
%% Panel 3: stacked bar - cluster composition by universe
%% =========================================================================
TA2=T(maskA,:);
sharpeW=TA2.Sharpe; lo=prctile(sharpeW,5); hi=prctile(sharpeW,95);
sharpeW=min(max(sharpeW,lo),hi);
features=[TA2.DirAcc,sharpeW,TA2.NetPnL];
bad=any(~isfinite(features),2); TA2(bad,:)=[]; features(bad,:)=[];
mu_f=mean(features,1); sd_f=std(features,0,1); sd_f(sd_f==0)=1;
Z=(features-mu_f)./sd_f;
rng(42);
[idx,centroids]=kmeans(Z,3,'Replicates',20,'Distance','sqeuclidean');
centroidsRaw=centroids.*sd_f+mu_f;
[~,rankOrd]=sort(centroidsRaw(:,3),'descend');
cNames=cell(3,1);
cNames{rankOrd(1)}='Good'; cNames{rankOrd(2)}='Normal'; cNames{rankOrd(3)}='Bad';
clrC=containers.Map({'Good','Normal','Bad'}, ...
    {[0.13 0.70 0.13],[0.20 0.45 0.85],[0.85 0.15 0.15]});

fprintf('\n--- Cluster centroids (Version A) ---\n');
for c=1:3
    fprintf('  %-7s: DirAcc=%5.1f%%  Sharpe=%+.3f  NetPnL=%7.2f€\n',...
        cNames{c},centroidsRaw(c,1),centroidsRaw(c,2),centroidsRaw(c,3));
end

figure('Name','Fig8: Clustering','Position',[260 260 1300 480]);

% Panel 1: scatter
subplot(1,3,1); hold on; hL8=[]; lL8={};
for c=1:3
    m=idx==c;
    h=scatter(TA2.DirAcc(m),TA2.NetPnL(m),45,clrC(cNames{c}),'filled','MarkerFaceAlpha',0.75);
    hL8(end+1)=h; lL8{end+1}=sprintf('%s (n=%d)',cNames{c},sum(m)); %#ok
end
xline(50,'k--','HandleVisibility','off'); yline(0,'k--','HandleVisibility','off');
xlabel('DirAcc (%)','FontSize',10); ylabel('Net PnL (€)','FontSize',10);
title('Cluster scatter','FontSize',11);
legend(hL8,lL8,'Location','best','FontSize',8); grid minor;

% Panel 2: composition by model
subplot(1,3,2);
compM=zeros(3,3);
for c=1:3; for mi=1:3
    compM(c,mi)=sum(idx==c & strcmp(TA2.Model,mdlList{mi}));
end; end
b2=bar(compM,'stacked');
b2(1).FaceColor=clrGBT; b2(2).FaceColor=clrRF; b2(3).FaceColor=clrLSTM;
set(gca,'XTick',1:3,'XTickLabel',{'Good','Normal','Bad'},'FontSize',9);
ylabel('Count','FontSize',10); title('By model','FontSize',11);
legend(mdlList,'Location','best','FontSize',8); grid minor;

% Panel 3: composition by universe
subplot(1,3,3);
compU=zeros(3,3);
for c=1:3; for ui=1:3
    compU(c,ui)=sum(idx==c & strcmp(TA2.Universe,uniList{ui}));
end; end
uClr=[0.85 0.55 0.10; 0.20 0.45 0.85; 0.55 0.13 0.70];
b3=bar(compU,'stacked');
b3(1).FaceColor=uClr(1,:); b3(2).FaceColor=uClr(2,:); b3(3).FaceColor=uClr(3,:);
set(gca,'XTick',1:3,'XTickLabel',{'Good','Normal','Bad'},'FontSize',9);
ylabel('Count','FontSize',10); title('By universe','FontSize',11);
legend({'SPMIB','DAX Daily','DAX Weekly'},'Location','best','FontSize',8); grid minor;

sgtitle('k-means Clustering (k=3) - Version A','FontSize',13);
save('ClusterResults_NewModels.mat','TA2','idx','cNames','centroidsRaw');

%% =========================================================================
%% PRINTED TABLES
%% =========================================================================
fprintf('\n%s\n  SUMMARY TABLE\n%s\n',repmat('=',1,78),repmat('=',1,78));
fprintf('%-5s | %-12s | Ver | n   | DirAcc  | NetPnL    | Sharpe  | AUC\n','Model','Universe');
fprintf('%s\n',repmat('-',1,78));
for mi=1:3; for ui=1:3; for vi=1:2
    m=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,verList{vi});
    if sum(m)==0; continue; end
    fprintf('%-5s | %-12s |  %s  | %3d | %5.1f%%  | %8.2f€ | %6.3f  | %.3f\n',...
        mdlList{mi},uniList{ui},verList{vi},sum(m),...
        mean(T.DirAcc(m),'omitnan'),mean(T.NetPnL(m),'omitnan'),...
        mean(T.Sharpe(m),'omitnan'),mean(T.AUC(m),'omitnan'));
end; end; end

fprintf('\n%s\n  DELTA TABLE: Version B vs A\n%s\n',repmat('-',1,78),repmat('-',1,78));
fprintf('%-5s | %-12s | ΔDirAcc  | ΔNetPnL    | ΔSharpe  | ΔAUC\n','Model','Universe');
fprintf('%s\n',repmat('-',1,78));
for mi=1:3; for ui=1:3
    mA=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,'A');
    mB=strcmp(models,mdlList{mi})&strcmp(universe,uniList{ui})&strcmp(versions,'B');
    if sum(mA)==0||sum(mB)==0; continue; end
    fprintf('%-5s | %-12s | %+6.2f%%  | %+9.2f€ | %+7.3f  | %+.3f\n',...
        mdlList{mi},uniList{ui},...
        mean(T.DirAcc(mB),'omitnan')-mean(T.DirAcc(mA),'omitnan'),...
        mean(T.NetPnL(mB),'omitnan')-mean(T.NetPnL(mA),'omitnan'),...
        mean(T.Sharpe(mB),'omitnan')-mean(T.Sharpe(mA),'omitnan'),...
        mean(T.AUC(mB),'omitnan')   -mean(T.AUC(mA),'omitnan'));
end; end

fprintf('\nDone - 8 figures + 2 tables.\n');