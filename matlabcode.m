clear; clc; close all;

%% -------------------- Configuration --------------------
dataDir = "CW-Data";      % <<-- set your folder containing CSV/.mat feature files
kFolds = 5;               % outer CV folds
innerFolds = 3;           % inner CV for hyperparameter tuning
mrmrK = 40;               % number of features to keep with mRMR (if used)
pcaVar = 0.95;            % PCA variance to retain (if used)
doMRMR = true;            % enable mRMR experiment runs
doPCA  = true;            % enable PCA experiment runs

% Which experiments to run
RUN_TIME_ONLY     = true;     % E1
RUN_FREQ_ONLY     = true;     % E2
RUN_COMBINED      = true;     % E3
RUN_COMBINED_MRMR = true;     % E4 (requires doMRMR=true)
RUN_SAME_to_CROSS = true;     % E5
RUN_CROSS_to_SAME = true;     % E6
RUN_PCA_COMBINED  = true;     % E7 (requires doPCA=true)

% SVM hyperparameter grid (simple, effective for small dataset)
C_list = [0.1, 1, 10];
kernelScale_list = ["auto", 0.1, 1, 10];

rng(42); % reproducible

%% -------------------- Load datasets --------------------
fprintf('Loading datasets from: %s\n', dataDir);
[X_time, y_time]         = assembleDataset(dataDir, 'time');
[X_freq, y_freq]         = assembleDataset(dataDir, 'freq');
[X_combined, y_combined] = assembleDataset(dataDir, 'combined');

% Domain-shift experiments
[X_same, y_same]       = assembleDataset(dataDir, 'same_day');
[X_cross, y_cross]     = assembleDataset(dataDir, 'cross_day');

%% -------------------- Run experiments --------------------
resultsTable = table;

if RUN_TIME_ONLY
    r = kfoldTrainSVM(X_time, y_time, kFolds, innerFolds, false, mrmrK, false, pcaVar, C_list, kernelScale_list);
    resultsTable = [resultsTable; table("E1","Time",false,false,r.acc_mean,r.acc_std,r.f1_mean,r.f1_std, ...
        'VariableNames',{'ID','Features','MRMR','PCA','AccMean','AccStd','F1Mean','F1Std'})];
end

if RUN_FREQ_ONLY
    r = kfoldTrainSVM(X_freq, y_freq, kFolds, innerFolds, false, mrmrK, false, pcaVar, C_list, kernelScale_list);
    resultsTable = [resultsTable; table("E2","Freq",false,false,r.acc_mean,r.acc_std,r.f1_mean,r.f1_std)];
end

if RUN_COMBINED
    r = kfoldTrainSVM(X_combined, y_combined, kFolds, innerFolds, false, mrmrK, false, pcaVar, C_list, kernelScale_list);
    resultsTable = [resultsTable; table("E3","Combined",false,false,r.acc_mean,r.acc_std,r.f1_mean,r.f1_std)];
end

if RUN_COMBINED_MRMR && doMRMR
    r = kfoldTrainSVM(X_combined, y_combined, kFolds, innerFolds, true, mrmrK, false, pcaVar, C_list, kernelScale_list);
    resultsTable = [resultsTable; table("E4","Combined",true,false,r.acc_mean,r.acc_std,r.f1_mean,r.f1_std)];
end

if RUN_PCA_COMBINED && doPCA
    r = kfoldTrainSVM(X_combined, y_combined, kFolds, innerFolds, false, mrmrK, true, pcaVar, C_list, kernelScale_list);
    resultsTable = [resultsTable; table("E7","Combined",false,true,r.acc_mean,r.acc_std,r.f1_mean,r.f1_std)];
end

% Same-day -> Cross-day (train on FDay, test on MDay)
if RUN_SAME_to_CROSS
    fprintf('Running Same-day -> Cross-day experiment...\n');
    % Do CV on same-day for model selection (optional)
    cvRes = kfoldTrainSVM(X_same, y_same, kFolds, innerFolds, false, mrmrK, false, pcaVar, C_list, kernelScale_list);
    % Train final on all same-day with best params found via a quick tune
    [bestC, bestScale] = tuneHyperparams(X_same, y_same, innerFolds, C_list, kernelScale_list);
    [acc, f1] = trainFinalAndEvalSVM(X_same, y_same, X_cross, y_cross, bestC, bestScale, false, mrmrK, false, pcaVar);
    resultsTable = [resultsTable; table("E5","Combined (FDay→MDay)",false,false,acc,NaN,f1,NaN)];
end

% Cross-day -> Same-day
if RUN_CROSS_to_SAME
    fprintf('Running Cross-day -> Same-day experiment...\n');
    cvRes = kfoldTrainSVM(X_cross, y_cross, kFolds, innerFolds, false, mrmrK, false, pcaVar, C_list, kernelScale_list);
    [bestC, bestScale] = tuneHyperparams(X_cross, y_cross, innerFolds, C_list, kernelScale_list);
    [acc, f1] = trainFinalAndEvalSVM(X_cross, y_cross, X_same, y_same, bestC, bestScale, false, mrmrK, false, pcaVar);
    resultsTable = [resultsTable; table("E6","Combined (MDay→FDay)",false,false,acc,NaN,f1,NaN)];
end

disp(resultsTable);

%% -------------------- Save outputs --------------------
writetable(resultsTable, 'results_summary.csv');
fprintf('Saved results to results_summary.csv\n');

%% -------------------- Local functions --------------------

function T = readFeatureFile(fp)
    [~,~,ext] = fileparts(fp);
    if strcmpi(ext,'.csv')
        T = readtable(fp);
    elseif strcmpi(ext,'.mat')
        S = load(fp);
        fn = fieldnames(S);
        T = S.(fn{1});
        if isnumeric(T)
            T = array2table(T);
        end
    else
        error('Unsupported file type: %s', ext);
    end
end

function [X,y,meta] = assembleDataset(dataDir, mode)
    files = dir(fullfile(dataDir,'*.csv'));
    files = [files; dir(fullfile(dataDir,'*.mat'))];

    Xall = []; yall = []; meta = table;
    for f = 1:numel(files)
        fp = fullfile(files(f).folder, files(f).name);
        T  = readFeatureFile(fp);

        fname = files(f).name;
        tok = regexp(fname,'U(\d+)_Acc_(TimeD|FreqD|TimeD_FreqD)_(FDay|MDay)','tokens','once');
        if isempty(tok); continue; end
        userID = str2double(tok{1});
        featureType = tok{2};
        dayType = tok{3};

        numT = T(:, varfun(@isnumeric, T, 'OutputFormat','uniform'));
        X = table2array(numT);

        useRow = true(size(X,1),1);
        switch mode
            case 'time'
                useRow = useRow & strcmp(featureType,'TimeD');
            case 'freq'
                useRow = useRow & strcmp(featureType,'FreqD');
            case 'combined'
                useRow = useRow & strcmp(featureType,'TimeD_FreqD');
            case 'same_day'
                useRow = useRow & strcmp(dayType,'FDay');
            case 'cross_day'
                useRow = useRow & strcmp(dayType,'MDay');
        end
        X = X(useRow,:);
        n  = size(X,1);
        if n==0, continue; end
        yv = repmat(userID, n, 1);

        Xall = [Xall; X];
        yall = [yall; yv];

        meta = [meta; table(repmat(userID,n,1), repmat(string(featureType),n,1), repmat(string(dayType),n,1), ...
                 'VariableNames',{'User','Type','Day'})];
    end
    X = Xall; y = yall;
end

function [acc_mean, acc_std, f1_mean, f1_std, cfs] = runKFoldSVMwithTune(X, y, kFolds, innerFolds, useMRMR, mrmrK, usePCA, pcaVar, C_list, kernelScale_list)
    % Performs outer k-fold CV. For each outer train fold, performs inner tuning.
    X = zscore(X);
    cvp = cvpartition(y, 'KFold', kFolds, 'Stratify', true);

    accs = zeros(kFolds,1);
    f1s  = zeros(kFolds,1);
    cfs  = cell(kFolds,1);

    for k=1:kFolds
        fprintf('Outer fold %d / %d\n', k, kFolds);
        trainIdx = training(cvp,k);
        testIdx  = test(cvp,k);
        Xtr = X(trainIdx,:);  ytr = y(trainIdx);
        Xte = X(testIdx,:);   yte = y(testIdx);

        % Feature selection
        if useMRMR
            Ttr = array2table(Xtr);
            Ttr.Y = categorical(ytr);
            idx = fscmrmr(Ttr(:,1:end-1), Ttr.Y); %#ok<FNDSB>
            featIdx = idx(1:min(mrmrK, numel(idx)));
            Xtr = Xtr(:,featIdx);
            Xte = Xte(:,featIdx);
        end

        % PCA
        if usePCA
            [coeff,~,~,~,explained,mu] = pca(Xtr);
            cumVar = cumsum(explained)/100;
            nComp = find(cumVar>=pcaVar,1,'first');
            Xtr = (Xtr - mu) * coeff(:,1:nComp);
            Xte = (Xte - mu) * coeff(:,1:nComp);
        end

        % Inner tuning
        [bestC, bestScale] = tuneHyperparams(Xtr, ytr, innerFolds, C_list, kernelScale_list);

        % Train final SVM on Xtr with best params
        svmMdl = fitcsvm(Xtr, ytr, 'KernelFunction','rbf', 'Standardize',true, ...
            'BoxConstraint', bestC, 'KernelScale', bestScale, 'ClassNames', unique(y));
        % Use fitPosterior to enable scores if needed (optional)
        % svmMdl = fitPosterior(svmMdl);

        % Predict on test
        ypred = predict(svmMdl, Xte);

        [acc, f1, cf] = evalMetrics(yte, ypred);
        accs(k) = acc; f1s(k) = f1; cfs{k} = cf;
    end

    acc_mean = mean(accs); acc_std = std(accs);
    f1_mean = mean(f1s);   f1_std = std(f1s);
end

function r = kfoldTrainSVM(X, y, kFolds, innerFolds, useMRMR, mrmrK, usePCA, pcaVar, C_list, kernelScale_list)
    if isempty(X)
        r = struct('acc_mean',NaN,'acc_std',NaN,'f1_mean',NaN,'f1_std',NaN,'confusions',{{}}); return;
    end
    [acc_mean, acc_std, f1_mean, f1_std, cfs] = runKFoldSVMwithTune(X, y, kFolds, innerFolds, useMRMR, mrmrK, usePCA, pcaVar, C_list, kernelScale_list);
    r = struct('acc_mean',acc_mean,'acc_std',acc_std,'f1_mean',f1_mean,'f1_std',f1_std,'confusions',{cfs});
end

function [bestC, bestScale] = tuneHyperparams(X, y, innerFolds, C_list, kernelScale_list)
    % Simple grid search with inner cross-validation (loss minimization)
    % Returns best BoxConstraint (C) and KernelScale (numeric or 'auto')
    X = zscore(X);
    cvp = cvpartition(y,'KFold',innerFolds,'Stratify',true);

    bestLoss = Inf;
    bestC = C_list(1);
    bestScale = kernelScale_list(1);

    for Ci = 1:numel(C_list)
        Ctry = C_list(Ci);
        for Ki = 1:numel(kernelScale_list)
            scaleTry = kernelScale_list(Ki);
            losses = zeros(innerFolds,1);
            for k=1:innerFolds
                tidx = training(cvp,k); vidx = test(cvp,k);
                Xtr = X(tidx,:); ytr = y(tidx);
                Xval = X(vidx,:); yval = y(vidx);

                if scaleTry=="auto"
                    mdl = fitcsvm(Xtr, ytr, 'KernelFunction','rbf', 'Standardize',true, 'BoxConstraint', Ctry, 'KernelScale','auto', 'ClassNames', unique(y));
                else
                    mdl = fitcsvm(Xtr, ytr, 'KernelFunction','rbf', 'Standardize',true, 'BoxConstraint', Ctry, 'KernelScale', double(scaleTry), 'ClassNames', unique(y));
                end
                ypred = predict(mdl, Xval);
                losses(k) = 1 - mean(ypred==yval); % simple misclassification rate
            end
            meanLoss = mean(losses);
            if meanLoss < bestLoss
                bestLoss = meanLoss;
                bestC = Ctry;
                bestScale = scaleTry;
            end
        end
    end
    fprintf('Tuning done. Best C=%.3g, Best KernelScale=%s (loss=%.4f)\n', bestC, string(bestScale), bestLoss);
end

function [acc, f1] = trainFinalAndEvalSVM(Xtr_all, ytr_all, Xte_all, yte_all, bestC, bestScale, useMRMR, mrmrK, usePCA, pcaVar)
    % Train final model on Xtr_all and evaluate on Xte_all (used for same->cross experiments)
    Xtr_all = zscore(Xtr_all);
    Xte_all = zscore(Xte_all);

    % Feature selection
    if useMRMR
        Ttr = array2table(Xtr_all);
        Ttr.Y = categorical(ytr_all);
        idx = fscmrmr(Ttr(:,1:end-1), Ttr.Y); %#ok<FNDSB>
        featIdx = idx(1:min(mrmrK, numel(idx)));
        Xtr_all = Xtr_all(:,featIdx);
        Xte_all = Xte_all(:,featIdx);
    end

    if usePCA
        [coeff,~,~,~,explained,mu] = pca(Xtr_all);
        cumVar = cumsum(explained)/100;
        nComp = find(cumVar>=pcaVar,1,'first');
        Xtr_all = (Xtr_all - mu) * coeff(:,1:nComp);
        Xte_all = (Xte_all - mu) * coeff(:,1:nComp);
    end

    if bestScale=="auto"
        svmMdl = fitcsvm(Xtr_all, ytr_all, 'KernelFunction','rbf', 'Standardize',true, 'BoxConstraint', bestC, 'KernelScale', 'auto', 'ClassNames', unique(ytr_all));
    else
        svmMdl = fitcsvm(Xtr_all, ytr_all, 'KernelFunction','rbf', 'Standardize',true, 'BoxConstraint', bestC, 'KernelScale', double(bestScale), 'ClassNames', unique(ytr_all));
    end

    ypred = predict(svmMdl, Xte_all);
    [acc, f1, ~] = evalMetrics(yte_all, ypred);
end

function [acc, f1, confMat] = evalMetrics(yTrue, yPred)
    classes = unique(yTrue);
    confMat = confusionmat(yTrue, yPred);
    acc = sum(yTrue==yPred) / numel(yTrue);

    % macro-F1
    f1s = zeros(numel(classes),1);
    for i=1:numel(classes)
        c = classes(i);
        tp = sum((yPred==c) & (yTrue==c));
        fp = sum((yPred==c) & (yTrue~=c));
        fn = sum((yPred~=c) & (yTrue==c));
        prec = tp / max(tp+fp,1);
        rec  = tp / max(tp+fn,1);
        if (prec+rec) <= eps
            f1s(i) = 0;
        else
            f1s(i) = 2*prec*rec / (prec+rec);
        end
    end
    f1 = mean(f1s);
end
