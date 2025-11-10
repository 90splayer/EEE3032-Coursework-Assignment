% compare_distances_map.m
% Compare mAP for Euclidean (L2), City-block (L1), and Cosine distances.
clear; close all; clc;

%% ===== USER PARAMETERS =====
DATASET_FOLDER = './msrc_objcategimagedatabase_v2/MSRC_ObjCategImageDatabase_v2';
DESCRIPTOR_FOLDER = './cwsolution/descriptors';
DESCRIPTOR_SUBFOLDER = 'globalRGBhisto';   % change to your descriptor subfolder
GT_DIR  = fullfile(DATASET_FOLDER, 'GroundTruth');   % ground-truth folder
topN = 10;            % for PR@k (not used in mAP computation but kept)
RANDOM_QUERIES = false; rng(0);
numRandomQueries = 200; % if RANDOM_QUERIES = true

%% ===== Load descriptors (build ALLFEAT) =====
FEATURE_DIR = fullfile(DESCRIPTOR_FOLDER, DESCRIPTOR_SUBFOLDER);
files = dir(fullfile(FEATURE_DIR, '*.mat'));
N = numel(files);
if N == 0, error('No .mat files found in %s', FEATURE_DIR); end

% load first to detect variable name
tmp = load(fullfile(FEATURE_DIR, files(1).name));
varnames = fieldnames(tmp);
% attempt to find a likely descriptor variable
cand = intersect(varnames, {'H','Hc','F','feat','descriptor'});
if ~isempty(cand)
    descVar = cand{1};
else
    descVar = varnames{1};
end

% read all descriptors into ALLFEAT (rows = images)
firstVec = tmp.(descVar)(:);
D = numel(firstVec);
ALLFEAT = zeros(N, D);
filenames = cell(N,1);
for i = 1:N
    data = load(fullfile(FEATURE_DIR, files(i).name));
    if ~isfield(data, descVar)
        % try other common names
        if isfield(data,'H'), vec = data.H(:)';
        elseif isfield(data,'Hc'), vec = data.Hc(:)';
        elseif isfield(data,'F'), vec = data.F(:)';
        else error('Descriptor variable not found in %s', files(i).name);
        end
    else
        vec = data.(descVar)(:)';
    end
    if numel(vec) ~= D
        error('Descriptor dimension mismatch: %s', files(i).name);
    end
    ALLFEAT(i,:) = vec;
    filenames{i} = files(i).name;
end
fprintf('Loaded %d descriptors (dim=%d) from %s\n', size(ALLFEAT,1), D, FEATURE_DIR);

%% ===== Derive labels from GT masks (clean _GT suffix) =====
gtfiles = [];
if exist(GT_DIR,'dir')
    gtfiles = dir(fullfile(GT_DIR,'*.bmp'));
    if isempty(gtfiles), gtfiles = dir(fullfile(GT_DIR,'*.png')); end
else
    error('GT folder not found: %s', GT_DIR);
end
fprintf('Found %d GT masks\n', numel(gtfiles));

% Build cleaned map
gtMap = containers.Map();
for k = 1:numel(gtfiles)
    [~, b, ~] = fileparts(gtfiles(k).name);
    bclean = regexprep(b, '((_|-)(GT|gt|GTmask|gtmask|mask|MASK))$','');
    bclean = regexprep(bclean, '(_GT|_gt|_MASK|_mask)$','');
    gtMap(bclean) = fullfile(gtfiles(k).folder, gtfiles(k).name);
end

labels = zeros(N,1);
missing = 0;
for i = 1:N
    base = files(i).name(1:end-4);
    if isKey(gtMap, base)
        gtpath = gtMap(base);
        gt = imread(gtpath);
        if ndims(gt)==3, gt = gt(:,:,1); end
        vals = gt(gt~=0);
        if isempty(vals)
            labels(i) = 0;
        else
            labels(i) = mode(double(vals));
        end
    else
        labels(i) = 0;
        missing = missing + 1;
    end
end
fprintf('Matched %d / %d descriptors to GT. Missing: %d\n', N-missing, N, missing);
if missing>0
    warning('Some descriptors lack GT labels. Consider fixing file naming.');
end

% Remove unlabeled images (label==0) for real evaluation
validIdx = labels~=0;
ALLFEAT = ALLFEAT(validIdx,:);
labels  = labels(validIdx);
files   = files(validIdx);
N = size(ALLFEAT,1);
fprintf('Evaluating on %d labeled images (after filtering). Unique classes: %d\n', N, numel(unique(labels)));

% optionally subsample queries
queryIdxAll = 1:N;
if RANDOM_QUERIES
    queryIdxAll = randperm(N, min(numRandomQueries, N));
end

%% ===== Helper anonymous functions (toolbox-free) =====
euclid_row = @(a,B) sqrt(sum((B - a).^2, 2));      % returns Nx1 distances from a to each row in B
cityblock_row = @(a,B) sum(abs(B - a), 2);
cosine_row = @(a,B) 1 - ( (B * a') ./ ( sqrt(sum(B.^2,2)) * (norm(a) + eps) ) ); % Nx1

%% ===== Evaluate for each metric =====
metrics = {'euclidean','cityblock','cosine'};
mAPs = zeros(size(metrics));
resultsDetailed = struct();

for m = 1:numel(metrics)
    metric = metrics{m};
    fprintf('\nComputing distances for metric: %s\n', metric);

    % Build full distance matrix Dmat (N x N)
    Dmat = zeros(N,N);
    for i = 1:N
        a = ALLFEAT(i,:);
        switch metric
            case 'euclidean'
                Dmat(i,:) = euclid_row(a, ALLFEAT)';
            case 'cityblock'
                Dmat(i,:) = cityblock_row(a, ALLFEAT)';
            case 'cosine'
                Dmat(i,:) = cosine_row(a, ALLFEAT)';
            otherwise
                error('Unknown metric %s', metric);
        end
    end
    % prevent self-match by setting diag to Inf
    for i=1:N, Dmat(i,i) = Inf; end

    % Compute AP per query and mAP across queryIdxAll
    APs = nan(numel(queryIdxAll),1);
    qcount = 0;
    for q = queryIdxAll
        qcount = qcount + 1;
        drow = Dmat(q, :);
        [~, sortedIdx] = sort(drow, 'ascend');
        sortedLabels = labels(sortedIdx);
        trueLabel = labels(q);
        totalRelevant = sum(labels == trueLabel);
        if totalRelevant == 0
            APs(qcount) = NaN;
            continue;
        end
        relevantVec = (sortedLabels == trueLabel);   % binary vector over full ranking
        cumTP = cumsum(relevantVec);
        ranks = (1:numel(relevantVec))';
        precisionAtRanks = cumTP ./ ranks;
        AP = sum(precisionAtRanks(relevantVec)) / totalRelevant;  % standard AP
        APs(qcount) = AP;
    end

    validAPs = APs(~isnan(APs));
    mAP = mean(validAPs);
    mAPs(m) = mAP;
    resultsDetailed.(metric).APs = APs;
    resultsDetailed.(metric).mAP = mAP;
    fprintf('%s mAP = %.4f (based on %d queries)\n', metric, mAP, numel(validAPs));
end

%% ===== Plot bar chart comparing mAPs =====
figure('Color','w');
bar(mAPs);
set(gca, 'XTickLabel', metrics);
ylabel('mAP');
title('Comparison of distance metrics (mAP)');
grid on;
for k=1:numel(metrics)
    text(k, mAPs(k)+0.005, sprintf('%.3f', mAPs(k)), 'HorizontalAlignment','center');
end

%% ===== Save results =====
save('compare_distances_results.mat', 'metrics', 'mAPs', 'resultsDetailed');
fprintf('Saved results to compare_distances_results.mat\n');
