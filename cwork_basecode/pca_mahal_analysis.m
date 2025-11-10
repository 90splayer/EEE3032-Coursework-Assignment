%% pca_mahal_analysis.m  (toolbox-free, end-to-end)
clear; clc; close all;

% ===== USER SETTINGS (edit these) =====
FEATURE_DIR    = './cwsolution/descriptors/globalRGBhisto';  
IMG_DIR        = './msrc_objcategimagedatabase_v2/MSRC_ObjCategImageDatabase_v2/Images';
GT_DIR         = './msrc_objcategimagedatabase_v2/MSRC_ObjCategImageDatabase_v2/GroundTruth';
OUT_DIR        = './cwsolution/pca_mahal_results/globalRGBhisto';
QUERY_FILENAME = '4_16_s.bmp';  % <-- change to the exact image you want as query

% create output folder
if ~exist(OUT_DIR,'dir'), mkdir(OUT_DIR); end

% ===== 1. Load descriptor .mat files =====
files = dir(fullfile(FEATURE_DIR, '*.mat'));
if isempty(files)
    error('No .mat descriptor files found in %s', FEATURE_DIR);
end

% Determine descriptor variable name from the first file
tmp = load(fullfile(FEATURE_DIR, files(1).name));
vars = fieldnames(tmp);
preferred = intersect(vars, {'F','H','Hc','feat','descriptor'});
if ~isempty(preferred)
    descVar = preferred{1};
else
    descVar = vars{1};
end

% Load all descriptors into ALLFEAT (rows)
Nfiles = numel(files);
ALLFEAT = [];
descNames = cell(Nfiles,1);
for i = 1:Nfiles
    data = load(fullfile(FEATURE_DIR, files(i).name));
    if isfield(data, descVar)
        v = data.(descVar)(:);
    elseif isfield(data,'F')
        v = data.F(:);
    elseif isfield(data,'H')
        v = data.H(:);
    elseif isfield(data,'Hc')
        v = data.Hc(:);
    else
        error('Descriptor variable not found in %s', files(i).name);
    end
    ALLFEAT(i,:) = v(:)';
    descNames{i} = files(i).name;
end
fprintf('Loaded %d descriptors, dim = %d\n', size(ALLFEAT,1), size(ALLFEAT,2));

% ===== 2. PCA (manual, toolbox-free) =====
mu = mean(ALLFEAT,1);
X = bsxfun(@minus, ALLFEAT, mu);
Cov = (X' * X) / (size(X,1)-1);
[V, E] = eig(Cov);
eigs_all = diag(E);
[eigs_sorted, order] = sort(eigs_all, 'descend');
coeff = V(:, order);
explained = 100 * eigs_sorted / sum(eigs_sorted);
score = X * coeff;

% choose r components
r = min(50, size(score,2));
ALLFEAT_pca = score(:, 1:r);
fprintf('PCA done. kept r=%d dims (%.2f%% variance)\n', r, sum(explained(1:r)));

% ===== 3. Robust query selection by filename =====
descBases = cellfun(@(s) s(1:end-4), descNames, 'UniformOutput', false);

% Build candidate image paths for each descriptor base (try bmp/jpg/png)
imgPaths = cell(size(descBases));
exts = {'.bmp','.jpg','.png'};
for i = 1:numel(descBases)
    found = false;
    for k = 1:numel(exts)
        p = fullfile(IMG_DIR, [descBases{i}, exts{k}]);
        if exist(p,'file')
            imgPaths{i} = p;
            found = true;
            break;
        end
    end
    if ~found
        imgPaths{i} = fullfile(IMG_DIR, [descBases{i}, '.bmp']); % default guess
    end
end

% normalize QUERY_FILENAME
[~, qbase, qext] = fileparts(QUERY_FILENAME);
queryBase = qbase;
queryNameWithExt = [qbase qext];

% Strategy A: exact basename match
qidx = find(strcmpi(descBases, queryBase), 1);

% Strategy B: try matching constructed image filename (if A failed)
if isempty(qidx)
    for i = 1:numel(imgPaths)
        [~, b, ext] = fileparts(imgPaths{i});
        if strcmpi([b ext], queryNameWithExt)
            qidx = i;
            break;
        end
    end
end

% Strategy C: partial regex match as last resort
if isempty(qidx)
    pattern = ['^', regexptranslate('escape', queryBase), '($|_)'];
    for i = 1:numel(descBases)
        if ~isempty(regexp(descBases{i}, pattern, 'once'))
            qidx = i;
            break;
        end
    end
end

if isempty(qidx)
    error('Query "%s" not found among descriptors. Check filename or paths.', QUERY_FILENAME);
end

fprintf('Selected query descriptor: %s (index=%d)\n', descNames{qidx}, qidx);
if exist(imgPaths{qidx}, 'file')
    fprintf('Mapped image path: %s\n', imgPaths{qidx});
    try
        figure('Name','Selected Query'); imshow(imread(imgPaths{qidx})); title(sprintf('Query: %s', QUERY_FILENAME));
    catch
        % ignore display issues
    end
else
    warning('Mapped image file does not exist: %s', imgPaths{qidx});
end

% Project query into PCA space
query_feat = ALLFEAT(qidx, :);
query_feat_pca = (query_feat - mu) * coeff(:, 1:r);

% ===== 4. Compute distances in PCA space =====
% Euclidean (vectorized)
diffs = bsxfun(@minus, ALLFEAT_pca, query_feat_pca);
D_euclid = sqrt(sum(diffs.^2, 2));

% Mahalanobis (cov in PCA subspace)
Csub = cov(ALLFEAT_pca);
Cinv = inv(Csub + 1e-6 * eye(size(Csub)));
N = size(ALLFEAT_pca,1);
D_mahal = zeros(N,1);
for i = 1:N
    d = ALLFEAT_pca(i,:) - query_feat_pca;
    D_mahal(i) = sqrt(d * Cinv * d');
end

% ===== 5. Rank and visualise top matches =====
[~, idx_euclid] = sort(D_euclid);
[~, idx_mahal]  = sort(D_mahal);

topK = 10;
top_e = idx_euclid(1:topK);
top_m = idx_mahal(1:topK);

fprintf('\nTop %d Euclidean matches:\n', topK);
for k = 1:topK
    fprintf(' %2d: %s (dist=%.4g)\n', k, descNames{top_e(k)}, D_euclid(top_e(k)));
end

fprintf('\nTop %d Mahalanobis matches:\n', topK);
for k = 1:topK
    fprintf(' %2d: %s (dist=%.4g)\n', k, descNames{top_m(k)}, D_mahal(top_m(k)));
end

% build and save montages (query + top matches)
thumbSize = [140 140];
% query thumbnail
if exist(imgPaths{qidx}, 'file')
    qimg = imread(imgPaths{qidx});
    qthumb = imresize(qimg, thumbSize);
else
    qthumb = uint8(255 * ones(thumbSize(1), thumbSize(2), 3));
end

% Euclidean montage
imgs = cell(1, topK+1);
imgs{1} = qthumb;
for ii = 1:topK
    p = imgPaths{ top_e(ii) };
    if exist(p,'file'), I = imread(p); else I = uint8(255 * ones(thumbSize(1), thumbSize(2), 3)); end
    imgs{ii+1} = imresize(I, thumbSize);
    if size(imgs{ii+1},3)==1, imgs{ii+1} = cat(3, imgs{ii+1}, imgs{ii+1}, imgs{ii+1}); end
end
mont_e = imgs{1};
for ii = 2:numel(imgs), mont_e = cat(2, mont_e, imgs{ii}); end
imwrite(mont_e, fullfile(OUT_DIR, sprintf('query_%s_euclid_top%d.jpg', queryBase, topK)));
figure('Name','Euclidean top'); imshow(mont_e); title('Euclidean top-K');

% Mahalanobis montage
imgs = cell(1, topK+1);
imgs{1} = qthumb;
for ii = 1:topK
    p = imgPaths{ top_m(ii) };
    if exist(p,'file'), I = imread(p); else I = uint8(255 * ones(thumbSize(1), thumbSize(2), 3)); end
    imgs{ii+1} = imresize(I, thumbSize);
    if size(imgs{ii+1},3)==1, imgs{ii+1} = cat(3, imgs{ii+1}, imgs{ii+1}, imgs{ii+1}); end
end
mont_m = imgs{1};
for ii = 2:numel(imgs), mont_m = cat(2, mont_m, imgs{ii}); end
imwrite(mont_m, fullfile(OUT_DIR, sprintf('query_%s_mahal_top%d.jpg', queryBase, topK)));
figure('Name','Mahalanobis top'); imshow(mont_m); title('Mahalanobis top-K');

fprintf('Montages saved in %s\n', OUT_DIR);

% ===== 6. Build labels from GT masks (robust matching) =====
topN = 10;          % for PR@k
conf_topK = 5;      % for confusion majority vote
OUT_EVAL_DIR = fullfile(OUT_DIR, 'evaluation');
if ~exist(OUT_EVAL_DIR,'dir'), mkdir(OUT_EVAL_DIR); end

% descNames available. Make descBases (already present).
% find GT files
gtFiles = [];
if exist(GT_DIR,'dir')
    gtFiles = dir(fullfile(GT_DIR,'*.bmp'));
    if isempty(gtFiles), gtFiles = dir(fullfile(GT_DIR,'*.png')); end
else
    warning('GT_DIR not found: %s', GT_DIR);
end

% build mapping basename -> gt path (clean suffixes)
gtMap = containers.Map();
for k = 1:numel(gtFiles)
    [~, b, ~] = fileparts(gtFiles(k).name);
    bclean = regexprep(b, '((_|-)(GT|gt|mask|MASK|GTmask|gtmask))$','');
    gtMap(char(bclean)) = fullfile(gtFiles(k).folder, gtFiles(k).name);
end

N = numel(descBases);
labels = zeros(N,1);
missingList = {};
for i = 1:N
    base = descBases{i};
    if isKey(gtMap, base)
        gpath = gtMap(base);
        gt = imread(gpath);
        if ndims(gt) == 3, gt = gt(:,:,1); end
        vals = gt(gt~=0);
        if isempty(vals)
            labels(i) = 0;
        else
            labels(i) = mode(double(vals));
        end
    else
        labels(i) = 0;
        missingList{end+1} = base; %#ok<SAGROW>
    end
end

fprintf('Labels: matched %d / %d, missing %d\n', N - numel(missingList), N, numel(missingList));
if ~isempty(missingList)
    fprintf('First few missing: %s\n', strjoin(missingList(1:min(10,end)), ', '));
end

% Option: drop unlabeled images to evaluate only labeled set
validIdx = labels ~= 0;
if sum(validIdx) == 0
    warning('No labeled images found. PR and confusion cannot be computed.');
else
    ALLFEAT_eval = ALLFEAT(validIdx, :);
    labels_eval  = labels(validIdx);
    descNames_eval = descNames(validIdx);
    imgPaths_eval = imgPaths(validIdx);
    idxMap = find(validIdx);
    Neval = size(ALLFEAT_eval,1);
    fprintf('Evaluating %d labeled images\n', Neval);

    % ===== 7. Compute Euclidean distance matrix (toolbox-free) =====
    A = ALLFEAT_eval;
    A2 = sum(A.^2, 2);
    D2 = bsxfun(@plus, A2, A2') - 2*(A*A');
    D2(D2 < 0) = 0;
    Dmat = sqrt(D2);
    for i = 1:Neval, Dmat(i,i) = Inf; end

    % ===== Optional: Mahalanobis via whitening =====
    useMahalanobis = true;
    if useMahalanobis
        Ccov = cov(A);
        Ccov = Ccov + 1e-6 * eye(size(Ccov));
        [Vw, Ew] = eig(Ccov);
        Ew = diag(Ew);
        W = Vw * diag(1./sqrt(Ew)) * Vw';
        Awh = (W * A')';
        A2w = sum(Awh.^2, 2);
        D2m = bsxfun(@plus, A2w, A2w') - 2*(Awh*Awh');
        D2m(D2m < 0) = 0;
        Dmat_mahal = sqrt(D2m);
        for i = 1:Neval, Dmat_mahal(i,i) = Inf; end
    end

    % ===== 8. Precision@k, Recall@k, AP per query, mAP =====
    queryIdxs = 1:Neval;
    Q = numel(queryIdxs);
    prec_by_query = zeros(Q, topN);
    rec_by_query  = zeros(Q, topN);
    APs = nan(Q,1);

    fprintf('Computing PR for each query (top %d)...\n', topN);
    qcount = 0;
    for q = queryIdxs
        qcount = qcount + 1;
        dists = Dmat(q, :);
        [~, sidx] = sort(dists, 'ascend');
        sortedLabels = labels_eval(sidx);
        trueLabel = labels_eval(q);
        totalRelevant = sum(labels_eval == trueLabel);
        if totalRelevant == 0, continue; end
        relevantVec = (sortedLabels == trueLabel);
        for k = 1:topN
            tp = sum(relevantVec(1:k));
            prec_by_query(qcount,k) = tp / k;
            rec_by_query(qcount,k)  = tp / totalRelevant;
        end
        cumTP = cumsum(relevantVec);
        ranks = (1:numel(relevantVec))';
        precisionAtRanks = cumTP ./ ranks;
        APs(qcount) = sum(precisionAtRanks(relevantVec)) / totalRelevant;
    end

    meanPrecision = mean(prec_by_query, 1, 'omitnan');
    meanRecall = mean(rec_by_query, 1, 'omitnan');
    mAP = mean(APs(~isnan(APs)));
    fprintf('Computed mAP (Euclidean) = %.4f\n', mAP);

    % save PR plot & data
    fig = figure('Visible','off'); plot(meanRecall, meanPrecision, '-o','LineWidth',1.5); xlabel('Recall'); ylabel('Precision');
    title(sprintf('PR curve (top %d) - Euclid - mAP=%.4f', topN, mAP)); grid on;
    saveas(fig, fullfile(OUT_EVAL_DIR, 'PR_euclid.png'));
    save(fullfile(OUT_EVAL_DIR, 'PR_euclid.mat'), 'meanPrecision', 'meanRecall', 'APs', 'prec_by_query', 'rec_by_query', 'mAP');
    close(fig);

    % ===== 9. Confusion matrix (majority of top conf_topK) =====
    fprintf('Computing confusion matrix (majority of top %d)...\n', conf_topK);
    predicted = zeros(Neval,1);
    for i = 1:Neval
        [~, idxs] = sort(Dmat(i,:), 'ascend');
        idxs(idxs==i) = [];
        K = min(conf_topK, numel(idxs));
        if K == 0
            predicted(i) = labels_eval(i);
        else
            topk = idxs(1:K);
            predicted(i) = mode(labels_eval(topk));
        end
    end

    allLabels = unique([labels_eval; predicted]);
    numC = numel(allLabels);
    confMat = zeros(numC);
    for i = 1:numel(labels_eval)
        r = find(allLabels == labels_eval(i));
        c = find(allLabels == predicted(i));
        confMat(r,c) = confMat(r,c) + 1;
    end

    save(fullfile(OUT_EVAL_DIR, 'confusion_euclid.mat'), 'confMat', 'allLabels');
    h = figure('Visible','off'); imagesc(confMat); colormap('hot'); colorbar; axis equal tight;
    title('Confusion matrix (Euclid)'); xlabel('Predicted'); ylabel('True');
    if numC <= 50
        set(gca, 'XTick', 1:numC, 'YTick', 1:numC, 'XTickLabel', cellstr(string(allLabels)), 'YTickLabel', cellstr(string(allLabels)));
        xtickangle(45);
    end
    saveas(h, fullfile(OUT_EVAL_DIR, 'confusion_euclid.png'));
    close(h);

    fprintf('Saved PR and confusion results to %s\n', OUT_EVAL_DIR);

    % ===== 10. mAP for Mahalanobis (if computed) =====
    if exist('Dmat_mahal','var')
        Q = numel(queryIdxs);
        APs_m = nan(Q,1);
        for qi = 1:Q
            distsm = Dmat_mahal(qi,:);
            [~, sidxm] = sort(distsm, 'ascend');
            lbls = labels_eval(sidxm);
            trueLabel = labels_eval(qi);
            totalRel = sum(labels_eval == trueLabel);
            if totalRel == 0, continue; end
            relv = (lbls == trueLabel);
            cumTPm = cumsum(relv);
            precAtRanks = cumTPm ./ (1:numel(relv))';
            APs_m(qi) = sum(precAtRanks(relv)) / totalRel;
        end
        mAP_mahal = mean(APs_m(~isnan(APs_m)));
        fprintf('mAP (Mahalanobis) = %.4f\n', mAP_mahal);
        save(fullfile(OUT_EVAL_DIR, 'mAP_mahal.mat'), 'mAP_mahal', 'APs_m');
    end

end % end if labeled images

fprintf('All done. Visuals and evaluation saved under:\n  %s\n', OUT_DIR);
