%% evaluate_retrieval.m  (toolbox-free)
% Complete evaluation script: loads descriptors, computes retrieval metrics,
% saves PR curves, confusion matrices and query montages.
clear; close all; clc;

%% ===== USER PATHS =====
DATASET_FOLDER    = './msrc_objcategimagedatabase_v2/MSRC_ObjCategImageDatabase_v2';
DESCRIPTOR_FOLDER = './cwsolution/descriptors';
DESCRIPTOR_SUBFOLDER = 'globalRGBhisto';  % change if needed

IMG_DIR = fullfile(DATASET_FOLDER, 'Images');
GT_DIR  = fullfile(DATASET_FOLDER, 'GroundTruth');

OUT_ROOT = fullfile('./cwsolution/globalRGBhisto', 'evaluation'); % root output folder

%% ===== USER PARAMETERS =====
topN = 10;           % used for precision@k
conf_topK = 5;       % top-K majority for confusion matrix
RANDOM_QUERIES = false;
numRandomQueries = 200;
SAVE_PLOT = true;    % save PR plots
metrics = {'euclidean','chisq','cosine'}; % metrics to evaluate
thumbSize = [120 120]; % thumbnail size for montages
saveQueryMontages = true;   % save query montages
maxQueriesToSave = 10;      % limit number of query montages saved per metric

%% ===== LOAD DESCRIPTORS =====
FEATURE_DIR = fullfile(DESCRIPTOR_FOLDER, DESCRIPTOR_SUBFOLDER);
files = dir(fullfile(FEATURE_DIR, '*.mat'));
N = numel(files);
if N == 0, error('No .mat descriptors found in %s', FEATURE_DIR); end

% detect descriptor variable name by loading first file
tmp = load(fullfile(FEATURE_DIR, files(1).name));
vars = fieldnames(tmp);
% prefer common names
cand = intersect(vars, {'F','H','Hc','feat','descriptor'});
if ~isempty(cand), descVar = cand{1}; else descVar = vars{1}; end

% preallocate ALLFEAT
firstVec = tmp.(descVar)(:);
D = numel(firstVec);
ALLFEAT = zeros(N, D);
filenames = cell(N,1);

fprintf('Loading %d descriptors from %s (expecting variable "%s")\n', N, FEATURE_DIR, descVar);
for i = 1:N
    data = load(fullfile(FEATURE_DIR, files(i).name));
    if isfield(data, descVar)
        vec = data.(descVar)(:);
    else
        % fallback: try common names
        if isfield(data,'F'), vec = data.F(:);
        elseif isfield(data,'H'), vec = data.H(:);
        elseif isfield(data,'Hc'), vec = data.Hc(:);
        else error('Descriptor variable not found in %s', files(i).name);
        end
    end
    if numel(vec) ~= D
        error('Descriptor dimension mismatch in %s (expected %d got %d)', files(i).name, D, numel(vec));
    end
    ALLFEAT(i,:) = vec(:)';
    filenames{i} = files(i).name;
end

%% ===== Build ALLFILES (image paths) =====
ALLFILES = cell(N,1);
for i = 1:N
    baseName = filenames{i}(1:end-4);  % remove .mat
    imgPath = fullfile(IMG_DIR, [baseName, '.bmp']);
    if ~exist(imgPath,'file')
        jpgPath = fullfile(IMG_DIR, [baseName, '.jpg']);
        pngPath = fullfile(IMG_DIR, [baseName, '.png']);
        if exist(jpgPath,'file')
            imgPath = jpgPath;
        elseif exist(pngPath,'file')
            imgPath = pngPath;
        else
            % leave imgPath as .bmp (may be missing) but warn
            imgPath = fullfile(IMG_DIR, [baseName, '.bmp']);
            if i <= 5, warning('Image file not found for %s (checked .bmp/.jpg/.png)', baseName); end
        end
    end
    ALLFILES{i} = imgPath;
end

%% ===== Derive labels from GT masks (robust basename matching) =====
labels = zeros(N,1);
gtFiles = [];
if exist(GT_DIR,'dir')
    gtFiles = dir(fullfile(GT_DIR,'*.bmp'));
    if isempty(gtFiles), gtFiles = dir(fullfile(GT_DIR,'*.png')); end
else
    warning('GT folder not found: %s', GT_DIR);
end

% Build map from cleaned basename -> GT path
gtMap = containers.Map();
for k = 1:numel(gtFiles)
    [~, basek, ~] = fileparts(gtFiles(k).name);
    baseClean = regexprep(basek, '((_|-)(GT|gt|GTmask|gtmask|mask|MASK))$','');
    baseClean = regexprep(baseClean, '(_GT|_gt|_MASK|_mask)$','');
    gtMap(char(baseClean)) = fullfile(gtFiles(k).folder, gtFiles(k).name);
end

missingList = {};
for i = 1:N
    descBase = filenames{i}(1:end-4);  % descriptor base
    if isKey(gtMap, descBase)
        gtfile = gtMap(descBase);
        gt = imread(gtfile);
        if ndims(gt)==3, gt = gt(:,:,1); end
        vals = gt(gt~=0);
        if isempty(vals)
            labels(i) = 0;
        else
            labels(i) = mode(double(vals));
        end
    else
        labels(i) = 0;
        missingList{end+1,1} = descBase; %#ok<SAGROW>
    end
end

fprintf('Matched %d / %d descriptors to GT masks. Missing: %d\n', N-numel(missingList), N, numel(missingList));
if ~isempty(missingList)
    fprintf('First few missing basenames:\n'); fprintf('  %s\n', missingList{1:min(10,numel(missingList))});
end

% Optional: drop unlabeled images to do exact-GT evaluation
validIdx = labels~=0;
if sum(validIdx) < N
    warning('Dropping %d unlabeled images for evaluation', sum(~validIdx));
end
ALLFEAT = ALLFEAT(validIdx,:);
ALLFILES = ALLFILES(validIdx);
labels  = labels(validIdx);
filenames = filenames(validIdx);
N = size(ALLFEAT,1);

%% ===== Select a single query image (choose either filename or index) =====
% Option A: set QUERY_FILENAME to the exact image filename you want (e.g. '1_10_s.bmp')
% Option B: set QUERY_INDEX to the numeric index (1..N) if you already know it.
% Leave the other empty.

QUERY_FILENAME = '4_16_s.bmp';  % <-- put your filename here, or set '' to ignore
QUERY_INDEX = [];               % <-- put a number here to select by index, or [] to ignore

% Find the query index robustly
if ~isempty(QUERY_INDEX)
    qidx = QUERY_INDEX;
    if qidx < 1 || qidx > N
        error('QUERY_INDEX out of range (1..%d)', N);
    end
else
    if isempty(QUERY_FILENAME)
        error('Please set either QUERY_FILENAME or QUERY_INDEX to choose a single query image.');
    end
    % build simple list of basenames (filename + ext) from ALLFILES
    allBases = cell(size(ALLFILES));
    for ii = 1:numel(ALLFILES)
        [~, b, ext] = fileparts(ALLFILES{ii});
        allBases{ii} = [b ext];
    end
    % try exact match (case-insensitive)
    qidx = find(strcmpi(allBases, QUERY_FILENAME), 1);
    if isempty(qidx)
        % try matching basename without extension
        [~, qb, ~] = fileparts(QUERY_FILENAME);
        basenoext = cellfun(@(s) s(1:end-4), allBases, 'UniformOutput', false);
        qidx = find(strcmpi(basenoext, qb), 1);
    end
    if isempty(qidx)
        error('Query image "%s" not found in ALLFILES.', QUERY_FILENAME);
    end
end

% Confirm selection
fprintf('Using single query: index %d -> %s\n', qidx, ALLFILES{qidx});

% Restrict evaluation to this single query
queryIdxAll = qidx;        % used for PR/AP computation loop
queryMontageIdx = qidx;    % used to save the montage for this query


% fprintf('Evaluating %d images (descriptor dim=%d). Unique labels: %d\n', N, size(ALLFEAT,2), numel(unique(labels)));
% 
% %% ===== Diagnostics =====
% fprintf('Any NaN in ALLFEAT: %d, Any Inf: %d\n', any(isnan(ALLFEAT(:))), any(isinf(ALLFEAT(:))));
% if N==0, error('No labeled images to evaluate'); end
% 
% %% ===== Prepare output root folder =====
% if ~exist(OUT_ROOT,'dir'), mkdir(OUT_ROOT); end
% 
% %% ===== Optional: query sampling set =====
% queryIdxAll = 1:N;
% if RANDOM_QUERIES
%     rng(0);
%     queryIdxAll = randperm(N, min(numRandomQueries, N));
% end
% % limit how many query montages we'll save
% queryMontageIdx = queryIdxAll(1:min(numel(queryIdxAll), maxQueriesToSave));

%% ===== Main per-metric evaluation loop =====
outResults = struct();
for mi = 1:numel(metrics)
    metric = metrics{mi};
    fprintf('\n=== Metric: %s ===\n', metric);

    % create metric-specific output folder
    metricOutDir = fullfile(OUT_ROOT, metric);
    if ~exist(metricOutDir,'dir'), mkdir(metricOutDir); end

    % ---------- compute distance matrix Dmat ----------
    switch lower(metric)
        case 'euclidean'
            Dmat = my_pdist2(ALLFEAT, ALLFEAT, 'euclidean');
        case 'cosine'
            Dmat = my_pdist2(ALLFEAT, ALLFEAT, 'cosine');
        case 'chisq'
            Dmat = zeros(N,N);
            for i = 1:N
                A = ALLFEAT(i,:);
                B = ALLFEAT;
                num = (B - A).^2;
                den = (B + A) + eps;
                Dmat(i,:) = 0.5 * sum(num ./ den, 2)'; % row vector
            end
        otherwise
            error('Unknown metric %s', metric);
    end
    for i=1:N, Dmat(i,i) = Inf; end

    % ---------- compute PR & APs ----------
    Q = numel(queryIdxAll);
    prec_by_query = zeros(Q, topN);
    rec_by_query = zeros(Q, topN);
    APs = nan(Q,1);
    qcount = 0;
    fprintf('Computing PR for %d queries (top %d)...\n', numel(queryIdxAll), topN);
    for q = queryIdxAll
        qcount = qcount + 1;
        distances = Dmat(q, :);
        [~, sortedIdx] = sort(distances, 'ascend');
        sortedLabels = labels(sortedIdx);
        trueLabel = labels(q);
        totalRelevant = sum(labels == trueLabel);
        if totalRelevant == 0
            continue;
        end
        relevantVec = (sortedLabels == trueLabel);
        for k = 1:topN
            tp = sum(relevantVec(1:k));
            prec_by_query(qcount, k) = tp / k;
            rec_by_query(qcount, k) = tp / totalRelevant;
        end
        cumTP = cumsum(relevantVec);
        ranks = (1:numel(relevantVec))';
        precisionAtRanks = cumTP ./ ranks;
        APs(qcount) = sum(precisionAtRanks(relevantVec)) / totalRelevant;
    end
    meanPrecision = mean(prec_by_query,1,'omitnan');
    meanRecall = mean(rec_by_query,1,'omitnan');
    mAP = mean(APs(~isnan(APs)));
    fprintf('%s mAP = %.4f\n', metric, mAP);

    outResults.(metric).mAP = mAP;
    outResults.(metric).meanPrecision = meanPrecision;
    outResults.(metric).meanRecall = meanRecall;
    outResults.(metric).APs = APs;

    % ---------- save PR plot ----------
    fig = figure('Visible','off','Color','w');
    if ~isempty(meanRecall) && ~isempty(meanPrecision) && ~all(isnan(meanPrecision))
        plot(meanRecall, meanPrecision, '-o','LineWidth',1.5);
        xlabel('Recall'); ylabel('Precision');
        title(sprintf('PR (top %d) - %s - mAP=%.4f', topN, metric, mAP));
        grid on; xlim([0 1]); ylim([0 1]);
    else
        text(0.2,0.5,'No PR points to plot','FontSize',12);
        axis off;
    end
    prPath = fullfile(metricOutDir, sprintf('PR_%s.png', metric));
    try
        print(fig, prPath, '-dpng', '-r200');
        fprintf('Saved PR plot to %s\n', prPath);
    catch
        warning('Failed to save PR plot to %s', prPath);
    end
    close(fig);

    % ---------- build predicted labels (majority of top conf_topK) ----------
    predicted = zeros(N,1);
    for i = 1:N
        [~, idxs] = sort(Dmat(i,:), 'ascend');
        idxs(idxs==i) = []; % drop self
        K = min(conf_topK, numel(idxs));
        if K==0
            predicted(i) = labels(i);
        else
            topk = idxs(1:K);
            predicted(i) = mode(labels(topk));
        end
    end

    % ---------- compute confusion matrix (toolbox-free) ----------
    confMat = my_confusionmat(labels, predicted);

    % ---------- save confusion matrix figure + .mat ----------
    % prepare figure
    hfig = figure('Visible','off','Color','w');
    imagesc(confMat);
    axis equal tight;
    colormap('hot'); colorbar;
    xlabel('Predicted Class'); ylabel('True Class');
    title(sprintf('Confusion Matrix (%s)', metric));
    allLabels = unique([labels(:); predicted(:)]);
    numClasses = numel(allLabels);
    tickLabels = cellstr(string(allLabels));
    if numClasses <= 50
        set(gca, 'XTick', 1:numClasses, 'YTick', 1:numClasses, 'XTickLabel', tickLabels, 'YTickLabel', tickLabels);
        xtickangle(45);
    end
    % overlay numeric values for small matrices
    if numClasses <= 20
        maxVal = max(confMat(:));
        for r = 1:numClasses
            for c = 1:numClasses
                val = confMat(r,c);
                txtCol = 'k';
                if val / (maxVal+eps) > 0.5, txtCol = 'w'; end
                text(c, r, sprintf('%d', val), 'HorizontalAlignment', 'center', 'Color', txtCol, 'FontSize', 10);
            end
        end
    end

    pngPath = fullfile(metricOutDir, sprintf('confusion_%s.png', metric));
    figPath = fullfile(metricOutDir, sprintf('confusion_%s.fig', metric));
    matPath = fullfile(metricOutDir, sprintf('confusion_%s.mat', metric));
    try
        print(hfig, pngPath, '-dpng', '-r200');
        saveas(hfig, figPath);
        confNorm = confMat;
        rowSums = sum(confMat,2);
        nz = rowSums > 0;
        confNorm(nz,:) = confMat(nz,:) ./ rowSums(nz);
        save(matPath, 'confMat', 'confNorm', 'allLabels');
        fprintf('Saved confusion to %s and %s and %s\n', pngPath, figPath, matPath);
    catch ME
        warning('Failed to save confusion results: %s', ME.message);
    end
    close(hfig);

    % ---------- save per-query montages (query + topK results) ----------
    if saveQueryMontages
        for qq = queryMontageIdx
            [~, sortedIdx] = sort(Dmat(qq,:), 'ascend');
            topIdx = sortedIdx(1:min(topN, numel(sortedIdx)));
            % build row: query then top results
            imgsRow = cell(1, numel(topIdx)+1);
            try
                qimg = imread(ALLFILES{qq});
            catch
                % if image missing, make white block
                qimg = uint8(255 * ones(thumbSize(1), thumbSize(2), 3));
            end
            imgsRow{1} = imresize(qimg, thumbSize);
            for t = 1:numel(topIdx)
                try
                    imgt = imread(ALLFILES{topIdx(t)});
                catch
                    imgt = uint8(255 * ones(thumbSize(1), thumbSize(2), 3));
                end
                imgsRow{t+1} = imresize(imgt, thumbSize);
            end
            % ensure uint8 RGB and concatenate
            for ii = 1:numel(imgsRow)
                I = imgsRow{ii};
                if ~isa(I,'uint8'), I = im2uint8(I); end
                if size(I,3)==1, I = cat(3,I,I,I); end
                imgsRow{ii} = I;
            end
            rowImg = cat(2, imgsRow{:});
            stripeH = 24;
            stripe = uint8(255 * ones(stripeH, size(rowImg,2), size(rowImg,3)));
            combined = cat(1, stripe, rowImg);
            outname = fullfile(metricOutDir, sprintf('query_%04d_top%d_%s.jpg', qq, numel(topIdx), metric));
            try
                imwrite(combined, outname);
            catch
                warning('Failed to write montage %s', outname);
            end
        end
        fprintf('Saved query montages to %s (for %d queries)\n', metricOutDir, numel(queryMontageIdx));
    end

end % end metric loop

%% ===== Save summary results =====
save(fullfile(OUT_ROOT, 'eval_results_multi_metrics.mat'), 'outResults');
fprintf('Saved multi-metric summary to %s\n', fullfile(OUT_ROOT, 'eval_results_multi_metrics.mat'));

fprintf('All done. Results saved under: %s\n', OUT_ROOT);


%% ================= Helper functions =================

function D = my_pdist2(A, B, metric)
%MY_PDIST2 simple toolbox-free pdist2 for 'euclidean' and 'cosine'
% A: N1 x D, B: N2 x D  -> D: N1 x N2 distances
if nargin < 3, metric = 'euclidean'; end
switch lower(metric)
    case 'euclidean'
        % efficient squared-distance computation
        A2 = sum(A.^2, 2);
        B2 = sum(B.^2, 2);
        D2 = bsxfun(@plus, A2, B2') - 2*(A*B');
        D2(D2 < 0) = 0;
        D = sqrt(D2);
    case 'cosine'
        % produce 1 - cosine similarity (range 0..2)
        An = bsxfun(@rdivide, A, sqrt(sum(A.^2,2)) + eps);
        Bn = bsxfun(@rdivide, B, sqrt(sum(B.^2,2)) + eps);
        S = An * Bn';
        D = 1 - S;
    otherwise
        error('Unsupported metric in my_pdist2: %s', metric);
end
end

function C = my_confusionmat(trueLabels, predLabels)
%MY_CONFUSIONMAT basic confusion matrix builder (rows=true, cols=pred)
trueLabels = trueLabels(:);
predLabels = predLabels(:);
allLabels = unique([trueLabels; predLabels]);
numClasses = numel(allLabels);
C = zeros(numClasses, numClasses);
for i = 1:numel(trueLabels)
    a = find(allLabels == trueLabels(i));
    b = find(allLabels == predLabels(i));
    C(a,b) = C(a,b) + 1;
end
end
