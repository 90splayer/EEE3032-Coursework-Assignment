%% EEE3032 - Computer Vision and Pattern Recognition (ee3.cvpr)
%%
%% cvpr_visualsearch.m
%% Skeleton code provided as part of the coursework assessment
%%
%% This code will load in all descriptors pre-computed (by the
%% function cvpr_computedescriptors) from the images in the MSRCv2 dataset.
%%
%% It will pick a descriptor at random and compare all other descriptors to
%% it - by calling cvpr_compare.  In doing so it will rank the images by
%% similarity to the randomly picked descriptor.  Note that initially the
%% function cvpr_compare returns a random number - you need to code it
%% so that it returns the Euclidean distance or some other distance metric
%% between the two descriptors it is passed.
%%
%% (c) John Collomosse 2010  (J.Collomosse@surrey.ac.uk)
%% Centre for Vision Speech and Signal Processing (CVSSP)
%% University of Surrey, United Kingdom

close all;
clear all;

%% Edit the following line to the folder you unzipped the MSRCv2 dataset to
DATASET_FOLDER = './msrc_objcategimagedatabase_v2/MSRC_ObjCategImageDatabase_v2';

%% Folder that holds the results...
DESCRIPTOR_FOLDER = './cwsolution/descriptors';
%% and within that folder, another folder to hold the descriptors
%% we are interested in working with
DESCRIPTOR_SUBFOLDER='globalRGBhisto';

OUT_FOLDER = './cwsolution';
OUT_SUBFOLDER='globalRGBhisto';

outDir = fullfile(OUT_FOLDER, OUT_SUBFOLDER);
%% 1) Load all the descriptors into "ALLFEAT"
%% each row of ALLFEAT is a descriptor (is an image)

ALLFEAT=[];
ALLFILES=cell(1,0);
ctr=1;
allfiles=dir (fullfile([DATASET_FOLDER,'/Images/*.bmp']));
for filenum=1:length(allfiles)
    fname=allfiles(filenum).name;
    imgfname_full=([DATASET_FOLDER,'/Images/',fname]);
    img=double(imread(imgfname_full))./255;
    thesefeat=[];
    featfile=[DESCRIPTOR_FOLDER,'/',DESCRIPTOR_SUBFOLDER,'/',fname(1:end-4),'.mat'];%replace .bmp with .mat
    load(featfile,'F');
    ALLFILES{ctr}=imgfname_full;
    ALLFEAT=[ALLFEAT ; F];
    ctr=ctr+1;
end

%% --- Compare three metrics & save stacked top-K results as one image ---
% Assumes: ALLFEAT (N x D) and ALLFILES {N,1} are available.

% -------- USER PARAMETERS --------
queryByIndex = [];                 % set an index (e.g. 45) OR leave [] to use queryFilename
queryFilename = '4_16_s.bmp';     % OR set '' to ignore
topK = 10;                         % top-K results per metric (not counting query)
outFilename = 'combined_results.jpg';
outFullPath = fullfile(outDir, outFilename);
thumbSize = [120 120];             % size to resize each thumbnail [rows cols]
showLabelsIfPossible = true;       % try to draw small labels (uses insertText if available)
% ---------------------------------

% pick query index
N = size(ALLFEAT,1);
if ~isempty(queryByIndex)
    qidx = queryByIndex;
elseif ~isempty(queryFilename)
    qidx = find(~cellfun(@isempty, regexp(ALLFILES, regexptranslate('escape', queryFilename))), 1);
    if isempty(qidx)
        % try just basename matching
        qnamebase = queryFilename(1:end-4);
        qidx = find(cellfun(@(s) strcmpi(s(end-length(qnamebase)+1:end), qnamebase), ALLFILES), 1);
    end
    if isempty(qidx)
        error('Query file not found in ALLFILES: %s', queryFilename);
    end
else
    qidx = 1; % default to first image if nothing chosen
end
fprintf('Using query index = %d, file = %s\n', qidx, ALLFILES{qidx});

% --- Robust query selection and debug prints ---
% queryFilename: e.g. '1_10_s.bmp' (set above) OR queryByIndex = 45

% Build a list of basenames from ALLFILES (safe)
allBasenames = cellfun(@(p) fileparts(p), ALLFILES, 'UniformOutput', false); % returns path and base? better below
allBases = cell(size(ALLFILES));
for ii = 1:numel(ALLFILES)
    [~, b, ext] = fileparts(ALLFILES{ii});
    allBases{ii} = [b ext];          % e.g. '1_10_s.bmp'
end

% If user provided an index, use it (but validate)
if exist('queryByIndex','var') && ~isempty(queryByIndex)
    qidx = queryByIndex;
    if qidx < 1 || qidx > numel(ALLFILES)
        error('queryByIndex out of range: %d (1..%d)', qidx, numel(ALLFILES));
    end
else
    % match by exact filename (case-insensitive)
    qname = queryFilename; % e.g. '1_10_s.bmp'
    matches = find(strcmpi(allBases, qname), 1);
    if isempty(matches)
        % fallback: match by basename without extension
        [~, qb, ~] = fileparts(qname);
        matches = find(strcmpi(cellfun(@(s) s(1:end-4), allBases, 'UniformOutput', false), qb), 1);
    end
    if isempty(matches)
        % final fallback: try substring search in full path (but warn)
        matches = find(~cellfun(@isempty, regexp(ALLFILES, regexptranslate('escape', qname), 'once')), 1);
    end
    if isempty(matches)
        error('Query image "%s" not found in ALLFILES.', qname);
    end
    qidx = matches;
end

fprintf('DEBUG: chosen qidx = %d\n', qidx);
fprintf('DEBUG: ALLFILES{qidx} = %s\n', ALLFILES{qidx});
fprintf('DEBUG: allBases{qidx} = %s\n', allBases{qidx});

% Display the chosen query image so you visually confirm
figure('Name','Selected Query','NumberTitle','off'); imshow(imread(ALLFILES{qidx}));
title(sprintf('Query (index %d): %s', qidx, allBases{qidx}));

% Also double-check the descriptor vector used for query
queryVec = ALLFEAT(qidx,:);
fprintf('DEBUG: query descriptor length = %d, descriptor sum = %.6g\n', numel(queryVec), sum(queryVec));
% optionally display a small part of the vector
disp('DEBUG: queryVec(1:10) ='); disp(queryVec(1:min(10,numel(queryVec))));
% --- end debug block ---


% wrap user distance functions: if they exist call them, otherwise provide inline
has_euclid = exist('cvpr_compare','file') == 2;
has_chisq   = exist('chisq_distance','file') == 2;
has_cosine = exist('cosine','file') == 2;

% inline versions (if user functions not found) - all return scalar distance
euclid_fun = @(a,b) sqrt(sum((a - b).^2));
chisq_fun = @(a,b) 0.5 * sum(((a - b).^2) ./ (a + b + eps));
cos_fun    = @(a,b) 1 - ( dot(a,b) / ((norm(a)*norm(b))+eps) );

% compute top-K indices per metric
metrics = {'Euclidean','Chisq','Cosine'};
topIdxs = cell(1,3);  % will hold (topK) indices for each metric

queryVec = ALLFEAT(qidx,:);

% compute distances (vectorized in simple loop)
fprintf('Computing distances for %d images...\n', N);
D_e = zeros(N,1); D_l1 = zeros(N,1); D_c = zeros(N,1);
for i = 1:N
    v = ALLFEAT(i,:);
    if has_euclid
        D_e(i) = cvpr_compare(queryVec, v);
    else
        D_e(i) = euclid_fun(queryVec, v);
    end
    if has_chisq
        D_l1(i) = chisq_distance(queryVec, v);
    else
        D_l1(i) = chisq_fun(queryVec, v);
    end
    if has_cosine
        D_c(i) = cosine(queryVec, v);
    else
        D_c(i) = cos_fun(queryVec, v);
    end
end
% prevent self from being top-1 by setting self distance to +Inf
D_e(qidx) = Inf; D_l1(qidx) = Inf; D_c(qidx) = Inf;

% sort and pick topK
[~, idx_e] = sort(D_e, 'ascend'); topIdxs{1} = idx_e(1: min(topK, numel(idx_e)));
[~, idx_l1] = sort(D_l1, 'ascend'); topIdxs{2} = idx_l1(1: min(topK, numel(idx_l1)));
[~, idx_c] = sort(D_c, 'ascend'); topIdxs{3} = idx_c(1: min(topK, numel(idx_c)));

% Build rows: each row = [query, topK results]
rows = cell(1,3);
for m = 1:3
    idxList = topIdxs{m};
    rowImgs = cell(1, topK+1); % first column is query
    % read and resize query thumbnail
    qimg = imread(ALLFILES{qidx});
    qthumb = imresize(qimg, thumbSize);
    rowImgs{1} = qthumb;
    for k = 1:numel(idxList)
        timg = imread(ALLFILES{ idxList(k) });
        rowImgs{k+1} = imresize(timg, thumbSize);
    end
    % if less than topK results fill remaining slots with white
    for k = numel(idxList)+1:topK
        rowImgs{k+1} = uint8(255 * ones(thumbSize(1), thumbSize(2), 3));
    end
    rows{m} = rowImgs;
end

% try to label each thumbnail if possible
canInsertText = showLabelsIfPossible && (exist('insertText','file') == 2);
if canInsertText
    % add small labels to first (query) and each top result
    for m = 1:3
        metricName = metrics{m};
        imgs = rows{m};
        % label query
        imgs{1} = insertText(imgs{1}, [2 2], 'Query', 'FontSize', 12, 'BoxOpacity', 0.6, 'BoxColor', 'yellow', 'TextColor', 'black');
        % label results #1..#K
        for k = 1:topK
            lab = sprintf('%s #%d', metricName, k);
            imgs{k+1} = insertText(imgs{k+1}, [2 2], lab, 'FontSize', 12, 'BoxOpacity', 0.5, 'BoxColor', 'white', 'TextColor', 'black');
        end
        rows{m} = imgs;
    end
else
    % If insertText not available, print mapping to console (so labels visible)
    for m = 1:3
        fprintf('--- %s top-%d files ---\n', metrics{m}, topK);
        fprintf('Query: %s\n', ALLFILES{qidx});
        for k = 1:numel(topIdxs{m})
            fprintf('  #%d: %s\n', k, ALLFILES{ topIdxs{m}(k) });
        end
    end
end

% assemble each row into one wide image by horizontal concatenation
rowImgsCombined = cell(1,3);
for m = 1:3
    imgs = rows{m};
    % ensure all images are uint8 RGB (if grayscale convert)
    for i = 1:numel(imgs)
        I = imgs{i};
        if ~isa(I,'uint8'), I = im2uint8(I); end
        if size(I,3)==1, I = cat(3,I,I,I); end
        imgs{i} = I;
    end
    rowImgsCombined{m} = cat(2, imgs{:}); % horizontal concatenation
end

% stack rows vertically (each row may have different width — ensure same width)
widths = cellfun(@(x) size(x,2), rowImgsCombined);
maxw = max(widths);
for m=1:3
    if size(rowImgsCombined{m},2) < maxw
        padW = maxw - size(rowImgsCombined{m},2);
        padBlock = uint8(255 * ones(size(rowImgsCombined{m},1), padW, 3));
        rowImgsCombined{m} = [rowImgsCombined{m}, padBlock];
    end
end

combinedImage = cat(1, rowImgsCombined{:}); % vertical stack: Euclid row, City row, Cosine row

% Optional: add metric titles as a white strip at left of each row (text-free)
% Create left label blocks with text drawn in console if insertText isn't present.
if canInsertText
    % already labeled each thumbnail with metric text; nothing to do
else
    % create thin left stripes with metric names using imshow text overlay is not in-image,
    % so instead create small white label stripes to separate rows visually:
    
    % create a white stripe of height stripeH and same width & channels as combinedImage
    [Hc, Wc, Cc] = size(combinedImage);
    stripeH = 30; % or whatever height you want
    stripeBlock = uint8(255 * ones(stripeH, Wc, Cc));

    % prepend the stripe above the image (i.e. 'pre' behaviour)
    combinedImage = cat(1, stripeBlock, combinedImage);
    % NOTE: text overlay inside pixels without insertText is more work; console labels above suffice.
end

% show and save
figure('Name','Combined retrieval results','NumberTitle','off'); imshow(combinedImage); axis off;
imwrite(combinedImage, outFullPath);
fprintf('Saved combined results to %s\n', outFullPath);

