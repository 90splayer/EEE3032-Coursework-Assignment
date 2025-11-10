function H = lpd_grid_descriptor(imgGray, gridRows, gridCols, numNeighbors)
% Simple 3x3 LBP (8 neighbors). Returns concatenated histograms per cell.
% imgGray: double in [0,1] or uint8 grayscale
if ~isfloat(imgGray), imgGray = im2double(imgGray); end

% pad and compute 3x3 neighborhoods
[h,w] = size(imgGray);
rowEdges = round(linspace(1, h+1, gridRows+1));
colEdges = round(linspace(1, w+1, gridCols+1));

% Precompute 8 neighbor offsets (clockwise)
offs = [ -1 -1; -1 0; -1 1; 0 1; 1 1; 1 0; 1 -1; 0 -1 ];

numBins = 2^8; % 256
H = [];

%padded = padarray(imgGray, [1 1], 'replicate', 'both'); % pad so indexing safe
% --- manual replicate padding (no toolbox) ---
[h, w] = size(imgGray);
padded = zeros(h+2, w+2);
padded(2:end-1, 2:end-1) = imgGray;  % center
% replicate border pixels
padded(1,2:end-1)   = imgGray(1,:);   % top row
padded(end,2:end-1) = imgGray(end,:); % bottom row
padded(2:end-1,1)   = imgGray(:,1);   % left col
padded(2:end-1,end) = imgGray(:,end); % right col
% replicate corners
padded(1,1)         = imgGray(1,1);
padded(1,end)       = imgGray(1,end);
padded(end,1)       = imgGray(end,1);
padded(end,end)     = imgGray(end,end);
% ----------------------------------------------


for r = 1:gridRows
    for c = 1:gridCols
        r1 = rowEdges(r); r2 = rowEdges(r+1)-1;
        c1 = colEdges(c); c2 = colEdges(c+1)-1;
        patch = padded(r1:(r2+2), c1:(c2+2)); % +2 because padded
        % compute LBP codes for patch (vectorised)
        [pr, pc] = size(patch);
        codes = zeros(pr-2, pc-2);
        center = patch(2:end-1, 2:end-1);
        code = zeros(size(center));
        bit = 1;
        for k = 1:8
            off = offs(k,:);
            neigh = patch(2+off(1):end-1+off(1), 2+off(2):end-1+off(2));
            code = code + (neigh >= center) * (2^(k-1));
        end
        codes = code;
        idxs = codes(:);
        % histogram 0..255
        hcounts = histcounts(idxs, -0.5:(numBins-0.5));
        hcounts = hcounts / (sum(hcounts) + eps);
        H = [H, hcounts];
    end
end
end
