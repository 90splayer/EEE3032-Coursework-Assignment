function desc = colour_grid_descriptor(img, Q, gridRows, gridCols)
% returns 1 x (Q^3 * gridRows * gridCols) concatenated histograms
% img is double in [0,1], possibly grayscale replicated to 3-ch already


[h,w,~] = size(img);
rowEdges = round(linspace(1, h+1, gridRows+1));
colEdges = round(linspace(1, w+1, gridCols+1));

numBins = Q^3;
desc = zeros(1, numBins * gridRows * gridCols);
pos = 1;

for r = 1:gridRows
    for c = 1:gridCols
        r1 = rowEdges(r); r2 = rowEdges(r+1)-1;
        c1 = colEdges(c); c2 = colEdges(c+1)-1;
        patch = img(r1:r2, c1:c2, :);
        % quantize channels to 0..Q-1
        rbin = floor(patch(:,:,1) * Q); rbin(rbin==Q) = Q-1;
        gbin = floor(patch(:,:,2) * Q); gbin(gbin==Q) = Q-1;
        bbin = floor(patch(:,:,3) * Q); bbin(bbin==Q) = Q-1;
        idx = rbin * Q^2 + gbin * Q + bbin; % 0-based
        idx = idx(:);
        % histcounts (bins 0..Q^3-1)
        hcounts = histcounts(idx, -0.5:(numBins-0.5));
        % L1-normalise per cell (recommended)
        hcounts = hcounts / (sum(hcounts) + eps);
        desc(pos:pos+numBins-1) = hcounts;
        pos = pos + numBins;
    end
end
%H = H / (sum(H)+eps);
end
