function C = my_confusionmat(trueLabels, predLabels)
%MY_CONFUSIONMAT  Basic replacement for MATLAB's confusionmat
% trueLabels, predLabels: vectors of integer or categorical class labels
% Output: C(i,j) = number of samples with true=i and predicted=j

% Ensure column vectors
trueLabels = trueLabels(:);
predLabels = predLabels(:);

% Find unique labels (sorted)
allLabels = unique([trueLabels; predLabels]);
numClasses = numel(allLabels);
C = zeros(numClasses);

% Fill counts
for i = 1:numel(trueLabels)
    a = find(allLabels == trueLabels(i));
    b = find(allLabels == predLabels(i));
    C(a,b) = C(a,b) + 1;
end
end
