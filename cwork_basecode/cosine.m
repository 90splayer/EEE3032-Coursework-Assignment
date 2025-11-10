function dst=cosine(F1, F2)

% This function should compare F1 to F2 - i.e. compute the distance
% between the two descriptors

dst = 1 - (dot(F1, F2) / (norm(F1)*norm(F2) + eps));

return;
