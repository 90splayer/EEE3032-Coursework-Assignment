function D = chisq_distance(A, B)
%CHISQ_DISTANCE Compute Chi-Square distance between two feature sets.
%
%   D = chisq_distance(A, B)
%
%   Inputs:
%     A - N1 x D matrix (each row a feature vector)
%     B - N2 x D matrix (each row a feature vector)
%
%   Output:
%     D - N1 x N2 matrix of chi-square distances
%
%   Formula:
%     chi2(a,b) = 0.5 * sum( ((a - b).^2) ./ (a + b + eps) )
%
%   This function does not require any toolboxes.

    if nargin < 2
        error('Two inputs required (A and B)');
    end

    if size(A,2) ~= size(B,2)
        error('Feature dimension mismatch: A is %d-D, B is %d-D', size(A,2), size(B,2));
    end

    N1 = size(A,1);
    N2 = size(B,1);
    D  = zeros(N1, N2);

    % Compute pairwise Chi-square distances
    for i = 1:N1
        a = A(i,:);
        % vectorized computation across all rows of B
        num = (B - a).^2;
        den = (B + a) + eps;
        D(i,:) = 0.5 * sum(num ./ den, 2)';  % 0.5 * sum over dimensions
    end
end
