function D = my_pdist2(A, B, metric)
%MY_PDIST2 lightweight replacement for pdist2 (no toolboxes needed)
% A: N1 x D matrix
% B: N2 x D matrix
% metric: 'euclidean', 'cosine', or 'chisq'

if nargin < 3
    metric = 'euclidean';
end

switch lower(metric)
    case 'euclidean'
        % (a - b)^2 = a^2 + b^2 - 2ab
        A2 = sum(A.^2, 2);
        B2 = sum(B.^2, 2);
        D = sqrt(max(bsxfun(@plus, A2, B2') - 2*(A*B'), 0));

    case 'cosine'
        % Normalize rows
        A = A ./ (sqrt(sum(A.^2, 2)) + eps);
        B = B ./ (sqrt(sum(B.^2, 2)) + eps);
        D = 1 - (A * B');  % cosine distance = 1 - cosine similarity

    case 'chisq'
        % Chi-square distance: 0.5 * sum((a-b)^2 / (a+b))
        N1 = size(A,1); N2 = size(B,1);
        D = zeros(N1,N2);
        for i = 1:N1
            num = (B - A(i,:)).^2;
            den = (B + A(i,:) + eps);
            D(i,:) = 0.5 * sum(num ./ den, 2)';
        end

    otherwise
        error('Unknown metric: %s', metric);
end
end
