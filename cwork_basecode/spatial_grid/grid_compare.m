function d = grid_compare(a,b)
% Simple Euclidean distance between two row vectors
% a, b are 1 x D
d = sqrt( sum( (a - b).^2 ) );
end
