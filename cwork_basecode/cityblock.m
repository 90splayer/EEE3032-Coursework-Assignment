function dst=cityblock(F1, F2)

% This function should compare F1 to F2 - i.e. compute the distance
% between the two descriptors

x=F1-F2; 
x=sum(x); 
dst = x;

return;