function [vander, coeffs] = Vandermonde(grid,fx_points)
%Generates Vandermonde matrix and solves for coefficiends of monomial
%polynomial
vander = zeros(length(grid));
for i = 1:length(grid)
    vander(:,i) = (grid.^(i-1))';
end
coeffs = vander \ fx_points;
end

