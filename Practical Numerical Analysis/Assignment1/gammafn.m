function gamma_x = gammafn(plotpoints,grid)
%Input (i) a vector of the x points for which the polynomial will later be
%evaluated, and (ii) a vector of grid points. Returns gamma(x) for each x
%in the input
gamma_x = zeros(1,length(plotpoints));
    for j = 1:length(plotpoints)
        x_vector = plotpoints(j).*ones(1,length(grid));
        term_vector = x_vector - grid;
        gamma_x(j) = prod(term_vector);
    end
end

