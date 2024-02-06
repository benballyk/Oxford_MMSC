function polyvalue = horner(plotting_x,coeffs)
%Evaluates the polynomial with coefficients corresponding to coeffs 
% at plotting_x using the horner method
polyvalue = zeros(1,length(plotting_x));
for j = 1:length(plotting_x)
    b = coeffs(end);
    for k = 1:(length(coeffs)-1)
        b = coeffs(end-k) + b*plotting_x(j);
    end
polyvalue(j) = b;
end
end

