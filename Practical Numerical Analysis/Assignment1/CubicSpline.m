function [xdata,ydata] = CubicSpline(x_set,sigmas,alpha,beta,numeval_per_line)
%Generates a set of cubic splines on a grid given by x_set, with parameters
%alpha, beta, and sigmas. Evaluates splines a number of times given by
%numeval_per_line
ydata = []; 
xdata = [];
h = (x_set(2)-x_set(1));
for i = 2:(length(x_set))
lineeval = @(x) (1/(6*h))*((sigmas(i-1))*(x_set(i)-x).^3 + (sigmas(i))*(x-x_set(i-1)).^3) + alpha(i)*(x-x_set(i-1))+beta(i)*(x_set(i)-x);
    for j = linspace(x_set(i-1),x_set(i),numeval_per_line)
    currentpointdata = lineeval(j);  
    ydata = [ydata, currentpointdata];
    xdata = [xdata, j];
    end
end
end