function [xdata,ydata] = linsplineset(x_set,func,numeval_per_line)
%LINSPLINESET Summary of this function goes here
%   Detailed explanation goes here
y_set = func(x_set);
ydata = []; 
xdata = [];
meshsize = (x_set(2)-x_set(1))/numeval_per_line;
for i = 1:(length(x_set)-1)
    lineeval = @(x) y_set(i) + (y_set(i+1)-y_set(i))*(x-x_set(i))/(x_set(i+1)-x_set(i));

    x = linspace(x_set(i),x_set(i+1)-meshsize,numeval_per_line);
    currentlinedata = lineeval(x);
    ydata = [ydata, currentlinedata];
    xdata = [xdata, x];

end

