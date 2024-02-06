function [points] = cheb(interval,numpoints)
%CHEB Summary of this function goes here
%   interval is [lower, upper]

points = (interval(2) - interval(1))*(cos(linspace(pi,0,numpoints))-(-1))/2
end

