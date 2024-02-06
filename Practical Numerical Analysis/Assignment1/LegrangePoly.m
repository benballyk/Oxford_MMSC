function functionvalue = LegrangePoly(wk,func,fx_points,gridpoints,plotpoint)
%plotpoint is the x-value for which we wish to evaluate Pn(x)

num_sum = 0;
denom_sum = 0;
if any((plotpoint - gridpoints) == 0)
    functionvalue = func(plotpoint);
else
    for p = 1:length(fx_points)
        num_arg = fx_points(p)*wk(p)/(plotpoint - gridpoints(p));
        denom_arg = wk(p)/(plotpoint - gridpoints(p));
        num_sum = num_sum + num_arg;
        denom_sum = denom_sum + denom_arg;
    end
    functionvalue = num_sum / denom_sum;
end
end


