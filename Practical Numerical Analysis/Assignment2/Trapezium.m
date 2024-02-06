function integralvalue = untitled(func,xk)
%Integrates func using trapezius rule
h = (xk(end) - xk(1))/(length(xk)-1);
sum = 0;
for i = 1:(length(xk)-1)
    currentavgheight = func(xk(i)) + func(xk(i+1));
    sum = sum + currentavgheight;
integralvalue = (h/2)*sum;
end

