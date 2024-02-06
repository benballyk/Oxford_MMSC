function [root,n_iter] = Newton(x0,func,funcderiv,tol)
%Finds a root of a function using NR iteration
n_iter=0;
x = x0;
    while abs(func(x))>tol
        x = x - func(x)/funcderiv(x);
        n_iter = n_iter+1;
    end
root = x;
end


