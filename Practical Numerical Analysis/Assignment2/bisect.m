function [roots,n_iter] = bisect(a0,b0,func,tol,nintervals,findmany)
%UNTITLED Summary of this function goes here
%   Detailed explanation goes here
n_iter=0;
a = a0;
b = b0;
if func(a)*func(b)<=0 && findmany==1
    intervalsize = (b - a)/nintervals;
    roots = []
    for j = a:intervalsize:(b-intervalsize)
        a = j;
        b = j+intervalsize;
        while abs(b-a) > tol
            c = (a+b)/2;
            if func(a)*func(c)<0
                b=c;
            else
                a=c;
            end
            n_iter = n_iter+1;
        end
        if func(a)*func(b)<0
            roots = [roots, (a+b)/2];
        else
            continue
        end
    end
elseif func(a)*func(b)<=0 && findmany ==0
    a = a0;
    b = b0;
    c = (a+b)/2;
    while abs(func(c)) > tol
            c = (a+b)/2;
            if func(a)*func(c)<0
                b=c;
            else
                a=c;
            end
            n_iter = n_iter+1;
    end
    roots = c;
end
end

