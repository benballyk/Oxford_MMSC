function [root,n_iter] = RF(a,b,func,tol)
%Uses RF algo to find a root given interval, function, tolerance
c = (a*func(b)-b*func(a))/(func(b)-func(a));
n_iter= 0;
while abs(func(c)) > tol
        c = (a*func(b)-b*func(a))/(func(b)-func(a));
        if func(a)*func(c)<0
            b=c;
        else
            a=c;
        end
        n_iter = n_iter+1;
end
root = c;
end

