function root = NewtonComplex(z0,func,funcderiv,tol)
%I realize in retrospect that defining this function was redundant
%i.e. the non-complex version would have worked just as well
n_iter=0;
z = z0;
    while abs(func(z))>tol
        z = z - func(z)/funcderiv(z);
        n_iter = n_iter+1;
    end
root = z;
end

