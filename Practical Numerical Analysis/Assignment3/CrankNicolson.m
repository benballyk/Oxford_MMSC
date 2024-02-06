function u_points = CrankNicolson(u0,diff_func,dt,t)
%Uses the crank nicolson scheme to solve the FOLDE given by diff_func over 
% a set of times defined by t, starting from IC defined by u0 with time
% step dt
%
%Note: Could have hypothetically created a generalized theta-method
%function to robustly handle all cases, but its far past my bedtime.
% Note: fzero was used here rather than newton-raphson to generalize to any 
% FOLDE. More volatile behaviour was exhibited when seeking to generalize with
%newton
u = zeros(1,length(t));
u(1) = u0;

for i = 1:(length(t)-1)
    a = u(i);
    explicitpart = 0.5*dt*diff_func(t(i),u(i));
    rootfunc = @(u) u - a - explicitpart - 0.5*dt*diff_func(t(i+1),u);
    %rootfuncderiv = @(u) (rootfunc(u+eps) - rootfunc(u-eps)) / (2*eps);
    implicit_root = fzero(rootfunc,u(i));
    %implicit_root = Newton(u(i),rootfunc,rootfuncderiv,0.00001);
    u(i+1) = implicit_root;
end
u_points = u;
end
