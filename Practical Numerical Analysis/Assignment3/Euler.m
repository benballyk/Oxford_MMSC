function u_points = Euler(u0,diff_func,dt,t,type)
%Choose between either implicit or explicit euler to evolve 
%the innitial cond. of the ODE over time steps (dt)
% type is either "Implicit", "Explicit", or "Improved"
u = zeros(1,length(t));
u(1) = u0;
if type == "Explicit"
    for i = 1:(length(t)-1)
        u(i+1) = u(i) + dt*diff_func(t(i),u(i));
    end
    u_points = u;
elseif type == "Implicit"
    for i = 1:(length(t)-1)
        a = u(i);
        rootfunc = @(u) u - a - dt*diff_func(t(i+1),u);
        rootfuncderiv = @(u) (rootfunc(u+eps) - rootfunc(u)) / eps;
        implicit_root = Newton(u(i),rootfunc,rootfuncderiv,0.00001);
        u(i+1) = implicit_root;
    end
    u_points = u;
elseif type == "Improved"
    for i = 1:(length(t)-1)
        a = u(i);
        u_fwd_est = u(i) + dt*diff_func(t(i),u(i));
        u(i+1) = 0.5*u(i) + 0.5*(u_fwd_est) + 0.5*dt*diff_func(t(i+1),u_fwd_est);
    end
    u_points = u;
end
end

