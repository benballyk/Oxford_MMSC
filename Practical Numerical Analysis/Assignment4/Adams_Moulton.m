function u_points = Adams_Moulton(u0,t_points,RHS_func,type)
%ADAMS_Moulton solved the adams-moulton scheme using the given innitial
%condition, t-points, and RHS of the First-order ODE. Type specifies how to
%precompute the first few points (options are EE for explicit euler or RK4
%for RK4)
dt = t_points(2) - t_points(1);
u = zeros(1,length(t_points));
u(1) = u0;

if type == "EE"
%Using Explicit Euler to solve for entries 2-4
    for i = 2:3
    u(i) =  u(i-1) + dt*RHS_func(t_points(i-1),u(i-1));
    end
elseif type == "RK4"
%Using RK4 to solve for entries 2-4
    for i = 1:2
        k1 = RHS_func(t_points(i),u(i));
        k2 = RHS_func(t_points(i)+0.5*dt, u(i) + 0.5*k1*dt);
        k3 = RHS_func(t_points(i)+0.5*dt, u(i) + 0.5*k2*dt);
        k4 = RHS_func(t_points(i)+dt, u(i) + k3*dt);

        u(i+1) = u(i) + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
    end
end

%Solving for the remaining U points along the time grid IMPLICITLY
for i = 4:length(t_points)
    a = u(i-3);
    b = u(i-2);
    c = u(i-1);

    impfunc = @(u) u - c - (1/24)*dt*(9*RHS_func(t_points(i),u) + 19*RHS_func(t_points(i-1),c) - ...
        5*RHS_func(t_points(i-2),b) +RHS_func(t_points(i-3),a));
    funcderiv = @(t,u) 1 - 3*exp(2*t)*u.^2;
    impfuncderiv = @(u) 1 - (1/24)*dt*(9*funcderiv(t_points(i),u));
    root = Newton(u(i-1),impfunc, impfuncderiv, 0.00001);
    u(i) = root;
end
u_points = u;
end

