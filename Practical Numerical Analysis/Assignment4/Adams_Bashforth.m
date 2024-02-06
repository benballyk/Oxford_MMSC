function u_points = Adams_Bashforth(u0,t_points,RHS_func,type)
%ADAMS_BASHFORTH solved the adams-bashforth scheme using the given innitial
%condition, t-points, and RHS of the First-order ODE. Type specifies how to
%precompute the first few points (options are EE for explicit euler or RK4
%for RK4)
dt = t_points(2) - t_points(1);
u = zeros(1,length(t_points));
u(1) = u0;

if type == "EE"
%Using Explicit Euler to solve for entries 2-4
    for i = 2:4
    u(i) =  u(i-1) + dt*RHS_func(t_points(i-1),u(i-1));
    end
elseif type == "RK4"
%Using RK4 to solve for entries 2-4
    for i = 1:3
        k1 = RHS_func(t_points(i),u(i));
        k2 = RHS_func(t_points(i)+0.5*dt, u(i) + 0.5*k1*dt);
        k3 = RHS_func(t_points(i)+0.5*dt, u(i) + 0.5*k2*dt);
        k4 = RHS_func(t_points(i)+dt, u(i) + k3*dt);

        u(i+1) = u(i) + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
    end
end

%Solving for the remaining U points along the time grid
for i = 5:length(t_points)
    u(i) = u(i-1) + (1/24)*dt*(55*RHS_func(t_points(i-1),u(i-1)) - 59*RHS_func(t_points(i-2),u(i-2)) + ...
        37*RHS_func(t_points(i-3),u(i-3)) -9*RHS_func(t_points(i-4),u(i-4)));
end
u_points = u;
end




