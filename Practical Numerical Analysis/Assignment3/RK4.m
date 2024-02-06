function u_points = RK4(u0,diff_func,dt,t)
%Uses the RK4 scheme to solve the FOLDE given by diff_func with IC given 
% by u0, time step given by dt, and over a range of times, t
u = zeros(1,length(t));
u(1) = u0;

for i = 1:(length(t)-1)
    k1 = diff_func(t(i),u(i));
    k2 = diff_func(t(i)+0.5*dt, u(i) + 0.5*k1*dt);
    k3 = diff_func(t(i)+0.5*dt, u(i) + 0.5*k2*dt);
    k4 = diff_func(t(i)+dt, u(i) + k3*dt);

    u(i+1) = u(i) + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
end
u_points = u;

