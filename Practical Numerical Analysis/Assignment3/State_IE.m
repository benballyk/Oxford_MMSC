function u_points = State_IE(u0,v0,dt,t,epsilon)
%STATE_IE **I was innitially trying to generalize this to any nonlinear
%second order ODE, but could not figure it out (is it possible?).
%Solves the van der pol equation with u(0)= u0, u'(0)=v0, time step =dt,
%epsilon = a constant in the differential equation, over a range of
%times, t
v = zeros(1,length(t));
u = zeros(1,length(t));
v(1) = v0; u(1)=u0;

for i = 1:(length(t)-1)
    a = v(i);
    b = u(i);
    rootfunc_v = @(v) v - a - dt*(epsilon*(1 - (dt*v+b)^2)*v-dt*v-b);
    %rootfuncderiv = @(v) (rootfunc_v(v+eps) - rootfunc_v(v)) / eps; 
    rootfuncderiv = @(v) 1 - dt*(-2*dt*v*epsilon*(dt*v+b)+epsilon*(1-(dt*v+b)^2)-dt);
    %implicit_root = fzero(rootfunc_v,v(i));
    implicit_root = Newton(v(i),rootfunc_v,rootfuncderiv,0.0001);
    v(i+1) = implicit_root;

    u(i+1) = v(i+1)*dt + b;
end
u_points = u;

