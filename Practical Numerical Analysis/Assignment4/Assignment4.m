%% Question 2
% Explicit and Implicit Linear Multistep Methods
%Here we will use the two given fourth-order schemes to compute solutions
%to the given IVP with timestep dt=1/32. We note that the given
%recursive formulations of the multistep schemes require the first two or
%three time-steps of the solution to be precomputed (in the implicit
% and explicit cases, respectively). As a result, we will use the explicit
% euler method to compute all required steps for which external information
% (conditions) do not exist.

%Initializing step, time points, & IC
dt = 1/32;
t_points = [0:dt:4];
u0 = 1;

%Defining RHS function and Analytical Soln
func = @(t,u) u*(1-exp(2*t)*u.^2) - exp(-t)*(2*cos(2*pi*t)-(cos(2*pi*t).^3)+ 2*pi*sin(2*pi*t));
soln = @(t) exp(-t).*cos(2*pi*t);

%Adams-Bashforth
u_points_exp  = Adams_Bashforth(u0,t_points,func,"EE");
u_points_imp = Adams_Moulton(u0,t_points,func,"EE");
figure
plot(t_points, soln(t_points),'DisplayName','Analytical Solution')
hold on
plot(t_points,u_points_exp, 'DisplayName','Adams-Bashforth')
plot(t_points,u_points_imp, 'DisplayName','Adams-Moulton')
xlabel('t')
ylabel('U')
title("Performance of Various Numerical Schemes on the ODE")
legend show

%%
%Here we created the Adams-Bashforth and Adams-Moulton functions to
%implement the explicit and implicit multistep schemes on the ODE. The
%explicit euler and RK4 methods were built in the pre-compute the first few
%points (neccesary prior to implementing the multistep schemes. Note that
%newton's method was also implemented for the implicit case.

%Adams-Bashforth
type Adams_Bashforth.m

%Adams-Moulton:
type Adams_Moulton.m

%% Question 3
figure
N_points = [16,64,256,1024,2048,10000];
t_interval = [0,1];
dt_vals = (t_interval(2) - t_interval(1))./N_points;
final_theor = soln(1);

errors_eab = zeros(1,length(N_points));
errors_eam = zeros(1,length(N_points));
errors_rab = zeros(1,length(N_points));
errors_ram = zeros(1,length(N_points));

for p = 1:length(N_points)
    dt = dt_vals(p);
    t = t_interval(1):dt:t_interval(2);

    %Adams-Bashforth
    u_eab = Adams_Bashforth(u0,t,func,"EE");
    u_rab = Adams_Bashforth(u0,t,func,"RK4");
    errors_eab(p) = abs(final_theor - u_eab(end));
    errors_rab(p) = abs(final_theor - u_rab(end));

    %Adams-Moulton
    u_eam = Adams_Moulton(u0,t,func,"EE");
    u_ram = Adams_Moulton(u0,t,func,"RK4");
    errors_eam(p) = abs(final_theor - u_eam(end));
    errors_ram(p) = abs(final_theor - u_ram(end));
end

loglog(N_points, errors_eab,"-*",'DisplayName','EE: Adams-Bashforth')
hold on
loglog(N_points, errors_eam,"-*",'DisplayName','EE: Adams-Moulton')
loglog(N_points, errors_rab,"-*",'DisplayName','RK4: Adams-Bashforth')
loglog(N_points, errors_ram,"-*",'DisplayName','RK4: Adams-Moulton')
loglog(N_points,(N_points).^-2,'-.','DisplayName','O(1/N^2)')
loglog(N_points,(N_points).^-4,'-.','DisplayName','O(1/N^4)')
xlabel("Number of t-Points (N)")
ylabel("Final Error")
title("Plot of Final Error Vs N for Various Schemes")
legend show

%As shown, the explicit euler methods follow O(n^-2) while the rk4 methods
%roughly follow O(n^-4). It is noted that divergent brhaviour was exhibited
%by the adams-moulton scheme in the Rk4 case (the root of this problem has
%not yet been located).

%% Question 4
%Initializing Grid Parameters, Theta, exact Soln
figure
N = [32,64,128,256];
dx_vals = 1./N;
dt_vals = 0.5.*(dx_vals.^2);
e_soln = @(x,t) exp(-((3*pi/2)^2).*t).*( sin(x.*3*pi/2) - (3*pi/2)*cos(x.*3*pi/2));

%Initializing BCs, IC
u_x_0 = @(x) sin(3*pi*x/2) - (3*pi/2)*cos(3*pi*x/2);
u_0_t = @(t) -(3*pi/2)*exp((-(3*pi/2)^2).*t);
u_1_t = @(t) -exp((-(3*pi/2)^2).*t);

%Initializing error arrays
max_error_uee = zeros(1,length(N));
max_error_ucn = zeros(1,length(N));
max_error_uie = zeros(1,length(N));

for j = 1:length(N)
    dt = dt_vals(j);
    dx = dx_vals(j);
    x_points = [0:dx:1];
    t_points = [0:dt:0.25];
    end_discrete_soln = e_soln(x_points,0.25);

    %Theta = 0
    u_ee = heat_eqn(x_points,t_points,u_x_0,u_0_t,u_1_t,0);
    abs_diff_ee = abs(u_ee(:,end) - end_discrete_soln');
    max_error_uee(j) = max(abs_diff_ee);

    %Theta = 0.5
    u_cn = heat_eqn(x_points,t_points,u_x_0,u_0_t,u_1_t,0.5);
    abs_diff_cn = abs(u_cn(:,end) - end_discrete_soln');
    max_error_ucn(j) = max(abs_diff_cn);

    %Theta = 1
    u_ie = heat_eqn(x_points,t_points,u_x_0,u_0_t,u_1_t,1);
    abs_diff_ie = abs(u_ie(:,end) - end_discrete_soln');
    max_error_uie(j) = max(abs_diff_ie);
end

loglog(N,max_error_uee,'DisplayName','Explicit Euler (Theta = 0)')
hold on
loglog(N,max_error_ucn,'DisplayName','Crank-Nicolson (Theta = 0.5)')
loglog(N,max_error_uie,'DisplayName','Implicit Euler (Theta = 1)')
loglog(N,N.^-2,'-.','DisplayName','O(1/N^2)')
xlabel("N")
ylabel("Max Error @ T=0.25")
title("Final Errors Vs N for Heat Equation under Various Schemes")
legend show
hold off

Nt = 0.25./dt_vals;
figure
loglog(Nt,max_error_uee,'DisplayName','Explicit Euler (Theta = 0)')
hold on
loglog(Nt,max_error_ucn,'DisplayName','Crank-Nicolson (Theta = 0.5)')
loglog(Nt,max_error_uie,'DisplayName','Implicit Euler (Theta = 1)')
loglog(Nt,Nt.^-1,'-.','DisplayName','O(1/Nt)')
xlabel("Nt")
ylabel("Max Error @ T=0.25")
title("Final Errors Vs # t-points for Heat Equation under Various Schemes")
legend show


%As expected, the schemes all exhibit O(n^-2) convergence in dx.
% Moreover, all schemes converge like O(nt^-1) in dt. This is expected in
% all schemes except for the crank-nicolson, which should be converging as
% O(n^-2) in both dt and dx.

%% 
%The heat equation function solves the 1D heat equation on a grid of x and
%time points for varying inputs of theta. Here, it is assumed that mu=0.5,
%however this can be easily be changed to become more robust.

type heat_eqn.m

%% Surface Plot
figure
[X,Y] = meshgrid(t_points,x_points);
h = surf(X,Y,u_ee);
set(h,'LineStyle','none')
colormap hot
xlabel("t")
ylabel("X")
zlabel("u(x,t)")
title("Finest-Mesh Plot of 1-D heat Distribution over Time")

%Surface plot looks as expected, obeying BCs and stability principle
%expected of heat equation.

% figure
% discrete_esoln = zeros(length(x_points),length(t_points));
% for k = 1:length(t_points)
%     discrete_esoln(:,k) = e_soln(x_points,t_points(k));
% end
% surf(X,Y,discrete_esoln)