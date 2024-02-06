%% Question 1 - Part A
% ODE: u' = -50(u-cos(t)), 0<t<=10, u0 = 1, dt=0.01

%initializing iteration interval, step, and IC
dt = 0.01;
t = [0:dt:10];
u0=1;

%defining deriv function and Analytical soln to ODE
diff_func = @(t,u) -50*(u-cos(t));
exact_soln = @(t) (2500/2501)*cos(t) + (50/2501)*sin(t)+(1/2501)*exp(-50*t);

%Calling Euler function to evolve IC over time
u_expliciteuler = Euler(u0,diff_func,dt,t,"Explicit");
u_impliciteuler = Euler(u0,diff_func,dt,t,"Implicit");
u_improvedeuler = Euler(u0,diff_func,dt,t,"Improved");
u_cn = CrankNicolson(u0,diff_func,dt,t);
u_rk4 = RK4(u0,diff_func,dt,t);

%Plotting Solutions
figure
plot(t,u_expliciteuler, 'DisplayName','Explicit Euler')
hold on
plot(t,u_impliciteuler, 'DisplayName','Implicit Euler')
plot(t,u_cn, 'DisplayName','Crank Nicolson')
plot(t,u_improvedeuler, 'DisplayName','Improved Euler')
plot(t,u_rk4, 'DisplayName','RK4')
plot(t,exact_soln(t),'--','DisplayName','Actual Solution')
title("Numerical Solutions to  Curtiss-Hirschfelder Eqtn for Different Schemes")
xlabel("t")
ylabel("u")
legend show

%Plotting Errors from Analytical Soln
figure
loglog(t,abs(exact_soln(t) - u_impliciteuler),'DisplayName','Implicit Euler')
hold on
loglog(t,abs(exact_soln(t) - u_expliciteuler),'DisplayName','Explicit Euler')
loglog(t,abs(exact_soln(t) - u_cn),'DisplayName','Crank Nicolson')
loglog(t,abs(exact_soln(t) - u_improvedeuler),'DisplayName','Improved Euler')
loglog(t,abs(exact_soln(t) - u_rk4),'DisplayName','RK4')
ylabel("Error (from Analytical Soln)")
xlabel("t")
title("Plot of Solution error Relative to Analytical Soln over Time")
legend show

%ERROR COMPARISON
%As expected, the errors for the CN and RK4 methods are significantly lower
%than those of the Explicit and Implicit euler methods. This is explained by 
% the fourth-order convergence of RK4 and the second-order
%convergence of CN and Improved euler as compared to first-order 
% convergence in the other methods. It is noted that eventually, in high
% order schemes such as RK4, the errors can become dominated by the
% the impact of exploding coefficients in high-order derivatives of the analytical 
% solution (such as the coefficient multiplying e^-50t)


%CN OUT OF PHASE:
%The reason why the truncation error in the CN scheme is directly out of
%phase with the euler (&RK) schemes is because when theta is set to 1/2, the
%second derivative term from the taylor expansion of the 
% scheme vanishes. This leaves a third derivative leading term. The 
% solution U is chiefly dominated by sinusoidal terms (on the
% interval of interest) as indicated by the analytical solution. Moreover, 
% the coeffient is near 1 on one sinusoidal term, and near zero on all 
% other terms. As a result, the additional derivative in the leading order 
% error term present in the CN scheme has the ancillary effect of shifting 
% the errors by half the frequency. It is noted that we are only considering
% the absolute value of the errors here, as the sign may also be flipped during
% differentiation

%%
%Three functions were used here, (i) the euler function - which had
%built-in functionality to choose from explicit, implicit, or improved,
%(ii) the crank-nicolson function, a subset of a theta-solving method
%where theta is set to 0.5, and (iii) the rk4 function, which solves the
%ODE using the rk4 method.

%EULER:
type Euler.m

%CRANK NICOLSON
type CrankNicolson.m

%RK4
type rk4.m

%% Question 1 - Part B
%Initializing parameters & arrays
diff_func = @(t,u) -50*(u-cos(t));
exact_soln = @(t) (2500/2501)*cos(t) + (50/2501)*sin(t)+(1/2501)*exp(-50*t);
s = [8:16];
N = 2.^s;
dt = 10./N;
u0 = 1;
errors_ee = zeros(1,length(N));
errors_ime = zeros(1,length(N));
errors_ipe = zeros(1,length(N));
errors_cn = zeros(1,length(N));
errors_rk = zeros(1,length(N));

%Finding Final-time Errors
for j = 1:length(dt)
    t = [0:dt(j):10];
    theor_points = exact_soln(t);
    final_theor = theor_points(end);

    %explicit euler
    u_expliciteuler = Euler(u0,diff_func,dt(j),t,"Explicit");
    errors_ee(j) = abs(final_theor - u_expliciteuler(end));

    %Implicit euler
    u_impliciteuler = Euler(u0,diff_func,dt(j),t,"Implicit");
    errors_ime(j) = abs(final_theor - u_impliciteuler(end));

    %Improved euler
    u_improvedeuler = Euler(u0,diff_func,dt(j),t,"Improved");
    errors_ipe(j) = abs(final_theor - u_improvedeuler(end));
    
    %Crank Nicolson
    u_cn = CrankNicolson(u0,diff_func,dt(j),t);
    errors_cn(j) = abs(final_theor - u_cn(end));
    
    %RK4
    u_rk4 = RK4(u0,diff_func,dt(j),t);
    errors_rk(j) = abs(final_theor - u_rk4(end));
end
figure
loglog(N,errors_ee,'--*','DisplayName','Explicit Euler')
hold on
loglog(N,errors_ime,'--*','DisplayName','Implicit Euler')
loglog(N,errors_ipe,'--*','DisplayName','Improved Euler')
loglog(N,errors_cn,'--*','DisplayName','CN')
loglog(N,errors_rk,'--*','DisplayName','RK4')
loglog(N,N.^-2,"-.",'DisplayName',"O(1/N^2)")
loglog(N,N.^-1,"-.",'DisplayName',"O(1/N)")
loglog(N,N.^-4,"-.",'DisplayName',"O(1/N^4)")
title("Final-Time Error vs Number of Grid Points for Different Schemes")
xlabel("Number of Points (N+1)")
ylabel("Error")
legend show
hold off

%ERROR COMPARISON
%As expected, explicit euler and implicit euler converged like o(1/n),
%while Improved Euler and CN converged like o(1/n^2) and RK4 converged like
%o(1/n^4)

%% Question 2
% ODE: u'' -c(1-u^2)u'+u = 0
%rewritten as two ODEs:
% [v0,v1] = [u',c(1-u^2)v0-u]

%Initializing ICs and Grid
figure
v0_0 =0.5; 
v1_0 = 0.5;
t = linspace(0,20,10001);
dt = t(2) - t(1);

%Solving for U (under epsilon = 1 or 5)
u_points_1 = State_IE(v0_0,v1_0,dt,t,1);
u_points_5 = State_IE(v0_0,v1_0,dt,t,5);

%Plotting
plot(t,u_points_1,'DisplayName',"Epsilon = 1")
hold on
plot(t,u_points_5,'DisplayName',"Epsilon = 5")
xlabel("t")
ylabel("u(t)")
title("Plot of U vs. t from Numerical Soln to Van der Pol Equation")
legend show

%As visible on the plots, both initial conditions are met and increasing
%epsilon has the effect of reducing the frequency and sharpening the
%oscilations of the curve

%%
%Two additional functions were used here to solve the 2nd order nonlinear
%ODE. The state IE function took in the transformed ODE for this specific
%problem and solved it, making calls to the newton function to solve the
%nonlinear equation specific to implicit euler.

%NEWTON RAPHSON
type Newton.m

%STATE IE:
type State_IE.m