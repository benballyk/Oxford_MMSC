
%% Problem1
%Define degree,n
n = 10:10:100;

%a) analytical value = -20/99
function_a = @(x) 4*pi*x.*sin(20*pi*x).*cos(2*pi*x);
error1_trap = zeros(1,length(n));
error_cc = zeros(1,length(n));
error_GL = zeros(1,length(n));
for i = 1:length(n)
    xk = linspace(0,1,n(i)+1);
    cheb = cos(  pi*([n(i):-1:0]/n(i))  );  %cheb_t function
    integral_trap =  Trapezium(function_a, xk);
    error1_trap(i) = abs(-20/99 - integral_trap);
    integral_cc =  CC(function_a, cheb,0,1);    
    error_cc(i) = abs(-20/99 - integral_cc);
    integral_GL =  GL(function_a, xk,0,1);
    error_GL(i) = abs(-20/99 - integral_GL);
end
figure
semilogy(n,error1_trap,'DisplayName','Trapezius')
hold on
semilogy(n,error_cc,'DisplayName','CC')
semilogy(n,error_GL,'DisplayName','GL')
title("Plot of Integration error for Function A")
xlabel("Order (n)")
ylabel("Error (|diff. from analytical|)")
legend show
hold off
%error falls rapidly with h (proportional to h^2 is expected). For trap,
% The one point where error increases can likely be explained by a fortunate
%cancelling of errors in the n=10 case (ie. some trapz overestimate and
%some underestimate, but errors combine to be better than the n=20 case)
%the GL and CC methods converge much faster thanks to superior placement of
%evaluation points (effectiely).


%b) Analytical Value = 0
function_b = @(x) sin(2*pi*x).*cos(4*pi*x);
error2_trap = zeros(1,length(n));
error2_cc = zeros(1,length(n));
error2_GL = zeros(1,length(n));
for i = 1:length(n)
    xk = linspace(0,1,n(i)+1);
    cheb = cos(  pi*([n(i):-1:0]/n(i))  );
    integral_trap =  Trapezium(function_b, xk);
    error2_trap(i) = abs(0 - integral_trap);
    integral_cc =  CC(function_b, cheb,0,1);     
    error2_cc(i) = abs(0 - integral_cc);
    integral_GL =  GL(function_b, xk,0,1);
    error2_GL(i) = abs(0 - integral_GL);
end
figure
semilogy(n,error2_trap,'DisplayName','Trapezius')
hold on
semilogy(n,error2_cc,'DisplayName','CC')
semilogy(n,error2_GL,'DisplayName','GL')
title("Plot of Integration error for Y=sin(2*pi*x)cos(4*pi*x)")
xlabel("Order (n)")
ylabel("Error (|diff. from analytical|)")
legend show

%c) Analytical Value = 7.5
G=@(x) (x+1).*(x<1)+(3-x).*(1<=x).*(x<=3)+2*(x>3);
error3_trap = zeros(1,length(n));
error3_cc = zeros(1,length(n));
error3_GL = zeros(1,length(n));
for i = 1:length(n)
    xk = linspace(0,5,n(i)+1);
    cheb = cos(  pi*([n(i):-1:0]/n(i))  );
    integral_c =  Trapezium(G, xk);
    error3_trap(i) = abs(7.5 - integral_c);
    integral_c =  CC(G, cheb,0,5);      
    error3_cc(i) = abs(7.5 - integral_c);
    integral_GL =  GL(G, xk,0,5);
    error3_GL(i) = abs(7.5 - integral_GL);
end
figure
semilogy(n,error3_trap,'DisplayName','Trapezius')
hold on
semilogy(n,error3_cc,'DisplayName','CC')
semilogy(n,error3_GL,'DisplayName','GL')
title("Plot of Integration error for Function C")
xlabel("Order (n)")
ylabel("Error (|diff. from analytical|)")
legend show

%d) Analytical Value = 0.4
function_d = @(x) x.^(3/2);
error4_trap = zeros(1,length(n));
error_cc = zeros(1,length(n));
error4_GL = zeros(1,length(n));
for i = 1:length(n)
    xk = linspace(0,1,n(i)+1);
    cheb = cos(  pi*([n(i):-1:0]/n(i))  );
    integral_d =  Trapezium(function_d, xk);
    error4_trap(i) = abs(0.4 - integral_d);
    integral_cc =  CC(function_d, cheb,0,1);    
    error_cc(i) = abs(0.4 - integral_cc);
    integral_GL =  GL(function_d, xk,0,1);
    error4_GL(i) = abs(0.4 - integral_GL);
end
figure
semilogy(n,error3_trap,'DisplayName','Trapezius')
hold on
semilogy(n,error_cc,'DisplayName','CC')
semilogy(n,error4_GL,'DisplayName','GL')
title("Plot of Integration error for Function D")
xlabel("Order (n)")
ylabel("Error (|diff. from analytical|)")
legend show

%Broadly, GL and CC converge much faster than the trapezoidal method.
%c and b are the outliers here. It makes sense that trapezoidal would
%converge better for c as the function G is a discont. piecewise 
% combination of linear functions (very condusive to trapezoidal 
%integration). For function b, the integral evaluates to zero, and is 
% limited by matlab precision (all integrals evaluate in the order of
% 10e-17)
%**That being said, I do believe some mistake in the GL code is causing it
%to converge slightly too slowly

%%
%Note that in problem 1, three functions were used to approximate the
%integrals. First, Trapezium sums over trapezoidal areas using the function
%values at nodes as shown:
type Trapezium.m

%%
%The Clenshaw-Curtis function uses a separate polynomial basis to evaluate
%the integral, based on chebyshev points. Note that the interval needed to
%be rescaled here (with xk -> sx) to evaluate the polynomials, then the 
%integral needed to be scaled back at the end
type CC.m

%%
%Finally, the Gauss-Legendre quadrature solves for informative points, x,
%which provide a strong approximate of the integral when combined with
%respective weights. The integral is calculated as the sum of the function
%evaluated at each of these informative x points, multiplied by the
%coresponding weight.
type GL.m
%% Problem 3
%note: here these methods have been used to find one root of the function,
%relativly simple changes could be implemented to recursively 
%find all roots on the interval, however, this would blur the 
% comparison between root-finding methods 
%(particularly in the newton-raphson case)
fx = @(x) sin(x) + sin(x.^2);
fx_deriv = @(x) cos(x) + 2*x.*cos(x.^2);

%Bisect - built in ability to find ALL "reasonably-spaced" roots
[roots, niter] = bisect(0,3, fx,0.000001,100,0); %20 iterations @0.000001tol

%Newton-Raphson
[root, niter] = Newton(1, fx,fx_deriv,0.000001); %4 iterations @0.000001tol

%Regula-Falsi
[root, niter] = RF(0,3, fx,0.000001); %0 iterations(lucky start)

%illinois
[root, niter] = illinois(0.8,3, fx,0.000001);  %same start as RF

%note that illinois may both incidentally land on a root beyond the
%interval bound for certain guesses (while bisect will always stay within
%bounds). Newton is just pure unpredictable (i.e. there is not even a
%semblence of interval bounds). Subsequent tests do confirm, however, that
%NR, RF, and Illinois do converge faster than Bisect. notably,
%NR converges the fastest, but also runs the risk of divergent behaviour.

%%
%Here, the RF, Illinois, and Bisect root-finding algorithms are
%predominantly the same, differing only in the method with which c is
%defined. For bisect, it is a simple average of a an b at each interval:
type bisect.m

%%
%for RF, c is defined as the root of of a line connecting a and b at
%each iteration:
type RF.m

%%
%for Illinois, c is the same as in RF, except that it "accelerates" the
%line whenever the algo moves in the same direction twice:
type illinois.m
%% Problem 4
%Using Newton iteration to find the fractal pattern associated with a 
%complex function
fz = @(z) z^3+1;
fz_deriv = @(z) 3*z^2;
x = linspace(-2,2,1000);
y = linspace(-2,2,1000);
roots = zeros(length(x),length(y));
%z0s = zeros(length(x),length(y));
colors = zeros(length(x),length(y));
for j = 1:length(x)
    a = x(j);
    for k = 1:length(y)
        b = y(k);
        root = NewtonComplex(complex(a,b), fz,fz_deriv,0.001);
        roots(j,k) = root;
        %z0s(j,k) = complex(a,b);
    end
end
roots = round(roots,2);
uniqueroots = unique(roots);
for colornum = 1:length(uniqueroots)
    colors = colors + (roots==uniqueroots(colornum))*colornum;
end
figure
colormap lines
image(x,y,colors)
xlabel("Re")
ylabel("Im")
title("Newton Fractal Plot for f(z)=z^3+1")

%Here, a square grid of complex points is initialized, with each point in
%the grid being passed into the NR algo as a starting guess. The
%convergence point corresponding to each starting guess can take the
%form of one of only 3 distinct roots in this case. After the convergence
%point from each guess is determined, the matrix of starting guesses is
%colored in accordance with which roots different elements converged to.
%A fractal pattern emerges (it is noted that the resultant figure may be
%mirrored somewhat depending on the order in which the complex start-guess 
%grid is defined

%% Part 4b: Test function
fz = @(z) z^(exp(1)) + (0.00025)*sin(5*log(z));
fz_deriv = @(z) exp(1)*z^(exp(1)-1) + 5*(0.00025/z)*cos(5*log(z));
x = linspace(-0.5,0.5,1000);
y = linspace(-0.5,0.5,1000);
roots = zeros(length(x),length(y));
z0s = zeros(length(x),length(y));
colors = zeros(length(x),length(y));
for j = 1:length(x)
    a = x(j);
    for k = 1:length(y)
        b = y(k);
        root = NewtonComplex(complex(a,b), fz,fz_deriv,0.0001);
        roots(j,k) = root;
        z0s(j,k) = complex(a,b);
    end
end
roots = round(roots,2);
uniqueroots = unique(roots);
for colornum = 1:length(uniqueroots)
    colors = colors + (roots==uniqueroots(colornum))*colornum;
end
figure
colormap lines
image(x,y,colors)
xlabel("Re")
ylabel("Im")
title("Newton Fractal Plot for f(z)=z^e+0.00025*sin(5*log(z))")

%an interesting insight is that small coefficients on highly nonlinear 
%terms aid in reducing computation time and resolution as large,
%exponentially growing constants will dwarf the scale of the interval
%(losing accuracy based on matlabs FLOP limitations). Moreover, I 
% hypothesize that it also helps because it allows
%matlab to eventually truncate off the non-linear term as the coefficient
%approaches zero with subsequent derivatives.



