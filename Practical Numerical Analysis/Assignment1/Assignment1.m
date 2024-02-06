%% Question 1
%1. Compute the degree n polynomial interpolant to the function f(x) = sin(x) + sin(x
%^2) on the interval [0, 4] with n = 4, 8, 16, 32, 64 using both a monomial and a Lagrange
%basis combined with both equispaced and Chebyshev nodes.

fx = @(x) sin(x) + sin(x.^2);
n = [4,8,16,32,64];

plot_points = linspace(0,4,1000);
ideal_values = fx(plot_points);

%% Equispaced - Monomial

%Here the equispaced grid is used to find coeffients to a polynomial of
%order n=[4,8,16,32,52] that, when evaluated anywhere on the grid,
%perfectly matches the value of f(x) at the same point. Please note here
%that n=52 was used rather than n=64 as suggested. This is because the
%massive differential in the scale of elements within the vandermond matrix
%@n=64 leads to a near-singular system, which was found to introduce severe
%innacuracies into the solution (as limited by MATLAB's ability to store floating 
% point values. The near-zero RCOND value of 1.66e-61 reinforces the notion that
% the matrix is poorly conditioned (near-singular) under n=64
subplot(1,2,1)
fplot(fx,[0,4],'b--')
hold on
condmat = zeros(1,length(n));

for i = [1:length(n)]       %plotted on separate figures due to scale                       

    equispaced = linspace(0,4,n(i)+1);
    fx_points = fx(equispaced)';
    [vand, coeffs] = Vandermonde(equispaced, fx_points);
    interpvalues = horner(plot_points,coeffs);
    subplot(1,2,1)
    plot(plot_points, interpvalues,'DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('X')
    ylabel('Y')
    legend show

    interperror = max(abs(interpvalues-ideal_values));
    subplot(1,2,2)
    hold on
    plot(n(i),interperror,'*','DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    legend show

    condmat(i) = cond(vand);
end

sgtitle(['Monomial Equispaced Interpolants of Various Degrees'])
hold off

figure
plot(n,condmat)
xlabel('Polynomial Degree')
ylabel('Vandermonde Matrix Condition Number')
title("Monomial Equispaced: Vandermonde Cond. Number vs Degree")
%As visible, the L-infinity norm (i.e. interp error) broadly falls as the
%number of grid points (and, by extention, polynomial order) is increased.
%However, the condition number of the vandermonde matrix steeply rises with
%increasing order. By virtue of the horner method, which reduces 
% the computational opportunity for errors to propogate, the proble still
%converges in this case. However, using the standard "polyval", we would
%see divergence in high order cases.
%% 
%Note that the above code uses the functions Vandermonde and Horner as
%shown below. The Vandermonde function creates a vandermonde matrix where
% columns represent increasing powers of the X grid. The function then 
% solves the system of linear equations for the polynomial coefficients:
type Vandermonde.m

%%
%The Horner Function evaluates the polynomial for a given x using the
% horner scheme. The creation
% of this function is absolutely necessary as the condition number of the 
% matrices here is very high, and thus any reduction in number of 
% computations drastically reduces the growth of resolution error,
% particularly in high order terms:
type horner.m

%%  Chebyshev - Monomial
figure
subplot(1,2,1)
fplot(fx,[0,4],'b--')
hold on
condmat = zeros(1,length(n));
for i = [1:length(n)]       %plotted on separate figures due to scale                       

    cheb = 2+2*(cos(  pi*([0:n(i)]/(n(i)))   )) ;    %correcting/scaling range
    fx_points = fx(cheb)';
    [vand, coeffs] = Vandermonde(cheb, fx_points);
    interpvalues = horner(plot_points,coeffs);
    subplot(1,2,1)
    plot(plot_points, interpvalues,'DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('X')
    ylabel('Y')
    hold on
    legend show

    interperror = max(abs(interpvalues-ideal_values));
    subplot(1,2,2)
    hold on
    plot(n(i),interperror,'*','DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    legend show

    condmat(i) = cond(vand);
end
sgtitle(['Monomial Chebyshyv Interpolants of Various Degrees'])


figure
plot(n,condmat)
xlabel('Polynomial Degree')
ylabel('Vandermonde Matrix Condition Number')
title("Monomial Chebyshev: Vandermonde Cond. Number vs Degree")
%Here, the L-infinity norm (i.e. interpolation error) strictly falls as the
%number of grid points (and, by extention, polynomial order) is increased.
%Again, the condition number of the vandermonde matrix steeply rises with
%increasing order. As mentioned above, however, this issue is largely
% mitigated by the use of the horner method (at least for n<=64).

%% Equispaced - Legrange
figure
fplot(fx,[0,4],'b--')
subplot(1,2,1)
hold on
for i = [1:length(n)]       %plotted on separate figures due to scale   
    equispaced2 = linspace(0,4,n(i)+1);
    fx_points = fx(equispaced2);
    interpvalues = zeros(1,length(plot_points));

    for k = 1:length(plot_points)
        wk = solvewk(equispaced2);
        interpvalues(k) = LegrangePoly(wk,fx,fx_points,equispaced2,plot_points(k));
    end
    subplot(1,2,1)
    plot(plot_points,interpvalues,'DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('X')
    ylabel('Y')
    hold on
    legend show

    interperror = max(abs(interpvalues-ideal_values));
    subplot(1,2,2)
    hold on
    plot(n(i),interperror,'*','DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    legend show
end
sgtitle(['Lagrange Equispaced Interpolants of Various Degrees'])

%As shown here, the "Runge phenomenon" is visible on the edges of the plot.
%This "overshoot" is known to occur with high order lagrange
%approzimations on equispaced grids. As expected, the error jumps massivelt
%at n=64 (and would continue to rise for higher n).

%It is noted that to solve the legrange polynomial for a given x, we needed
%to create two additional functions: one to solve for the associated Wk
%parameters, and one to solve for the polynomial using these associated Wk
%values.

%%
%Here wk is determined by looping through grid points and finding the
%product of (xk - xi) for all k~=i. 
type solvewk.m

%%
%Once the wk values are determined, they can then be passed into the
%polynomial function to evaluate the function at a given x
type LegrangePoly.m
%% Chebyshev - Legrange
figure
subplot(1,2,1)
fplot(fx,[0,4],'b--')
hold on
for i = [1:length(n)]       %plotted on separate figures due to scale   
    chebl = 2+2*(cos(  pi*([0:n(i)]/(n(i)))   )) ;
    fx_points = fx(chebl);
    interpvalues = zeros(1,length(plot_points));

    for k = 1:length(plot_points)
        wk = solvewk(chebl);
        interpvalues(k) = LegrangePoly(wk,fx,fx_points,chebl,plot_points(k));
    end
    subplot(1,2,1)
    plot(plot_points,interpvalues,'DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('X')
    ylabel('Y')
    hold on
    legend show

    interperror = max(abs(interpvalues-ideal_values));
    subplot(1,2,2)
    hold on
    plot(n(i),interperror,'*','DisplayName',strcat('n= ',num2str(n(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    legend show
end
sgtitle(['Lagrange Chebyshev Interpolants of Various Degrees'])

%Here the error falls steeply with increasing n, and the runge phenomenon
%is not apparent (as expected with chebyshev nodes considering the
%increased knot density at the edges of the function interval).

%% Question 2
% Here, we will use linear splines to approximate a function. As we
% increase the number of points in the grid (and thus, the resolution of
% the splines), we should find that the splines provide a better
% approximation of the function (as measured by the infinity-norm).
figure
n2 = [8,16,32,64,128];
for i = [1:length(n2)]       %plotted on separate figures due to scale                       

    equispaced = linspace(0,4,n2(i)+1);
    fx_points = fx(equispaced);
    [xdata, ydata] = linsplineset(equispaced,fx,100);

    subplot(1,2,1)
    plot(xdata,ydata,'DisplayName',strcat('n= ',num2str(n2(i))))
    xlabel('X')
    ylabel('Y')
    legend show
    hold on
    finemeshfx = fx(xdata);
    infnorm = max(abs(finemeshfx - ydata));

    subplot(1,2,2)
    plot(n2(i),infnorm,'*','DisplayName',strcat('n= ',num2str(n2(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    hold on
    legend show
  
end
sgtitle("Linear Splines of Various Degrees")
% As shown (and as expected in the hypothesis above), higher order splines
% provide a superior approximation of the function, and a lower l-infinity
% interpolation error. Here, the development of the splines required an
% function to be created that could determine the spline equation on any
% interval. The function is described and shown below.

%%
%The function linsplineset.m generated the set of linear splines that span
%each interval using a simple linear interpolation, then plots a finer mesh
%of points on each of these lines. We note that if needed, this could be
%adapted to solve for the spline output for any given x.
type linsplineset.m

%% Question 3
figure
gx = @(x) abs(x-(1/3));
n3 = [8,16,32,64,128];
for i = [1:length(n3)]       %plotted on separate figures due to scale                       

    equispaced = linspace(0,4,n3(i)+1);
    gx_points = fx(equispaced);
    [xdata, ydata] = linsplineset(equispaced,gx,100);

    subplot(1,2,1)
    plot(xdata,ydata,'DisplayName',strcat('n= ',num2str(n3(i))))
    xlabel('X')
    ylabel('Y')
    legend show
    hold on
    finemeshfx = gx(xdata);
    infnorm = max(abs(finemeshfx - ydata));

    subplot(1,2,2)
    plot(n3(i),infnorm,'*','DisplayName',strcat('n= ',num2str(n3(i))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    hold on
    legend show
  
end
sgtitle("Linear Splines of Various Degrees")
%Explanation: this function can be described as a piecewise combination
%of linear functions. Considering that we are using linear splines to 
%approximate the function, all splines will take on the same value
%everywhere except near 1/3, where the function changes direction. At this
%point, the more proximal the mesh gets to 1/3, the better the approximation will capture 
%the true value of g(x) at this point. In this sense, a poorer mesh may be
%more accurate in this case if 1/3 happens to land exactly in its domain.

%% Question 4
%Natural Cubic Spline
figure
for k = 1:length(n3)
    hx = @(x) sin(pi.*x);
    grid = linspace(0,4,n3(k));        %n+1 points, n intervals
    h = grid(2)-grid(1);
    hx_points = hx(grid)';
    onevec = ones(length(grid),1);
    b1 = diag(-2*onevec,0) + diag(ones(length(grid)-1,1),1) + diag(ones(length(grid)-1,1),-1);
    b = (6/(h^2))*(b1*hx_points);
    
    A = diag(4*onevec,0) + diag(ones(length(grid)-1,1),1) + diag(ones(length(grid)-1,1),-1);
    sigmas = A\b;
    sigma(1) = 0;
    sigma(end) = 0;
    alphas = (hx_points - ((h^2)/6)*sigmas)/h;
    betas = [0; ((hx_points(1:end-1)) - (1/6)*sigmas(1:end-1)*(h^2)) /h];
    
    [xdata, ydata] = CubicSpline(grid,sigmas, alphas,betas,100);
    subplot(1,2,1)
    plot(xdata,ydata,'DisplayName',strcat('n= ',num2str(n3(k))))
    xlabel('X')
    ylabel('Y')
    hold on
    legend show

    finemeshhx = hx(xdata);
    infnorm = max(abs(finemeshhx - ydata));
    subplot(1,2,2)
    plot(n3(k),infnorm,'*','DisplayName',strcat('n= ',num2str(n3(k))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    hold on
    legend show
end
legend show
sgtitle(['Natural Cubic Interpolant of Various Degrees for Y=Sin(pi*x)'])
% We note here that we also implemented a function 'CubicSpline.m' that
% generates the set of 'n' natural cubic splines corresponding to the 'n'
% distinct intervals.
%%
%The function CubicSpline.m solves for the cubic splines by solving for all
%parameters in the natural cubic spline arrangement (i.e. any given spline
%can be determined using 3 sigma parameters, and 2 additional parameters,
%alpha and beta
type CubicSpline.m

%% Question 4.2
%Natural Cubic Spline for sin(x)+sin(x^2)
figure
for k = 1:length(n3)
    hx = @(x) sin(x) + sin(x.^2);
    grid = linspace(0,4,n3(k));        %n+1 points, n intervals
    h = grid(2)-grid(1);
    hx_points = hx(grid)';
    onevec = ones(length(grid),1);
    b1 = diag(-2*onevec,0) + diag(ones(length(grid)-1,1),1) + diag(ones(length(grid)-1,1),-1);
    b = (6/(h^2))*(b1*hx_points);
    
    A = diag(4*onevec,0) + diag(ones(length(grid)-1,1),1) + diag(ones(length(grid)-1,1),-1);
    sigmas = A\b;
    sigma(1) = 0;
    sigma(end) = 0;
    alphas = (hx_points - ((h^2)/6)*sigmas)/h;
    betas = [0; ((hx_points(1:end-1)) - (1/6)*sigmas(1:end-1)*(h^2)) /h];
    
    [xdata, ydata] = CubicSpline(grid,sigmas, alphas,betas,100);
    subplot(1,2,1)
    plot(xdata,ydata,'DisplayName',strcat('n= ',num2str(n3(k))))
    xlabel('X')
    ylabel('Y')
    hold on
    legend show

    finemeshhx = hx(xdata);
    infnorm = max(abs(finemeshhx - ydata));
    subplot(1,2,2)
    plot(n3(k),infnorm,'*','DisplayName',strcat('n= ',num2str(n3(k))))
    xlabel('Polynomial Degree')
    ylabel('Interp. Error')
    hold on
    legend show
end
legend show
sgtitle(['Natural Cubic Interp. of Various Degrees for Y=sin(x)+sin(x^2)'])
% As Expected, we see below that the cubic spline approximation improves
% with increasing order n. The L-infinity norm drops sharply as shown.



