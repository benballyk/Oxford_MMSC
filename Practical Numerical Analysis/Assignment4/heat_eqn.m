function u_grid = heat_eqn(x_points,t_points, u_x_0, u_a_t, u_b_t, theta)
%numerically solves the 1d heat equation on the given x-t grid with the
%given innitial condition and boundary conditions. The desired theta
%method is specified using the theta term in [0,1]
%dt = t_points(2) - t_points(1);
%dx = x_points(2) - x_points(1);
%mu = dt/(dx^2);
mu = 0.5;

%Innitializing U and relevant matrices.
u_grid = zeros(length(x_points),length(t_points));
A =  toeplitz([-2,1,zeros(1,(length(x_points)-3)),1]);
A(1,:) = 0; A(end,:) = 0;
eye_prime = eye(length(x_points));
eye_prime(1,1) = 0; eye_prime(end,end) = 0;

%Initializing (discretizing) BCs
u_grid(:,1) = u_x_0(x_points);
g = [u_a_t(t_points); zeros(length(x_points)-2, length(t_points));u_b_t(t_points)];

%Defining evolution matrices
B = (eye(length(x_points)) - mu*theta.*A);
C = (eye_prime + mu*(1-theta).*A);

%Time-Evolving U
for m = 1:(length(t_points)-1)
    RHS = C*u_grid(:,m) + g(:,m+1);
    u_grid(:,m+1) = B \ RHS;
end
end 



