function integralvalue = GL(func,xk,a,b)
%Uses GL quadrature to integrate given an function, 
%evaluation points, and interval
%*scale function arg
gamma = zeros(1,length(xk)-1);
for n = 1:(length(xk)-1)
    gamma_k = (1/2)*1/(sqrt(1-1/(2*n)^2));
    gamma(n)= gamma_k;
end
T = diag(gamma,-1) + diag(gamma,1);
[V,D] = eig(T);
P0 = 1/sqrt(2);
weights = zeros(1,length(xk));
for k = 1:length(D)
    vk = V(:,k)/norm(V(:,k));
    weights(k) = (vk(1)^2)/(P0^2);
end
xvals = diag(D);
sum = 0;
sx = .5*(b-a)*xvals +(b+a)/2; %scaling x to interval
funcvals = func(sx);
%Calculate integral
for i = 1:length(xk)
    sum = sum + funcvals(i)*weights(i);
end
integralvalue = .5*(b-a)*sum;
