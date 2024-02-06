function integralvalue = CC(func,xk,a,b)
%Note: to transform from [0,1] to [-1,1] we must scale 
%all inputs x to (2x-1). With substitution, new integral is of
% .5*cos(k*theta)sin(theta)dtheta, integrated from 0 to pi = 1/(1-k^2)
sum = 0;
sx =.5*(b-a)*xk +(b+a)/2;
vand = zeros(length(xk));
integ_tk = zeros(1,length(xk));
funcvals = func(sx);
tkx = @(x,k) (cos(k*acos(x)));
for k = 0:(length(xk)-1)
        tk_xk = tkx(xk,k)';
        vand(:,k+1) = tk_xk;
        %integ_tk(k+1) = (mod(k,2)==0)*0 + (mod(k,2)~=0)*(2/(1-k^2));
end
a_coeffs = vand \ funcvals';
%weights = vand \ integ_tk';

i=0;
while i<=(length(xk))
    %term = (-1*(a_coeffs(i)/4) * ((-1)^(i+1)-1)*((1/(i+1))+(1/(i-1))));
    %sum = sum + term;
    sum = sum + 2*a_coeffs(i+1) * ((1 / ((1-i^2))));
    %sum = sum + weights(i)*funcvals(i)
    i = i+2;
end
integralvalue = .5*(b-a)*sum;
end

