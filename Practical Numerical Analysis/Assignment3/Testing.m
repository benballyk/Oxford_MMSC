A = [1,0,0;0,5,0;1,5,0];
x = [0,0,1]';
xnew = x;
j=0;
while j<1000
    xnew = A*xnew;
    xnew = xnew / norm(xnew);
    j =  j+1;


end 
xnew

[V,D] = eig(A)