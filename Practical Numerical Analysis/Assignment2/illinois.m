function [root,n_iter] = illinois(a,b,func,tol)
%There is probably a better way to program this
c = (a*func(b)-b*func(a))/(func(b)-func(a));
n_iter= 0;
leftcounter = 0;
rightcounter = 0;
while abs(func(c)) > tol
    righttwice = (rightcounter>=2)*(a*func(b)-b*func(a)/2)/(func(b)-func(a)/2);
    lefttwice = (leftcounter>=2)*(a*func(b)/2-b*func(a))/(func(b)/2-func(a));
    regular = (rightcounter<2 && leftcounter<2)*(a*func(b)-b*func(a))/(func(b)-func(a));
    c = righttwice + regular + lefttwice;
        if func(a)*func(c)<0
            b=c;
            rightcounter = 0;
            leftcounter = leftcounter + 1;
        else
            a=c;
            rightcounter = rightcounter+1;
            leftcounter = 0;
        end
        n_iter = n_iter+1;
end
root = c;
end

