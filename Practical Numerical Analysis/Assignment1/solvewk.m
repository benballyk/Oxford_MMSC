function wk = solvewk(grid)
    wk = zeros(1,length(grid));
    for i = [1:length(grid)]
        denom = 1;
        for j = [1:length(grid)]
            if j~=i
                denom = denom * (grid(i) - grid(j));
            end
            
        end
    wk(i) = 1/denom;
    end
end

