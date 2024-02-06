import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as opt
from scipy.special import jn_zeros, jv
import pandas as pd
from functools import partial

def solution_form(t, K, D, const, num_bess):
    '''Produces the solution to the diffusion problem at an array of times given by 't'. K, D, and const
    are parameters that are constant w.r.t time.'''
    
    #molecule type used to specify alpha coeff.
    alpha_dict = {'Neutral':0.8728,'Cationic':0.8233,'Anionic':0.7742}

    #MANUAL INPUTS
    alpha = alpha_dict['Neutral']       #MANUAL INPUT HERE (type)
    num_bessel = num_bess                   #MANUAL INPUT HERE (number)

    #Innitializing and setting constants in equation
    const_term = (1-alpha + K)/(1+K)
    soln = np.zeros(len(t)) + const_term
    bessel_zeros = jn_zeros(0,num_bessel)

    #Summing over Bessel terms
    for i in range(len(bessel_zeros)):
        lambda_n = D*((bessel_zeros[i])**2)/(25) 
        bessel_term = ((4 * alpha * K)/(1+K))*np.exp(-lambda_n * t) / (bessel_zeros[i])**2
        soln = soln - bessel_term

    soln = soln + const
    return soln

df = pd.read_excel(r"C:\Users\benba\OneDrive\Desktop\Oxford\MMSC\Hilary\Modeling Eye\neutral10kda_norm.xlsx")
df.columns = ['Time (s)', "Intensity"]

time_data = df['Time (s)'].values[1:]
Intensity_data = df['Intensity'].values[1:]
bounds = ([0, 0,-np.inf], [np.inf, np.inf,np.inf])

for j in [1,10,100,1000]:
    solution_form_partial = partial(solution_form, num_bess=j)
    popt, pcov = opt.curve_fit(solution_form_partial, time_data, Intensity_data, bounds=bounds)
    print(popt)
    optimalsoln = solution_form_partial(time_data,*popt)
    plt.plot(time_data,optimalsoln, label = f'{j} Bessel Term(s)')

plt.plot(time_data, Intensity_data, label = 'Experimental Data', lw=0.8)
plt.title("Data fit of Analytical Diffusion Solution To Varying Precision", fontweight='bold')
plt.xlabel("Time (s)")
plt.ylabel("Intensity")
#test= solution_form(time_data,1,1)
#plt.plot(time_data, test)
plt.legend()
plt.show()


