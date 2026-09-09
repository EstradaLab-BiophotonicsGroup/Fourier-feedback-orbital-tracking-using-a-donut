# -*- coding: utf-8 -*-
"""
Created on Mon May 18 16:55:29 2026

@author: ckettmayer
"""

import os
path = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.append(path)
os.chdir(path)

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft
from tqdm import tqdm


def Iorb_gauss(A,theta,r,phi,I0,w0):
    return(I0*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

def Iorb_donut(A,theta,r,phi,I0,w0):
    return(I0*2*np.e*(A**2+r**2-2*A*r*np.cos(theta-phi))/(w0**2)*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

w0 = 300
N = 64 
theta = np.linspace(0, 2*np.pi,N)
phi = np.pi * 1/2

    

def Modulation(x,y): 
    fft_values = fft(y)
    a0 = 2 * fft_values[0].real / len(x)
    a1 = 2 * fft_values[1].real / len(x)
    b1 = - 2 * fft_values[1].imag / len(x)
    
    A0 = (a0/2)
    A1 = (a1**2+b1**2)**(1/2)
    # F1 = np.mod(np.arctan2(b1, a1), 2 * np.pi)
    
    Mod = A1 / A0
    
    phi1 = np.arctan2(b1, a1)          
    phi1 = np.mod(phi1, 2*np.pi)       

    return Mod, phi1




#%%

#### GAUSS ####

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_gauss(A,theta,r,phi,I0,w0)          
  
    
area = 1   # Total area for spatial average   
A_plot = np.array([100,150,200,250,300])  
    
I0 = 1
N_phot_target = 500  # Total collected photons
w0 = 300
SBR = 10 


N = 64 
theta = np.linspace(0, 2*np.pi,N)
phi = np.pi * 1/2



# Look up table for modulation
def lookup_r(mod,A,phi,I0,w0,L):
     
    r_LUT = np.linspace(0.1,L,1000)
    
    mod_LUT = np.zeros(len(r_LUT))
    
    for i in range(len(r_LUT)):
        x = theta
        y = Iorb(A,theta,r_LUT[i],phi,I0,w0) 
        mod_LUT[i], _ = Modulation(x,y)

    idx = np.argmin(np.abs(mod_LUT - mod))
    return r_LUT[idx]


n = 100
loc_r_mean = np.zeros(n)
loc_r_bias = np.zeros(n)
loc_r_std = np.zeros(n)
loc_r_RMSE = np.zeros(n)
 
M = 1000 # Monte carlo repetitions
np.random.seed(123)
data = []

from cycler import cycler 
default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
new_colors = default_colors[2:] + default_colors[:2]

with plt.rc_context({
    'axes.prop_cycle': cycler(color=new_colors)
}):
            
    
    plt.figure(figsize=(4,4), dpi=300)
    
    for j in range(len(A_plot)):
        
        loc_r_mean = np.zeros(n)
        loc_r_bias = np.zeros(n)
        loc_r_std = np.zeros(n)
        loc_r_RMSE = np.zeros(n)
            
        nphotplot = np.logspace(np.log10(10), np.log10(10000), 10)
        rplot = np.linspace(0.1,A_plot[j],n)
        
        
        r_LUT = np.linspace(0.1,A_plot[j],1000)
        
        mod_LUT = np.zeros(len(r_LUT))
        
        for i in range(len(r_LUT)):
            x = theta
            y = Iorb(A_plot[j],theta,r_LUT[i],phi,I0,w0) 
            mod_LUT[i], _ = Modulation(x,y)
        
        def lookup_r(mod):
            idx = np.argmin(np.abs(mod_LUT - mod))
            return r_LUT[idx]
    
    
        loc_r_RMSE_promedio = np.zeros(len(nphotplot))
        
        for k in tqdm(range(len(nphotplot))):
            
            N_phot_target = nphotplot[k]
            
            for i in range(len(rplot)):   
                x = theta
                
                y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0) 
            
                loc_r_array = np.zeros(M) 
                loc_phi_array = np.zeros(M) 
                
                for m in range(M):    

                    scale = N_phot_target / np.sum(y_base)
                    y_noise_scale = np.random.poisson(scale * y_base)  
                    N_fot_señal = np.sum(y_noise_scale)
                    
                    B = N_phot_target / (N * SBR)
                    y_bg = np.random.poisson(B, size=64)
                    N_fot_bg = np.sum(y_bg)
                    
                    y_total = y_noise_scale + y_bg  
                    
                                       
                    mod, loc_phi = Modulation(x,y_total) 
                    loc_r_array[m] = lookup_r(mod) 
                    loc_phi_array[m] = loc_phi
                    
                loc_r_mean[i] = np.mean(loc_r_array)  
                loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])  
                loc_r_std[i] = np.std(loc_r_array)    
                loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2) 
    
            loc_r_RMSE_promedio[k] = np.mean(loc_r_RMSE[0:np.int64(area*len(rplot))])
            
        
        plt.plot(
            nphotplot,
            loc_r_RMSE_promedio,
            'o-',
            label=f'A = {A_plot[j]} nm',
            markersize=6,
            # markerfacecolor='white',
            markeredgewidth=3)
        data.append((nphotplot, loc_r_RMSE_promedio))
        
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Number of photons', fontsize=14)
        plt.ylabel('Averaged error (nm)', fontsize=14)
        plt.ylim(1, 200)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend()
    
    plt.grid()
    plt.tight_layout()
    plt.savefig("Fig_5e.png", dpi=300)
    plt.show()
    
with open("Fig_5e_data.txt", "w") as f:
    f.write("\t".join(
        [f"Nphot_A{A}\tError_A{A}" for A in A_plot]
    ) + "\n")

    for i in range(len(nphotplot)):
        row = []
        for Nphot, error in data:
            row += [f"{Nphot[i]:.6f}", f"{error[i]:.8f}"]
        f.write("\t".join(row) + "\n")
    



#%%


### DONUT ####

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0)            
 
  
area = 1   # total area for spatial average  
A_plot = np.array([25,50,100,150])
    
    
I0 = 1
N_phot_target = 500  # Total collected photons
w0 = 300
SBR = 10 

N = 64 
theta = np.linspace(0, 2*np.pi,N)
phi = np.pi * 1/2


# Look up table for modulation
def lookup_r(mod,A,phi,I0,w0,L):
     
    r_LUT = np.linspace(0.1,L,1000)
    
    mod_LUT = np.zeros(len(r_LUT))
    
    for i in range(len(r_LUT)):
        x = theta
        y = Iorb(A,theta,r_LUT[i],phi,I0,w0) 
        mod_LUT[i], _ = Modulation(x,y)

    idx = np.argmin(np.abs(mod_LUT - mod))
    return r_LUT[idx]

n = 100
loc_r_mean = np.zeros(n)
loc_r_bias = np.zeros(n)
loc_r_std = np.zeros(n)
loc_r_RMSE = np.zeros(n)

M = 1000 # Monte Carlo repetitions
np.random.seed(123)
data = []

plt.figure(figsize=(4,4), dpi=300)

for j in range(len(A_plot)):
    
    loc_r_mean = np.zeros(n)
    loc_r_bias = np.zeros(n)
    loc_r_std = np.zeros(n)
    loc_r_RMSE = np.zeros(n)

    nphotplot = np.logspace(np.log10(10), np.log10(10000), 10)
    rplot = np.linspace(0.1,A_plot[j],n)
    
    r_LUT = np.linspace(0.1,A_plot[j],1000)
    
    mod_LUT = np.zeros(len(r_LUT))
    
    for i in range(len(r_LUT)):
        x = theta
        y = Iorb(A_plot[j],theta,r_LUT[i],phi,I0,w0) 
        mod_LUT[i], _ = Modulation(x,y)
    
    def lookup_r(mod):
        idx = np.argmin(np.abs(mod_LUT - mod))
        return r_LUT[idx]


    loc_r_RMSE_promedio = np.zeros(len(nphotplot))
    
    for k in tqdm(range(len(nphotplot))):
        
        N_phot_target = nphotplot[k]
        
        for i in range(len(rplot)):    
            x = theta
            
            y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0) 
        
            loc_r_array = np.zeros(M) 
            loc_phi_array = np.zeros(M) 
            
            for m in range(M):    
                scale = N_phot_target / np.sum(y_base)
                y_noise_scale = np.random.poisson(scale * y_base)  
                N_fot_señal = np.sum(y_noise_scale)
                
                B = N_phot_target / (N * SBR)
                y_bg = np.random.poisson(B, size=64)
                N_fot_bg = np.sum(y_bg)
                
                y_total = y_noise_scale + y_bg  
                
                mod, loc_phi = Modulation(x,y_total) 
                loc_r_array[m] = lookup_r(mod) 
                loc_phi_array[m] = loc_phi
                
            loc_r_mean[i] = np.mean(loc_r_array)   
            loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])   
            loc_r_std[i] = np.std(loc_r_array)    
            loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2)  

        loc_r_RMSE_promedio[k] = np.mean(loc_r_RMSE[0:np.int64(area*len(rplot))])

    plt.plot(
        nphotplot,
        loc_r_RMSE_promedio,
        'o-',
        label=f'A = {A_plot[j]} nm',
        markersize=6,
        markerfacecolor='white',
        markeredgewidth=3)
    data.append((nphotplot, loc_r_RMSE_promedio))
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Number of photons', fontsize=14)
    plt.ylabel('Averaged error (nm)', fontsize=14)
    plt.ylim(1, 200)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend()


plt.grid()
plt.tight_layout()
plt.savefig("Fig_5f.png", dpi=300)
plt.show()


with open("Fig_5f_data.txt", "w") as f:
    f.write("\t".join(
        [f"Nphot_A{A}\tError_A{A}" for A in A_plot]
    ) + "\n")

    for i in range(len(nphotplot)):
        row = []
        for Nphot, error in data:
            row += [f"{Nphot[i]:.6f}", f"{error[i]:.8f}"]
        f.write("\t".join(row) + "\n")
        
        
