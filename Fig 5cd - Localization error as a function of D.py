# -*- coding: utf-8 -*-
"""
Created on Thu Jun  4 15:17:48 2026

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
    
    phi1 = np.arctan2(b1, a1)          # fase del primer orden
    phi1 = np.mod(phi1, 2*np.pi)       # entre [0, 2π)

    return Mod, phi1



#%%%

#### GAUSS ####


def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_gauss(A,theta,r,phi,I0,w0)  

A_plot = np.array([100,150,200,250,300])      
T = 300e-6 # cycle time (s)

D = np.logspace(-3, 2, 11)  # Diffusion coefficient (um^2/s) 
d = (2 * np.sqrt(D * T))*1000   # distance in 1 cycle (nm)    
I0 = 1
N_phot_target = 500 # Total collected photons

w0 = 300
SBR = 10 # Signal to background ratio

A = 100 
theta = np.linspace(0, 2*np.pi,N)
phi = np.pi * 1/2


n = 100

M = 1000  # Monte carlo repetitions
np.random.seed(123)
data = []

from cycler import cycler 
default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
new_colors = default_colors[2:] + default_colors[:2]

with plt.rc_context({
    'axes.prop_cycle': cycler(color=new_colors)
}):
       
        
    plt.figure(figsize=(4,4), dpi=300)
      
    for j in tqdm(range(len(A_plot))):  
        
        # Modulation LUT for A
        r_LUT = np.linspace(0.1,A_plot[j],1000)
        
        mod_LUT = np.zeros(len(r_LUT))
        
        for i in range(len(r_LUT)):
            x = theta
            y = Iorb(A_plot[j],theta,r_LUT[i],phi,I0,w0) 
            mod_LUT[i], _ = Modulation(x,y)
        
        def lookup_r(mod):
            idx = np.argmin(np.abs(mod_LUT - mod))
            return r_LUT[idx]
        
    
        d_A = d[ d <= A_plot[j]] 
        D_A = (d_A/1000)**2 /(4 * T)         

        loc_RMSE_spacialmean = np.zeros(len(d_A))
        loc_RMSE_spacialstd = np.zeros(len(d_A))
        
        for k in range(len(d_A)): 
            rplot = np.linspace(0.1,d_A[k],n)             
            loc_r_mean = np.zeros(n)
            loc_r_bias = np.zeros(n)
            loc_r_std = np.zeros(n)
            loc_r_RMSE = np.zeros(n)
            
            for i in range(len(rplot)):   
                x = theta                
                y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0)
                scale = N_phot_target / np.sum(y_base)
                y = scale * y_base 
                N_fot = np.sum(y)        
                B = N_phot_target / (N * SBR)
            
                loc_r_array = np.zeros(M) 
                loc_phi_array = np.zeros(M) 
                
                for m in range(M):     
                    y_noise = np.random.poisson(y)  + np.random.poisson(B, size=64)  
                    mod, loc_phi = Modulation(x,y_noise) 
                    loc_r_array[m] = lookup_r(mod) 
                    loc_phi_array[m] = loc_phi
                    
                loc_r_mean[i] = np.mean(loc_r_array)   
                loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])   
                loc_r_std[i] = np.std(loc_r_array)    
                loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2) 
            
            
            loc_RMSE_spacialmean[k] = np.mean(loc_r_RMSE)    # average error
            loc_RMSE_spacialstd[k] = np.std(loc_r_RMSE)     # average error deviation
            
                
        
        plt.errorbar(
            D_A,
            loc_RMSE_spacialmean,
            loc_RMSE_spacialstd,
            label=f'A={A_plot[j]}nm',
            fmt='o-',
            markersize=6,
            # markerfacecolor='white',
            markeredgewidth=2
        )
        data.append((D_A, loc_RMSE_spacialmean, loc_RMSE_spacialstd))
        plt.legend()
        
    plt.grid()  
    plt.xlabel(r'$D \; (\mu m^2/s)$', fontsize=14)
    plt.xscale('log')
    plt.ylabel('Averaged error (nm)', fontsize=14)
    plt.xlim(0.0009,100)
    plt.ylim(0,32)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()

plt.savefig("Fig_5c.png", dpi=300)

with open("Fig_5c_data.txt", "w") as f:
    f.write("\t".join(
        [f"D_A{A}\tError_A{A}\tStd_A{A}" for A in A_plot]
    ) + "\n")

    for i in range(max(len(D) for D, _, _ in data)):
        row = []
        for D, error, std in data:
            if i < len(D):
                row += [f"{D[i]:.8f}", f"{error[i]:.8f}", f"{std[i]:.8f}"]
            else:
                row += ["", "", ""]
        f.write("\t".join(row) + "\n")


#%%%

#### DONUT ####

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0)  

A_plot = np.array([25,50,100,150])         #donut
T = 300e-6 # cycle time (s)
D = np.logspace(-3, 2, 11)  # Diffusion coefficient (um^2/s) 
d = (2 * np.sqrt(D * T))*1000   # distance in 1 cycle (nm)
     
I0 = 1
N_phot_target = 500  # Total collected photons

w0 = 300
SBR = 10 # Signal to background ratio

A = 100 
theta = np.linspace(0, 2*np.pi,N)
phi = np.pi * 1/2

n = 100

M = 1000 # Monte carlo repetitions
np.random.seed(123)
data = []

plt.figure(figsize=(4,4), dpi=300)


for j in tqdm(range(len(A_plot))):   

    # Modulation LUT for A
    r_LUT = np.linspace(0.1,A_plot[j],1000)
    
    mod_LUT = np.zeros(len(r_LUT))
    
    for i in range(len(r_LUT)):
        x = theta
        y = Iorb(A_plot[j],theta,r_LUT[i],phi,I0,w0) 
        mod_LUT[i], _ = Modulation(x,y)
    
    def lookup_r(mod):
        idx = np.argmin(np.abs(mod_LUT - mod))
        return r_LUT[idx]
    

    d_A = d[ d <= A_plot[j]]
    D_A = (d_A/1000)**2 /(4 * T) 
    
    loc_RMSE_spacialmean = np.zeros(len(d_A))
    loc_RMSE_spacialstd = np.zeros(len(d_A))
       
    
    for k in range(len(d_A)):       
        rplot = np.linspace(0.1,d_A[k],n)         
        loc_r_mean = np.zeros(n)
        loc_r_bias = np.zeros(n)
        loc_r_std = np.zeros(n)
        loc_r_RMSE = np.zeros(n)

    
        for i in range(len(rplot)):    
            x = theta
            y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0) 
            scale = N_phot_target / np.sum(y_base)
            y = scale * y_base  
            N_fot = np.sum(y)
    
            B = N_phot_target / (N * SBR)
        
            loc_r_array = np.zeros(M) 
            loc_phi_array = np.zeros(M) 
            
            for m in range(M):    
                y_noise = np.random.poisson(y)  + np.random.poisson(B, size=64)  
                mod, loc_phi = Modulation(x,y_noise) 
                loc_r_array[m] = lookup_r(mod) 
                loc_phi_array[m] = loc_phi
                
            loc_r_mean[i] = np.mean(loc_r_array)  
            loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])   
            loc_r_std[i] = np.std(loc_r_array)  
            loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2)  
        
        loc_RMSE_spacialmean[k] = np.mean(loc_r_RMSE)    # average error
        loc_RMSE_spacialstd[k] = np.std(loc_r_RMSE)     # average error deviation
        
        

    plt.errorbar(
        D_A,
        loc_RMSE_spacialmean,
        loc_RMSE_spacialstd,
        label=f'A={A_plot[j]}nm',
        fmt='o-',
        markersize=6,
        markerfacecolor='white',
        markeredgewidth=3
    )
    data.append((D_A, loc_RMSE_spacialmean, loc_RMSE_spacialstd))
       
    plt.legend()

plt.grid()   
plt.xlabel(r'$D \; (\mu m^2/s)$', fontsize=14)
plt.xscale('log')
plt.ylabel('Averaged error (nm)', fontsize=14)
plt.xlim(0.0009,100)
plt.ylim(0,32)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.savefig("Fig_5d.png", dpi=300)


with open("Fig_5d_data.txt", "w") as f:
    f.write("\t".join(
        [f"D_A{A}\tError_A{A}\tStd_A{A}" for A in A_plot]
    ) + "\n")

    for i in range(max(len(D) for D, _, _ in data)):
        row = []
        for D, error, std in data:
            if i < len(D):
                row += [f"{D[i]:.8f}", f"{error[i]:.8f}", f"{std[i]:.8f}"]
            else:
                row += ["", "", ""]
        f.write("\t".join(row) + "\n")



















