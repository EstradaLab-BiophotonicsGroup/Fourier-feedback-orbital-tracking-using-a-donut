# -*- coding: utf-8 -*-
"""
Created on Mon May 18 15:20:28 2026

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


def Iorb_gauss(A,theta,r,phi,I0,w0):
    return(I0*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

def Iorb_donut(A,theta,r,phi,I0,w0):
    return(I0*2*np.e*(A**2+r**2-2*A*r*np.cos(theta-phi))/(w0**2)*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

I0 = 1000
w0 = 300
B = 0

A = 150
N = 64 
theta = np.linspace(0, 2*np.pi,N)

r = 50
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

    
A_plot = np.array([100,150,200,250,300])  
   
    
I0 = 1
w0 = 300
N_phot_target = 500 # Total collected photons
SBR = 10 # Signal to background ratio, defined as SBR=N_phot_target/(N*B)

A = 100 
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


np.random.seed(123)

n = 100

loc_r_mean = np.zeros(n)
loc_r_bias = np.zeros(n)
loc_r_std = np.zeros(n)
loc_r_RMSE = np.zeros(n)


M = 1000 # Monte carlo repetitions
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
        Nfot_r = np.zeros(n)
    
        rplot = np.linspace(0.1,A_plot[j],n)
        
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
        
        
        for i in range(len(rplot)):    
            x = theta
            
            y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0) #signal with I0=1
            scale = N_phot_target / np.sum(y_base)
            y = scale * y_base  # reescalated signal with N_fot_target
            N_fot = np.sum(y)
    
            #Background B from SBR = scale / B
            B = N_phot_target / (N * SBR)
            
            loc_r_array = np.zeros(M) 
            loc_phi_array = np.zeros(M) 
            
            for m in range(M):     # monte carlo
                y_noise = np.random.poisson(y)  + np.random.poisson(B, size=64)  
                mod, loc_phi = Modulation(x,y_noise) 
                loc_r_array[m] = lookup_r(mod) 
                loc_phi_array[m] = loc_phi
                
            loc_r_mean[i] = np.mean(loc_r_array)   # mean
            loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])   # bias = abs(mean - simulated value)
            loc_r_std[i] = np.std(loc_r_array)    # standar deviation
            loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2)  # root mean squared error
            Nfot_r[i] = N_fot
        
        data.append((rplot, loc_r_RMSE))
        plt.plot(rplot,loc_r_RMSE, label= f'A = {A_plot[j]} nm')   
          
        plt.legend()
        plt.xlabel('r (nm)', fontsize=14)
        plt.ylabel('Error (nm)', fontsize=14)
        
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        
        lim1 = 0
        lim2 = 50
        plt.ylim(lim1,lim2)
        
        plt.xlim(-10,310)
        
        
plt.tight_layout()    
plt.grid()  
plt.savefig("Fig_5a.png", dpi=300)
plt.show()

with open("Fig_5a_data.txt", "w") as f:
    f.write("\t".join([f"r_A{A}\tRMSE_A{A}" for A in A_plot]) + "\n")

    for i in range(n):
        row = []
        for r, rmse in data:
            row += [f"{r[i]:.6f}", f"{rmse[i]:.8f}"]
        f.write("\t".join(row) + "\n")


#%%

#### DONUT ####

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0)         
    
    
A_plot = np.array([25,50,100,150])
    
    
I0 = 1
w0 = 300
N_phot_target = 500  # Total collected photons
SBR = 10 # Signal to background ratio, defined as SBR=N_phot_target/(N*B)


A = 100 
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


np.random.seed(123)


n = 100

loc_r_mean = np.zeros(n)
loc_r_bias = np.zeros(n)
loc_r_std = np.zeros(n)
loc_r_RMSE = np.zeros(n)


M = 1000 # Monte carlo repetitions
data = []


plt.figure(figsize=(4,4), dpi=300)

for j in range(len(A_plot)):
    
    loc_r_mean = np.zeros(n)
    loc_r_bias = np.zeros(n)
    loc_r_std = np.zeros(n)
    loc_r_RMSE = np.zeros(n)
    Nfot_r = np.zeros(n)

    rplot = np.linspace(0.1,A_plot[j],n)
    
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
    
    for i in range(len(rplot)):   
        x = theta
        
        y_base = Iorb(A_plot[j],theta,rplot[i],phi,1,w0) # signal with I0=1
        scale = N_phot_target / np.sum(y_base)
        y = scale * y_base  # reescalated signal with N_fot_target
        N_fot = np.sum(y)

        # Background B from SBR = scale / B
        B = N_phot_target / (N * SBR)
        
        loc_r_array = np.zeros(M) 
        loc_phi_array = np.zeros(M) 
        
        for m in range(M):     # monte carlo
            y_noise = np.random.poisson(y)  + np.random.poisson(B)  #genero una traza con ruido poissoneano con mu = sigma = y
            mod, loc_phi = Modulation(x,y_noise) #calculo la modulacion
            loc_r_array[m] = lookup_r(mod) #localizo a partir de la LUT 
            loc_phi_array[m] = loc_phi
            
        loc_r_mean[i] = np.mean(loc_r_array)   # mean
        loc_r_bias[i] = np.abs(loc_r_mean[i] - rplot[i])   # bias =  = abs(mean - simulated value)
        loc_r_std[i] = np.std(loc_r_array)    # standar deviation
        loc_r_RMSE[i] = np.sqrt(loc_r_bias[i]**2 + loc_r_std[i]**2)  # root mean squared error 
        Nfot_r[i] = N_fot
    
    data.append((rplot, loc_r_RMSE))
    plt.plot(rplot,loc_r_RMSE, label= f'A = {A_plot[j]} nm')   
  
    plt.legend()
    plt.xlabel('r (nm)', fontsize=14)
    plt.ylabel('Error (nm)', fontsize=14)

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    lim1 = 0
    lim2 = 50
    plt.ylim(lim1,lim2)   
    
    plt.xlim(-10,310)
    
plt.tight_layout()
plt.grid()
plt.savefig("Fig_5b.png", dpi=300)
plt.show()

with open("Fig_5b_data.txt", "w") as f:
    f.write("\t".join([f"r_A{A}\tRMSE_A{A}" for A in A_plot]) + "\n")

    for i in range(n):
        row = []
        for r, rmse in data:
            row += [f"{r[i]:.6f}", f"{rmse[i]:.8f}"]
        f.write("\t".join(row) + "\n")

