# -*- coding: utf-8 -*-
"""
Created on Mon Aug 24 15:41:03 2026

@author: ckettmayer
"""


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.fft import fft
from tqdm import tqdm


def Iorb_gauss(A,theta,r,phi,I0,w0):
    return(I0*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))


def Iorb_donut(A,theta,r,phi,I0,w0):
    return(I0*2*np.e*(A**2+r**2-2*A*r*np.cos(theta-phi))/(w0**2)*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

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
    return Mod


cmap_rango = np.array([10,25,75,125,175,225])
cmap = mpl.colormaps['plasma']
colors = [cmap(i / (len(cmap_rango)-1)) for i in range(len(cmap_rango))]





#%%
#### GAUSS ####
def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_gauss(A,theta,r,phi,I0,w0)     

w0 = 300
I0 = 1000  
B = 50 # Average background, SBR = I0/B

rplot = np.array([10,25,75,125,175,225])

M = 1000 # Monte carlo repetitions

np.random.seed(123)
data = []


fig = plt.figure(figsize=(5,4), dpi=300)

ax = fig.add_subplot(111)

for j in tqdm(range(len(rplot))):
    
    A_inicial = rplot[j] * 100 / 90    
    Aplot = np.arange(A_inicial, 400, 1)
    mod_mean = np.zeros(len(Aplot))    
    mod_std = np.zeros(len(Aplot))   
    mod_array = np.zeros(M) 

    for i in range(len(Aplot)):
        x = theta
        y = Iorb(Aplot[i],theta,rplot[j],phi,I0,w0) 
        
        for m in range(M):
            y_noise = np.random.poisson(y) + np.random.poisson(B, size=N)   # Sumo ruido de la señal y ruido de fondo
            mod_array[m] = Modulation(x,y_noise)
        
        mod_mean[i] = np.mean(mod_array)
        mod_std[i] = np.std(mod_array)
        
    mod_relerr = mod_std / mod_mean   # relative error
    
    data.append((Aplot, mod_relerr*100))
    
    ax.plot(Aplot, mod_relerr*100, '.', color = colors[j], label=f'r = {int(rplot[j])} nm', alpha=0.75)   
    
    ax.set_yscale('log')  
    ax.set_ylim(0.1,100)
    ax.set_xlim(0,410)
    ax.set_xlabel(r'A (nm)', fontsize=14)
    ax.set_ylabel('Relative modulation error (%)', fontsize=14)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)

ax.grid()
ax.legend()
plt.tight_layout()
fig.savefig("Fig_4a.png", dpi=300)



with open("Fig_4a_data.txt", "w") as f:
    f.write("\t".join([f"A_r{r}\tError_r{r}" for r in rplot]) + "\n")

    for i in range(max(len(A) for A, error in data)):
        row = []
        for A, error in data:
            if i < len(A):
                row += [f"{A[i]:.6f}", f"{error[i]:.8f}"]
            else:
                row += ["", ""]
        f.write("\t".join(row) + "\n")
        

#%%
#### DONUT ####
def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0)    

w0 = 300
I0 = 1000   
B = 50   # Average background, SBR = I0/B
rplot = np.array([10,25,75,125])

M = 1000 # Monte carlo repetitions

np.random.seed(123)
data = []

fig = plt.figure(figsize=(5, 4), dpi=300)

ax = fig.add_subplot(111)

for j in tqdm(range(len(rplot))):
    
    A_inicial = rplot[j] * 100 / 90
        
    Aplot = np.arange(A_inicial, 250, 0.5)
    mod_mean = np.zeros(len(Aplot))    
    mod_std = np.zeros(len(Aplot))   

    mod_array = np.zeros(M) 

    for i in range(len(Aplot)):
        x = theta
        y = Iorb(Aplot[i],theta,rplot[j],phi,I0,w0) 
        
        for m in range(M):
            y_noise = np.random.poisson(y)  + np.random.poisson(B, size=N) 
            mod_array[m] = Modulation(x,y_noise)
        
        mod_mean[i] = np.mean(mod_array)
        mod_std[i] = np.std(mod_array)
        
    mod_relerr = mod_std / mod_mean   # relative error
    
    data.append((Aplot, mod_relerr*100))

    ax.plot(Aplot, mod_relerr*100, '.', color = colors[j], label=f'r = {int(rplot[j])} nm', alpha=0.75)   
    
    ax.set_yscale('log') 
    ax.set_ylim(0.1,100)
    ax.set_xlim(0,260)
    ax.set_xlabel(r'A (nm)', fontsize=14)
    ax.set_ylabel('Relative modulation error (%)', fontsize=14)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)


ax.grid()
ax.legend()
plt.tight_layout()
fig.savefig("Fig_4b.png", dpi=300)



with open("Fig_4b_data.txt", "w") as f:
    f.write("\t".join([f"A_r{r}\tError_r{r}" for r in rplot]) + "\n")

    for i in range(max(len(A) for A, error in data)):
        row = []
        for A, error in data:
            if i < len(A):
                row += [f"{A[i]:.6f}", f"{error[i]:.8f}"]
            else:
                row += ["", ""]
        f.write("\t".join(row) + "\n")
