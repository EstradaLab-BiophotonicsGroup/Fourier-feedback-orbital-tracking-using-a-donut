# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 14:29:42 2026

@author: ckettmayer
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.fft import fft


def Iorb_gauss(A,theta,r,phi,I0,w0):
    return(I0*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

def Iorb_donut(A,theta,r,phi,I0,w0):
    return(I0*2*np.e*(A**2+r**2-2*A*r*np.cos(theta-phi))/(w0**2)*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

I0 = 1
w0 = 300    #nm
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


#Approximations

def aprox_gauss_1ordenbessel(A,w0,r):
    mod = 4 * A * r / w0**2
    return mod 

def aprox_donut_1ordenbessel(A,w0,r):
    mod = (2 * A * r * (w0**2 - 2 * (A**2 + r**2))) / (-4 * A**2 * r**2 + w0**2 * (A**2 + r**2))
    return mod 

def aprox_donut_1ordentaylor(A,w0,r):
    mod = (2/A-(4 * A)/w0**2) * r
    return mod 



cmap_rango = np.array([25,50,100,150,200,250,300])
cmap = mpl.colormaps['viridis']
colors = [cmap(i / (len(cmap_rango)-1)) for i in range(len(cmap_rango))]



#%%

##### GAUSS #####
def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_gauss(A,theta,r,phi,I0,w0)         


Aplot = np.array([50,100,150,200,250,300])

data_mod_g = []


plt.figure(figsize=(5, 4), dpi=300)

for j in range(len(Aplot)):
    rplot = np.arange(0.1,Aplot[j],0.1) 
    mod = np.zeros(len(rplot)) 

    
    for i in range(len(rplot)):
        x = theta
        y = Iorb(Aplot[j],theta,rplot[i],phi,I0,w0) 
        mod[i] = Modulation(x,y)
     
    data_mod_g.append((rplot, mod))
    
    plt.plot(rplot, mod, '.', label=f'A = {int(Aplot[j])} nm', color = colors[j+1])
    plt.plot(rplot, aprox_gauss_1ordenbessel(Aplot[j], w0, rplot), '--', linewidth='1', color='k', zorder=10)



plt.xlim(-10,310)
plt.ylim(0,2)    
plt.xlabel(r'r (nm)', fontsize=14)
plt.ylabel('Modulation', fontsize=14) 
plt.ylim(0,1.8)
plt.grid()
plt.legend()   
plt.xticks(fontsize=12)
plt.yticks(np.arange(0, 1.81, 0.3), fontsize=12)
plt.tight_layout()
plt.savefig("Fig_3a.png", dpi=300)
plt.show()


with open("Fig_3a_data.txt", "w") as f:
    f.write("\t".join(
        [f"r_A{A}\tMod_A{A}" for A in Aplot]
    ) + "\n")

    for i in range(max(len(r) for r, mod in data_mod_g)):
        row = []
        for r, mod in data_mod_g:
            row += [f"{r[i]:.6f}", f"{mod[i]:.8f}"] if i < len(r) else ["", ""]
        f.write("\t".join(row) + "\n")




#%%


##### DONUT #####
def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0)        
   
    
Aplot = np.array([25,50,100,150])

data_mod_d = []

plt.figure(figsize=(5, 4), dpi=300)

for j in range(len(Aplot)):
    rplot = np.arange(0.1,Aplot[j],0.1)
    mod = np.zeros(len(rplot)) 

    
    for i in range(len(rplot)):
        x = theta
        y = Iorb(Aplot[j],theta,rplot[i],phi,I0,w0) 
        mod[i] = Modulation(x,y)
     
    data_mod_d.append((rplot, mod))
    
    plt.plot(rplot, mod, '.', label=f'A = {int(Aplot[j])}', color = colors[j])
    plt.plot(rplot, aprox_donut_1ordenbessel(Aplot[j], w0, rplot), '--', linewidth='1', color='k', zorder=10)


plt.xlim(-10,310)
plt.ylim(0,2)    
plt.xlabel(r'r (nm)', fontsize=14)
plt.ylabel('Modulation', fontsize=14)
plt.ylim(0,1.8)
plt.grid()
plt.legend()   
plt.xticks(fontsize=12)
plt.yticks(np.arange(0, 1.81, 0.3), fontsize=12)
plt.tight_layout()
plt.savefig("Fig_3b.png", dpi=300)
plt.show()


with open("Fig_3b_data.txt", "w") as f:
    f.write("\t".join(
        [f"r_A{A}\tMod_A{A}" for A in Aplot]
    ) + "\n")

    for i in range(max(len(r) for r, mod in data_mod_d)):
        row = []
        for r, mod in data_mod_d:
            row += [f"{r[i]:.6f}", f"{mod[i]:.8f}"] if i < len(r) else ["", ""]
        f.write("\t".join(row) + "\n")




























