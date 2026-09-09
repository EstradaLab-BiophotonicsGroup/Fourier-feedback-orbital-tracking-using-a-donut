# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 12:00:00 2026

@author: ckettmayer
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from scipy.fft import fft

def Iorb_gauss(A,theta,r,phi,I0,w0):
    return(I0*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))

def Iorb_donut(A,theta,r,phi,I0,w0):
    return(I0*2*np.e*(A**2+r**2-2*A*r*np.cos(theta-phi))/(w0**2)*np.exp(-(2/w0**2)*(A**2+r**2-2*A*r*np.cos(theta-phi))))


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


#Custom colormap white-red for PSF
color_max = 'red'  
color_min = 'white'
cmap_segments = {
    'red': [(0.0, 1.0, 1.0), (1.0, 1.0, 1.0)],  
    'green': [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)],  
    'blue': [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]  
}
custom_cmap = mcolors.LinearSegmentedColormap('custom_colormap', cmap_segments, 256)




#%%

#### GAUSS #### 

# Parameters
I0 = 1
w0 = 300
B = 0
A = 100  
N = 32 
theta = np.linspace(0, 2*np.pi,N)

N_c = 1000 
theta_c = np.linspace(0, 2*np.pi,N_c)

lim = 175
  
#Particle positions
rm = np.array([0,25,50,75,100])
phim = np.array([0, np.pi/2, np.pi, 3*np.pi/2])

r = 100
phi = 1 * np.pi/2

values = np.linspace(0, 0.8, len(rm))
c = cm.plasma(values)

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_gauss(A,theta,r,phi,I0,w0)  
beam = 'Gauss'


# SCANNING PLOT
fig = plt.figure(figsize=(3,3), dpi=300)

# Polar plot
ax1 = fig.add_subplot(projection='polar')
# plt.subplots_adjust(top=0.8, left=0.05, hspace=0.9)

#Create a polar mesh for PSF plot
xplot = np.linspace(-3*max(rm),3*max(rm),150)
yplot = np.linspace(-3*max(rm),3*max(rm),200)
X, Y = np.meshgrid(xplot, yplot)
#Convert to polar coordinates
R, Phi = np.sqrt(X**2 + Y**2), np.arctan2(Y, X)


ax1.scatter(Phi, R, c=Iorb(R, Phi, A, phi, I0, w0), marker='o', s=5, cmap = custom_cmap.reversed(), zorder=1)  #psf
ax1.scatter(theta[0:-1], theta[0:-1]*0+A, color='k', edgecolors='k', marker='o', s=50, alpha=0.3, zorder=2)       #orbit

for i in range(len(rm)):
    ax1.scatter(phi,rm[i], color=c[i], marker='*', s=150, edgecolors='k',  linewidths=0.5, zorder=3)           #particle - multiple r
ax1.set_ylim(0, lim)
ax1.set_xticks(np.deg2rad([0, 90, 180, 270]))
ax1.set_yticks(np.arange(50, 105, 50))
ax1.grid(color='black',linestyle='-', linewidth=0.5)
ax1.tick_params( axis='both',labelsize=12)
fig.tight_layout()
fig.savefig("Fig_2b.png", dpi=300)


# INTENSITY(THETA) PLOT
fig = plt.figure(figsize=(4,3), dpi=300)
ax2 = fig.add_subplot()
plt.subplots_adjust(top=0.8, bottom=0.2,  right=0.95, hspace=0.9)

for i in range(len(rm)):
    ax2.scatter(theta*180/np.pi, Iorb(A,theta,rm[i],phi,I0,w0), color=c[i], marker='o', s=20, zorder=2)  #I(theta) - multiple r
    ax2.scatter(theta_c*180/np.pi, Iorb(A,theta_c,rm[i],phi,I0,w0), color=c[i], marker='.', s=0.3, zorder=1) #toda la traza

ax2.set_xlabel(r'$\theta$ ($^o$)', fontsize=14)
ax2.set_ylabel('I (a.u.)', fontsize=14)
ax2.set_ylim(0, I0+0.1*I0)
ax2.set_xticks(np.arange(0, 361, 90)) 
ax2.tick_params(axis='x', labelsize=12)
ax2.tick_params(axis='y', labelsize=12)
ax2.set_ylim(-0.1, I0+0.1)
ax2.grid()
fig.tight_layout()
fig.savefig("Fig_2d.png", dpi=300) 
     
phim= phim*180/np.pi






#%%


#### DONUT #### 

# Parameters
I0 = 1
w0 = 300
B = 0
A = 100  #orbit radius
N = 32 #points in orbit
theta = np.linspace(0, 2*np.pi,N)

N_c = 1000 #points in orbit
theta_c = np.linspace(0, 2*np.pi,N_c)

lim = 175
  
#Particle positions
rm = np.array([0,25,50,75,100])
phim = np.array([0, np.pi/2, np.pi, 3*np.pi/2])

r = 100
phi = 1 * np.pi/2

values = np.linspace(0, 0.8, len(rm))
c = cm.plasma(values)

def Iorb(A,theta,r,phi,I0,w0):
    return Iorb_donut(A,theta,r,phi,I0,w0) 
beam = 'Donut'


# SCANNING PLOT
fig = plt.figure(figsize=(3,3), dpi=300)

# Polar plot
ax1 = fig.add_subplot(projection='polar')
#Create a polar mesh for PSF plot
xplot = np.linspace(-3*max(rm),3*max(rm),150)
yplot = np.linspace(-3*max(rm),3*max(rm),200)
X, Y = np.meshgrid(xplot, yplot)

#Convert to polar coordinates
R, Phi = np.sqrt(X**2 + Y**2), np.arctan2(Y, X)

ax1.scatter(Phi, R, c=Iorb(R, Phi, A, phi, I0, w0), marker='o', s=5, cmap = custom_cmap.reversed(), zorder=1)  #psf
ax1.scatter(theta[0:-1], theta[0:-1]*0+A, color='k', edgecolors='k', marker='o', s=50, alpha=0.3, zorder=2)       #orbit

for i in range(len(rm)):
    ax1.scatter(phi,rm[i], color=c[i], marker='*', s=150, edgecolors='k',  linewidths=0.5, zorder=3)           #particle - multiple r
    
ax1.set_ylim(0, lim)
ax1.set_xticks(np.deg2rad([0, 90, 180, 270]))
ax1.set_yticks(np.arange(50, 105, 50))
ax1.grid(color='black',linestyle='-', linewidth=0.5)
ax1.tick_params( axis='both',labelsize=12)
fig.tight_layout()
fig.savefig("Fig_2c.png", dpi=300)

# INTENSITY(THETA) PLOT
fig = plt.figure(figsize=(4,3), dpi=300)
ax2 = fig.add_subplot()
plt.subplots_adjust(top=0.8, bottom=0.2,  right=0.95, hspace=0.9)

for i in range(len(rm)):
    ax2.scatter(theta*180/np.pi, Iorb(A,theta,rm[i],phi,I0,w0), color=c[i], marker='o', s=20, zorder=2)  #I(theta) - multiple r
    ax2.scatter(theta_c*180/np.pi, Iorb(A,theta_c,rm[i],phi,I0,w0), color=c[i], marker='.', s=0.3, zorder=1) #toda la traza

ax2.set_xlabel(r'$\theta$ ($^o$)', fontsize=14)
ax2.set_ylabel('I (a.u.)', fontsize=14)
ax2.set_ylim(0, I0+0.1*I0)
ax2.set_xticks(np.arange(0, 361, 90)) 
ax2.set_ylim(-0.1, I0+0.1)
ax2.tick_params(axis='x', labelsize=12)
ax2.tick_params(axis='y', labelsize=12)
ax2.grid()
fig.tight_layout()
fig.savefig("Fig_2e.png", dpi=300)
     
phim= phim*180/np.pi



