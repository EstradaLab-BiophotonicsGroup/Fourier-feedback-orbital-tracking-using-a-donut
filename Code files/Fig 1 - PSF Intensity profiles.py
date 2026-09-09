# -*- coding: utf-8 -*-
"""
Created on Tue Apr 28 12:33:35 2026

@author: ckettmayer
"""

import numpy as np
import matplotlib.pyplot as plt


def I_gauss(x, y, xs, ys, I0, w0):
    return I0 * np.exp(-2 * ((x - xs)**2 + (y - ys)**2) / (w0**2))

def I_donut(x, y, xs, ys, I0, w0):
    return I0 * np.e * 2 * ((x - xs)**2 + (y - ys)**2) / (w0**2) * \
           np.exp(-2 * ((x - xs)**2 + (y - ys)**2) / (w0**2))


# Parameters
I0 = 1
w0 = 300
xs, ys = 0, 0

# Grid
N = 100
s = 2*w0
x = np.linspace(-s, s, N)
y = np.linspace(-s, s, N)
X, Y = np.meshgrid(x, y)

# Intensity
Z_gauss = I_gauss(X, Y, xs, ys, I0, w0)
Z_donut = I_donut(X, Y, xs, ys, I0, w0)


# Fig_1c
# Gaussian intensity distribution in the focal plane
plt.figure(figsize=(3, 3), dpi=150)
plt.imshow(
    Z_gauss,
    extent=[x.min(), x.max(), y.min(), y.max()],
    origin="lower",
    cmap = "viridis"
)
plt.plot([0, 600], [0, 0], color='C0', linewidth=4)
plt.xlabel("x (nm)", fontsize=14)
plt.ylabel("y (nm)", fontsize=14)
plt.xticks(np.arange(-600, 601, 300), fontsize=12)
plt.yticks(np.arange(-600, 601, 300), fontsize=12)
plt.tight_layout()
plt.savefig("Fig_1c.png", dpi=300)
plt.show()



# Fig_1d
# Donut intensity distribution in the focal plane
plt.figure(figsize=(3, 3), dpi=150)
plt.imshow(
    Z_donut,
    extent=[x.min(), x.max(), y.min(), y.max()],
    origin="lower",
    cmap = "viridis"
)
plt.plot([0, 600], [0, 0], color='C1', linewidth=4)
# plt.title("PSF Donut")
plt.xlabel("x (nm)", fontsize=14)
plt.ylabel("y (nm)", fontsize=14)
plt.xticks(np.arange(-600, 601, 300), fontsize=12)
plt.yticks(np.arange(-600, 601, 300), fontsize=12)
plt.tight_layout()
plt.savefig("Fig_1d.png", dpi=300)
plt.show()



# Fig_1ef
# Profile comparatives
x_profile = np.linspace(0, s, N)

# Intensity 
profile_gauss = I_gauss(x_profile, 0, xs, ys, I0, w0)
profile_donut = I_donut(x_profile, 0, xs, ys, I0, w0)

# Derivatives
derivative_gauss = np.abs(np.gradient(profile_gauss, x_profile))/ max(np.abs(np.gradient(profile_donut, x_profile)))
derivative_donut = np.abs(np.gradient(profile_donut, x_profile))/max(np.abs(np.gradient(profile_donut, x_profile)))



plt.figure(figsize=(5, 4), dpi=300)

plt.subplot(2,1,1)
plt.plot(x_profile, profile_gauss, label="Gaussian")
plt.plot(x_profile, profile_donut, label="Donut")
plt.ylabel("Intensity (a.u.)", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.legend()
plt.grid(True, alpha=0.3)


plt.subplot(2,1,2)
plt.plot(x_profile, derivative_gauss, '--', label="Gaussian")
plt.plot(x_profile, derivative_donut, '--', label="Donut")

# Gaussian
mask_g = derivative_gauss >= 0.5 * derivative_gauss.max()
plt.fill_between(x_profile, 0, derivative_gauss, where=mask_g, alpha=0.3)
maxg = np.argmax(derivative_gauss)
plt.axvline(x_profile[maxg], linestyle='-',color="tab:blue")
print(f'Maximum derivative gaussian = {x_profile[maxg]}')
print("50% Gaussian:", x_profile[mask_g][[0, -1]])


# Donut
mask_d = (derivative_donut >= 0.5 * derivative_donut.max()) 
plt.fill_between(x_profile, 0, derivative_donut, where=mask_d, alpha=0.3)
maxd = np.argmax(derivative_donut)
plt.axvline(x_profile[maxd], linestyle='-',color="tab:orange")
mid = len(x_profile)//2
idx = np.where(mask_d[:mid])[0]
cut = np.where(np.diff(idx) > 1)[0]
idx_first = idx[:cut[0]+1] if len(cut) > 0 else idx
print(f'Maximum derivative Donut = {x_profile[maxd]}')
print("50% Donut:", x_profile[idx_first[[0, -1]]])


plt.xlabel("x (nm)", fontsize=12)
plt.ylabel("Derivative (a.u.)", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Fig_1ef.png", dpi=300)
plt.show()

