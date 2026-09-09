Fourier-Feedback Orbital Tracking with Gaussian and Donut PSFs 

This repository contains the simulation and analysis code accompanying the study of Fourier-feedback orbital tracking using a donut-shaped point spread function for high-precision single-particle localization (Kettmayer, Estrada (2026), under review) 

Single-particle tracking provides access to the dynamics of individual fluorescent molecules and subcellular structures, but localization performance is fundamentally influenced by photon availability and by the speed at which positional information can be extracted. Orbital tracking addresses these challenges by combining circular excitation scanning with feedback control that continuously updates the center of the scanning orbit according to the estimated particle position.

Here, we extend a Fourier-based feedback approach commonly implemented with Gaussian excitation to a donut-shaped excitation PSF. The repository provides the computational framework used to characterize the spatial sensitivity of both excitation profiles and to evaluate their localization performance.


Folders content description

Code files/ It contains custom scripts (phyton) for data analysis.

Data/ It contains datasets in .txt format to reproduce figures in the paper. 

Figures/ It contains compiled output figures from Phyton scripts.

