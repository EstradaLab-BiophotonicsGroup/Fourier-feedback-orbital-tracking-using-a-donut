Fourier-Feedback Orbital Tracking with Gaussian and Donut PSFs
This repository contains the simulation and analysis code accompanying the study of Fourier-feedback orbital tracking using Gaussian and donut-shaped excitation point spread functions (PSFs). Single-particle tracking provides access to the dynamics of individual fluorescent molecules and subcellular structures, but localization performance is fundamentally influenced by photon availability and by the speed at which positional information can be extracted. Orbital tracking addresses these challenges by combining circular excitation scanning with feedback control that continuously updates the center of the scanning orbit according to the estimated particle position.

Here, we extend a Fourier-based feedback approach commonly implemented with Gaussian excitation to a donut-shaped excitation PSF. The repository provides the computational framework used to characterize the spatial sensitivity of both excitation profiles and to evaluate the localization performance of their corresponding Fourier-feedback estimators.

The simulations incorporate photon-counting statistics and background fluorescence and allow the localization error to be evaluated as a function of:

excitation PSF (Gaussian or donut);
orbit radius;
particle position within the tracking orbit;
detected photon number;
background fluorescence;
particle mobility and dynamics.

The results show that donut excitation provides a steeper modulation response at small orbit radii and can achieve sub-5-nm localization errors in the central region of the tracking orbit under the conditions investigated. At the same time, the localization precision is spatially dependent and deteriorates toward the outer region of the orbit, with this effect being more pronounced for the donut configuration.

The repository is intended to facilitate reproducibility, exploration of the parameter space, and further development of Fourier-feedback orbital tracking beyond the conventional Gaussian excitation profile.

Key capabilities
Generate Gaussian and donut-shaped excitation PSFs.
Calculate spatial fluorescence modulation along circular excitation orbits.
Estimate particle position using Fourier-feedback estimators.
Simulate photon-counting statistics and background fluorescence.
Quantify localization error as a function of orbit radius and particle position.
Evaluate the influence of photon number and background signal.
Investigate the effect of particle dynamics on localization performance.
Reproduce the main simulations and analyses reported in the associated manuscript.
Main scientific result

The simulations demonstrate that Fourier-feedback orbital tracking is not intrinsically restricted to Gaussian excitation. The same feedback principle can be applied to radially symmetric excitation profiles, provided that the relationship between fluorescence modulation and particle position is appropriately characterized.

For donut excitation, the strongest localization performance is obtained within a restricted range of orbit radii. This creates a trade-off between the higher local sensitivity of the donut profile and its narrower useful positional response, particularly for particles undergoing faster motion.
