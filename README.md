# Kaizen MD (for CMSE 201-008 FS2026 Semester Project)
### NEW! V1.0.2!! (see changelog for updates)

Going Forward: 
- front end??
- HDF5 files for logs and tensor printouts
- better force calculations
- rotational motion

List of Current Features/Assumptions
- NVE (microcanonical) MD ensemble 
- 12-6 Lennard-Jones Potentials
- Fixed boundary conditions
- Discrete timesteps
- Random sequential addition position initialization 
- Mean-Squared velocity temperature calculation
- Momentum/Impulse pressure calculations (not virial)
- Elastic and smooth walls/ wall collisions
- Isotropic homogeneous gasses
- Translational motion only
- Verlet Integration
- Zero gravity
- Possible rounding/cutoff errors due to 32-bit float
- Only some quantum effects are modeled, mainly london dispersion forces and pauli repulsive forces. (electrostatics, dipole - dipole, dipole-ion, ion-ion, ect, and hydrogen bonding is not modeled)

Usage Instructions:
- Conda env recommended, hopefully a package install list will be coming soon
- Requires ffmpeg download see here (https://ffmpeg.org/download.html) or use instructions below 
    - Windows: Win + R, Winget install ffmpeg, Ok
    - Linux Debian / LMDE 7 "gigi": sudo apt update && sudo apt install ffmpeg
    - MacOs (with homebrew): brew install ffmpeg
- Run in your env!

Change Log:

- V1.0.1:
    - Small fix for the final loop - acceleration init calculation "bug"
        
- V1.0.2
    - Dataclass for gasses
    - Headings removed
    - Removed redundant print statements
    - Atm analysis output
    - Loading bar
    - Boolean redundancy removed
    - im sure there's a few other things i fixed as well but they escape me now
