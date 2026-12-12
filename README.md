# Kaizen MD (for CMSE 201-008 FS2026 Semester Project)
### NEW! V1.0.0!!

Whats New:
- My first fully working model!!
- temperature and pressure readouts
- terminal output updates
- graph updates
- ease of use improvements

Going Forward: 
- front end??
- HDF5 files for logs and tensor printouts
- better force calculations
- rotational motion
- monte-carlo simulation? ooh ahh

Assumptions: 
- Elastic and Smooth Walls
- Spherical particles with spherical force fields
- No rotational motion
- Rounding/cutoff error due to GPU architecture (float 32 precision)
- Verlet integration
- 12-6 Lennard Jones Potential (mathematical approximation)
- No loss of KE 
- No gravity
- isotropic, homogenous fluid

Usage Instructions:
- Conda env recommended, hopefully a package install list will be coming soon
- Requires ffmpeg download see here (https://ffmpeg.org/download.html) or use instructions below 
    - Windows: Win + R, Winget install ffmpeg, Ok
    - Linux Debian / LMDE 7 "gigi": sudo apt update && sudo apt install ffmpeg
    - MacOs (with homebrew): brew install ffmpeg
- Changing variable values
    - Feel free to change the following list of values to fit your simulation needs
        - gas_name, e_kb, sigma_A, mass, anything in the simulation controls panel, anything in the simulation outputs panel, or the output file names
        - changing anything else may break the simulation
- Run in your env!

Change Log:
    - V1.0.1: 
        - Small fix for the final loop - acceleration init calculation "bug"
    - V1.0.2
        - class for gasses
        - headings removed
        - removed redundant print statements
        - atm analysis output
        - loading bar
        - im sure there's a few other things i fixed as well but they escape me now
