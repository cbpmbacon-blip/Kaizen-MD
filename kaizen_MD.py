# ===== PACKAGE IMPORT ===== #
import matplotlib.pyplot as plt   
import matplotlib.animation as animation 
from matplotlib.animation import FFMpegWriter 
import scienceplots
from datetime import datetime
import numpy as np  
from scipy.spatial.distance import pdist                
import pandas as pd
import pyvista as pv                
import torch    
import os
import os.path       
import ipywidgets
import time
import sys
import math
import random

plt.style.use('science')
plt.rcParams["figure.figsize"] = (10, 6)

print("setting device settings", "---", datetime.now().strftime("%H:%M:%S:%f"))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
torch.set_default_device(device)
torch.set_default_dtype(torch.float32) # line from claude

# ===== GAS CONSTANTS ===== #
gas_name = "argon"
e_kb = 93.3                        # epsilon / k
sigma_A = 3.542                    # angstroms
mass = 39.948                      # Da (Dalton)
# =====
boltzmann = 0.008314               # Da * nm^2 * ps^-2 * K^-1
epsilon = e_kb * boltzmann            
inv_mass = 1 / mass                # Da^-1
sigma_nm = sigma_A / 10            # nm

# ===== SIMULATION CONTROLS (N, P, K, timestep, ect) ===== #
# Feel free to change these (currently set to STP)
ex_pressure_atm = 1
ex_temp = 273.15
n_part = 1000 

dt = 0.01              # picoseconds        # time step between frames
n_steps = 3500                              # number of calculations performed
print_steps = 1                             # every modulo of calculations which samples of data are taken
skip_steps = 300                            # skips equilibriating steps
threshold = 0.8                             # percentage threshold of sigma_nm at which particle positions are init     

# ===== SIMULATION OUTPUTS ===== #
temperature_calc = True

pressure_calc = True            

rcheck = True                   # Redundancy check for particle positions

visualization = False           # PyVista 3d particle movement visualization

velocity_distribution = False   # prints scalar velocity distribution (maxwell-boltzmann)

chime = True                    # plays a small chime when the simulation finishes running

# ===== FILE NAMING AND CREATION ===== #
pv_filename = 'md_visualization.mp4' 

plt_filename = 'md_distribution.mp4'

if visualization == True:
    if os.path.exists(pv_filename) == False:
        open(pv_filename, 'x').close()

if velocity_distribution == True:
    if os.path.exists(plt_filename) == False:
        open(plt_filename, 'x').close()

# ===== CALCULATIONS FOR INIT ===== #
ex_pressure_Pa = ex_pressure_atm * 101325
ex_pressure_Da = ex_pressure_Pa * (6.022 * (10 ** -7)) # conversion factor 
calc_vol = (n_part * boltzmann * ex_temp) / (ex_pressure_Da)
est_box_r_size = calc_vol ** (1/3)
est_part_vel = ((8 * boltzmann * ex_temp) / (math.pi * mass)) ** 0.5

# ===== POSITION, ACCELERATION, AND INDEX INIT ===== #
print("computing position RSA", "---", datetime.now().strftime("%H:%M:%S:%f"))

def RSA_r(n_part: int, threshold: float, box_size: float): # function debugged with claude
    rn = np.zeros(shape=(n_part, 3))
    rn[0, :] = np.random.rand(3) * box_size
    cycles = 1
    for i in range(1, n_part):
        while True:                                                     # here
            candidate = np.random.rand(3) * box_size
            cycles += 1
            dist_check = np.linalg.norm(rn[:i] - candidate, axis=1)     # here
            if dist_check.min() >= threshold:
                rn[i, :] = candidate
                break                                                   # here
    rnn = torch.tensor(rn, dtype = torch.float32, device = device)
    return rnn, cycles

r, cycles = RSA_r(n_part, threshold, est_box_r_size)
print("RSA cycles =", cycles, "---", datetime.now().strftime("%H:%M:%S:%f"))

if threshold < 0.5:
    print("warning: RSA threshold below recommended minimum")

a = torch.zeros((n_part, 3))                                 
new_a = None  

ids = torch.arange(n_part)  
ids_pairs = torch.combinations(ids, 2)   

# ===== INIT MAXWELL DIST VELOCITIES ===== #
print("initializing particle velocities", "---", datetime.now().strftime("%H:%M:%S:%f"))

sig_const = ((boltzmann * ex_temp) / mass) ** 0.5
v_ini = (torch.randn(n_part, 3) * sig_const)

# ===== ZERO CENTER OF MASS VELOCITIES ===== #
def const_center_mass(v):
    v[:, 0] = v[:, 0] - torch.mean(v[:, 0])
    v[:, 1] = v[:, 1] - torch.mean(v[:, 1])
    v[:, 2] = v[:, 2] - torch.mean(v[:, 2])
    return v

v_cmv = const_center_mass(v_ini)

# ===== RESCALE TEMPERATURE ===== #
def comp_temp(m, v, kb):
    temp = (m * (torch.mean(torch.linalg.norm(v, dim = 1)**2))) / (3 * kb)
    return temp

init_temp = comp_temp(mass, v_cmv, boltzmann)
v_scal_fac = (ex_temp / init_temp) ** 0.5
v = v_cmv * v_scal_fac

# ===== SIMULATION FUNCTIONS ===== #
print("defining simulation functions", "---", datetime.now().strftime("%H:%M:%S:%f"))

# ===== POSITION - DISTANCE PAIRS ===== #
def comp_dim_pairs(r, dim):
    pairs = torch.diff(torch.combinations(r[:, dim],2), axis = 1).ravel()
    return pairs

# ===== FORCE CALCULATIONS VIA NEGATIVE GRADIENT OF THE LENNARD-JONES POTENTIAL ===== #
def comp_force_pairs(r, ep, sig):
    F_r_n_v2 = 4 * ep * (12 * (sig ** 12 / torch.pdist(r) ** 13) - 6 * (sig ** 6 / torch.pdist(r) ** 7))
    return F_r_n_v2

def unit_vec_pairs(r):
    unit_vec_pairs = torch.stack((comp_dim_pairs(r, 0)/ torch.pdist(r), comp_dim_pairs(r, 1) / torch.pdist(r), comp_dim_pairs(r, 2) / torch.pdist(r)), dim = 1)
    return unit_vec_pairs

def vec_force(r, ep, sig):
    vec_force = comp_force_pairs(r, ep, sig)[:, None] * unit_vec_pairs(r)
    return vec_force

# ===== SUM OF FORCES PER PARTICLE ===== #
def comp_F_sum(n_part, ids_pairs, r, ep, sig):
    F_sum = torch.zeros(n_part, 3)
    F_sum.index_add_(0, ids_pairs[:,0], vec_force(r, ep, sig), alpha = -1)
    F_sum.index_add_(0, ids_pairs[:,1], vec_force(r, ep, sig))
    return F_sum

# ===== WALL DETECTION ===== #
def check_wall_coll(r, v, dim, low, high):
    out = (r[:, dim] < low) | (r[:, dim] > high)
    v[:, dim] = torch.where(out, -v[:, dim], v[:, dim])
    r[:, dim] = r[:, dim].clamp(low, high)
    impulse = 2 * torch.abs(v[:, dim][out]).sum()                                   # line debugged with claude
    return r, v, impulse

# ===== WALL COLLISION PRESSURE CALCULATION ===== #
def wall_coll_pressure(Fx, Fy, Fz, mass, timestep):
    wall_press = (mass * (Fx + Fy + Fz)) / (timestep * 6 * (est_box_r_size ** 2))   # line debugged claude
    return wall_press

# ===== FINAL POSITION, VELOCITY, ACCELERATION FUNCTIONS ===== #
def comp_a(n_part, ids_pairs, r, ep, sig, inv_mass):
    new_a = (comp_F_sum(n_part, ids_pairs, r, ep, sig) * inv_mass)
    return new_a

def comp_v(v, a, new_a, dt):                
    new_v = v + (a + new_a) * dt * 0.5                                              # average velocities over time steps
    return new_v

def comp_r(r, v, a, dt):
    new_r = r + (v * dt) + (a * dt * dt * 0.5)      
    return new_r

# ===== FINAL FUNCTION ===== #
def run_it_down(r, v, dt, a, n_part, ids_pairs, ep, sig, inv_mass, box_size):
    new_r = comp_r(r, v, a, dt)                                                     
    new_a = comp_a(n_part, ids_pairs, new_r, ep, sig, inv_mass)
    new_v = comp_v(v, a, new_a, dt)
    new_r, new_v, Fx = check_wall_coll(new_r, new_v, 0, 0, box_size)                    
    new_r, new_v, Fy = check_wall_coll(new_r, new_v, 1, 0, box_size)
    new_r, new_v, Fz = check_wall_coll(new_r, new_v, 2, 0, box_size)
    r = new_r
    v = new_v
    a = new_a
    return r, v, a, Fx, Fy, Fz

# ===== REDUNDANCY CHECK OF PARTICLE POSITIONS ===== #
print("performing final position check", "---", datetime.now().strftime("%H:%M:%S:%f"))

if rcheck == True:
    sigma_check_vals = torch.pdist(r)
    rmin = threshold * sigma_nm
    if torch.any(sigma_check_vals < (rmin)):
        pos_check = False
        raise SystemExit("error: position check failed, RSA positioning failed. please retry or check RSA args")
    else:
        pos_check = True
    print("position check =", pos_check, "---", datetime.now().strftime("%H:%M:%S:%f"))

# ===== SIMULATION SETTINGS ===== #
print("setting simulation settings", "---", datetime.now().strftime("%H:%M:%S:%f"))

#       pyvista       #
pl = pv.Plotter(off_screen=True)                
pl.open_movie(pv_filename)
cloud = pv.PolyData(r.cpu().numpy())

pl.add_mesh(cloud, scalars = r.cpu().numpy(), cmap="grey", point_size=5, render_points_as_spheres=True)      # CHANGE PARTICLE VISUAL ATTRIBUTES HERE
pl.show_grid(bounds=(0, est_box_r_size, 0, est_box_r_size, 0, est_box_r_size), color="grey")                                   # BOUNDS ARGUMENTS 
pl.camera_position = [(100, 100, 100), (0, 0, 5), (0, 0, 1)]                     # find a way to change this automatically

#       matplotlib       #
fps = 60
writer = FFMpegWriter(fps=fps)
fig, ax = plt.subplots()
bins = int((n_part)**0.5)
plt.close()

# ===== NEW FINAL LOOP/ VISUALIZATIONS ===== #
print("initializing final loop", "---", datetime.now().strftime("%H:%M:%S:%f"))

with writer.saving(fig = fig, outfile = plt_filename, dpi = 100):
    p_list = []
    t_list = []
    scl_v = torch.linalg.norm(v, dim = 1)
    for steps in range(n_steps):
        if steps != 0:
            a = comp_a(n_part, ids_pairs, r, epsilon, sigma_nm, inv_mass)
            r, v, a, Fx, Fy, Fz = run_it_down(r, v, dt, a, n_part, ids_pairs, epsilon, sigma_nm, inv_mass, est_box_r_size)
            if steps > skip_steps:
                if steps % print_steps == 0:
                    if visualization == True:
                        cloud.points = r.cpu().numpy()
                        pl.write_frame()
                    if velocity_distribution == True:
                        scl_v = torch.linalg.norm(v, dim = 1)
                        ax.clear()
                        ax.hist(scl_v.cpu().numpy(), bins = bins, rwidth = 0.9)
                        writer.grab_frame()
                    if temperature_calc == True:
                        inst_temp = comp_temp(mass, v, boltzmann)
                        t_list.append(inst_temp.cpu())
                    if pressure_calc == True:
                        inst_pressure = wall_coll_pressure(Fx, Fy, Fz, mass, dt)
                        p_list.append(inst_pressure.cpu())
pl.close()

print("simulation finished, beginning data analysis", "---", datetime.now().strftime("%H:%M:%S:%f"))

t_df = pd.DataFrame(t_list)
p_df = pd.DataFrame(p_list)
t_df_mean = t_df.mean()
p_df_mean = p_df.mean()
t_rolling_mean = t_df.expanding().mean()
p_rolling_mean = p_df.expanding().mean()
compressibility = (p_df_mean * calc_vol) / (n_part * boltzmann * t_df_mean)

print("====================================================================")
print("expected temperature (K)", ex_temp)
print("avg temperature (K)", t_df_mean)
print("expected pressure (Da * nm^-1 * ps^-2)", ex_pressure_Da)
print("avg pressure (Da * nm^-1 * ps^-2)", p_df_mean)
print('ideal gas compressibility factor', 1)
print('simulation compressibility factor', compressibility)
print('simulation time:', (n_steps * dt), 'picoseconds')
print('evaluation time:', ((n_steps / print_steps) * dt), 'picoseconds')
print("====================================================================")
print('data analysis finished, run complete', "---", datetime.now().strftime("%H:%M:%S:%f"))

if chime == True:
    print('\a')

if temperature_calc == True:
    plt.figure(2)
    plt.title("Simulation Temperature")
    plt.plot(t_list, label = "Instantaneous Temperature", color = "lightcoral", alpha = 0.5)
    plt.axhline(ex_temp, label = "Ideal Gas Law Temperature", color = "red")
    plt.plot(t_rolling_mean, label = "Rolling Mean Temperature", color = "maroon")
    plt.ylabel("Temperature (K)")
    plt.xlabel("Time:" + str(dt) + "(ps)")
    plt.legend()

if pressure_calc == True:
    plt.figure(3)
    plt.title("Simulation Pressure")
    plt.plot(p_list, label = "Instantaneous Pressure", color = "paleturquoise")
    plt.axhline(ex_pressure_Da, label = "Ideal Gas Law Pressure", color = "teal")
    plt.plot(p_rolling_mean, label = "Rolling Mean Pressure", color = "darkslategrey")
    plt.ylabel("Pressure $(Da * nm^-1 * ps^-2)$")
    plt.xlabel("Time:" + str(dt) + "(ps)")
    plt.legend()

plt.show()
