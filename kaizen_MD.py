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
from torch import Tensor
import os
import os.path       
import ipywidgets
import time
import sys
import math
import random
from tqdm import tqdm
from dataclasses import dataclass

print("configuring device settings", "---", datetime.now().strftime("%H:%M:%S:%f"))
plt.style.use('science')
plt.rcParams["figure.figsize"] = (10, 6)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
torch.set_default_device(device)
torch.set_default_dtype(torch.float32) # line from claude

boltzmann = 0.008314

@dataclass
class Gas:
    ep_x_kb: float                 # Da * nm^2 * ps^-2 * K^-1
    boltzmann: float       
    sigma_A: float                     # angstroms

    epsilon: float           
    mass: float                   # Da (Dalton)
    inv_mass: float                # Da^-1
    sigma_nm: float            # nm

argon = Gas(93.3, boltzmann, 3.542, 0.008314*0.008314, 39.948, 1/39.948, 3.542/10)
nitrogen = None
oxygen = None
neon = None
acetone = None
water = None
fluorine = None

input_gas = argon
ex_pressure_atm = 1
ex_temp = 273.15
n_part = 1000 

dt = 0.01              # picoseconds        # time step between frames
n_steps = 1000                              # number of calculations performed
sample_steps = 5                            # parses every n steps for data analysis
skip_steps = 300                            # steps skipped for equilibrium purposes

rsa_threshold = 0.8                             

temperature_calc = True
pressure_calc = True            
rcheck = True                 
visualization = False          
velocity_distribution = False   
chime = True                    

pv_filename = 'md_visualization.gif' 
plt_filename = 'md_distribution.mp4'

if visualization:
    if os.path.exists(pv_filename):
        open(pv_filename, 'x').close()

if velocity_distribution:
    if os.path.exists(plt_filename):
        open(plt_filename, 'x').close()

ex_pressure_Da = ex_pressure_atm / 16.3882464
calc_vol = (n_part * boltzmann * ex_temp) / (ex_pressure_Da)
est_box_r_size = calc_vol ** (1/3)
est_part_vel = ((8 * boltzmann * ex_temp) / (math.pi * input_gas.mass)) ** 0.5

print("computing position random sequential addition", "---", datetime.now().strftime("%H:%M:%S:%f"))


def RSA_r(n_part: int, threshold: float, box_size: float) -> tuple[Tensor, float]: # function debugged with claude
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


r, cycles = RSA_r(n_part, rsa_threshold, est_box_r_size)
print("random sequential addition cycles:", cycles, "---", datetime.now().strftime("%H:%M:%S:%f"))

if rsa_threshold < 0.5:
    print("warning: RSA threshold below recommended minimum")

a = torch.zeros((n_part, 3))                                 
new_a = None  
ids = torch.arange(n_part)  
ids_pairs = torch.combinations(ids, 2)   

print("initializing particle velocities", "---", datetime.now().strftime("%H:%M:%S:%f"))

sig_const = ((boltzmann * ex_temp) / input_gas.mass) ** 0.5
v_ini = (torch.randn(n_part, 3) * sig_const)


def const_center_mass(v: Tensor) -> Tensor:
    v[:, 0] = v[:, 0] - torch.mean(v[:, 0])
    v[:, 1] = v[:, 1] - torch.mean(v[:, 1])
    v[:, 2] = v[:, 2] - torch.mean(v[:, 2])
    return v


v_cmv = const_center_mass(v_ini)


def comp_temp(m: float, v: Tensor, kb: float) -> float:
    temp = (m * (torch.mean(torch.linalg.norm(v, dim = 1)**2))) / (3 * kb)
    return temp


init_temp = comp_temp(input_gas.mass, v_cmv, boltzmann)
v_scal_fac = (ex_temp / init_temp) ** 0.5
v = v_cmv * v_scal_fac


def comp_dim_pairs(r: Tensor, dim: int) -> Tensor:
    pairs = torch.diff(torch.combinations(r[:, dim],2), axis = 1).ravel()
    return pairs

def comp_LJP_pairs(r: Tensor, ep: float, sig: float) -> Tensor:
    F_r_n_v2 = 4 * ep * (12 * (sig ** 12 / torch.pdist(r) ** 13) - 6 * (sig ** 6 / torch.pdist(r) ** 7))
    return F_r_n_v2

def unit_vec_pairs(r: Tensor) -> Tensor:
    unit_vec_pairs = torch.stack((comp_dim_pairs(r, 0)/ torch.pdist(r), comp_dim_pairs(r, 1) / torch.pdist(r), comp_dim_pairs(r, 2) / torch.pdist(r)), dim = 1)
    return unit_vec_pairs

def vec_force(r: Tensor, ep: float, sig: float) -> Tensor:
    vec_force = comp_LJP_pairs(r, ep, sig)[:, None] * unit_vec_pairs(r)
    return vec_force

def comp_F_sum(n_part: int, ids_pairs: Tensor, r: Tensor, ep: float, sig: float) -> Tensor:
    F_sum = torch.zeros(n_part, 3)
    F_sum.index_add_(0, ids_pairs[:,0], vec_force(r, ep, sig), alpha = -1)
    F_sum.index_add_(0, ids_pairs[:,1], vec_force(r, ep, sig))
    return F_sum

def check_wall_coll(r: Tensor, v: Tensor, dim: int, low: float, high: float) -> tuple[Tensor, Tensor, float]:
    out = (r[:, dim] < low) | (r[:, dim] > high)
    v[:, dim] = torch.where(out, -v[:, dim], v[:, dim])
    r[:, dim] = r[:, dim].clamp(low, high)
    impulse = 2 * torch.abs(v[:, dim][out]).sum()                                   # line debugged with claude
    return r, v, impulse

def wall_coll_pressure(Fx: float, Fy: float, Fz: float, mass: float, timestep: float) -> float:
    wall_press = (mass * (Fx + Fy + Fz)) / (timestep * 6 * (est_box_r_size ** 2))   # line debugged claude
    return wall_press

def comp_a(n_part: int, ids_pairs: Tensor, r: Tensor, ep: float, sig: float, inv_mass: float) -> Tensor:
    new_a = (comp_F_sum(n_part, ids_pairs, r, ep, sig) * inv_mass)
    return new_a

def comp_v(v: Tensor, a: Tensor, new_a: Tensor, dt: float) -> Tensor:                
    new_v = v + (a + new_a) * dt * 0.5                                              
    return new_v

def comp_r(r: Tensor, v: Tensor, a: Tensor, dt: float) -> Tensor:
    new_r = r + (v * dt) + (a * dt * dt * 0.5)      
    return new_r

def run_it_down(r: Tensor, v: Tensor, a: Tensor, ids_pairs: Tensor,
                dt: float, ep: float, sig: float, inv_mass: float, box_size: float,
                n_part: int):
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


if rcheck:
    sigma_check_vals = torch.pdist(r)
    rmin = rsa_threshold * input_gas.sigma_nm
    if torch.any(sigma_check_vals < (rmin)):
        pos_check = False
        raise SystemExit("error: position check failed, RSA positioning failed. please retry or check RSA args")
    else:
        pos_check = True
    print("position check =", pos_check, "---", datetime.now().strftime("%H:%M:%S:%f"))

print("setting simulation settings", "---", datetime.now().strftime("%H:%M:%S:%f"))

pl = pv.Plotter(off_screen=True)                
pl.open_movie(pv_filename)
cloud = pv.PolyData(r.cpu().numpy())
pl.add_mesh(cloud, scalars = r.cpu().numpy(), cmap="plasma", point_size=7, render_points_as_spheres=True)
pl.show_grid(bounds=(0, est_box_r_size, 0, est_box_r_size, 0, est_box_r_size), color="grey")                                   
pl.camera_position = [(85, 85, 85), (0, 0, 5), (0, 0, 1)]                     

fps = 60
writer = FFMpegWriter(fps=fps)
fig, ax = plt.subplots()
bins = int((n_part)**0.5)
plt.close()

print("beginning simulation", "---", datetime.now().strftime("%H:%M:%S:%f"))

with writer.saving(fig = fig, outfile = plt_filename, dpi = 100):
    p_list = []
    t_list = []
    scl_v = torch.linalg.norm(v, dim = 1)
    a = comp_a(n_part, ids_pairs, r, input_gas.epsilon, input_gas.sigma_nm, input_gas.inv_mass)
    for steps in tqdm(range(n_steps), leave = False, colour = "#5b8ebe"):
        r, v, a, Fx, Fy, Fz = run_it_down(r, v, a, ids_pairs, 
                                          dt, input_gas.epsilon, input_gas.sigma_nm, input_gas.inv_mass, est_box_r_size, 
                                          n_part)
        if steps > skip_steps:
            if steps % sample_steps == 0:
                if visualization:
                    cloud.points = r.cpu().numpy()
                    pl.write_frame()
                if velocity_distribution:
                    scl_v = torch.linalg.norm(v, dim = 1)
                    ax.clear()
                    ax.hist(scl_v.cpu().numpy(), bins = bins, rwidth = 0.9)
                    writer.grab_frame()
                if temperature_calc:
                    inst_temp = comp_temp(input_gas.mass, v, boltzmann)
                    t_list.append(inst_temp.cpu())
                if pressure_calc:
                    inst_pressure = wall_coll_pressure(Fx, Fy, Fz, input_gas.mass, dt)
                    p_list.append(inst_pressure.cpu())
pl.close()

print("simulation complete, beginning data analysis", "---", datetime.now().strftime("%H:%M:%S:%f"))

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
print("expected pressure (atm)", ex_pressure_atm)
print("avg pressure (atm)", p_df_mean * 16.3882464)
print('ideal gas compressibility factor', 1)
print('simulation compressibility factor', compressibility)
print('simulation time:', (n_steps * dt), 'picoseconds')
print('evaluation time:', (((n_steps - skip_steps) / sample_steps) * dt), 'picoseconds')
print("====================================================================")
print('data analysis finished, run complete', "---", datetime.now().strftime("%H:%M:%S:%f"))

if chime:
    print('\a')

if temperature_calc:
    plt.figure(2)
    plt.title("Simulation Temperature")
    plt.plot(t_list, label = "Instantaneous Temperature", color = "lightcoral", alpha = 0.5)
    plt.axhline(ex_temp, label = "Ideal Gas Law Temperature", color = "red")
    plt.plot(t_rolling_mean, label = "Rolling Mean Temperature", color = "maroon")
    plt.ylabel("Temperature (K)")
    plt.xlabel("Time:" + str(dt) + "(ps)")
    plt.legend()

if pressure_calc:
    plt.figure(3)
    plt.title("Simulation Pressure")
    plt.plot(p_list, label = "Instantaneous Pressure", color = "paleturquoise")
    plt.axhline(ex_pressure_Da, label = "Ideal Gas Law Pressure", color = "teal")
    plt.plot(p_rolling_mean, label = "Rolling Mean Pressure", color = "darkslategrey")
    plt.ylabel("Pressure $(Da * nm^-1 * ps^-2)$")
    plt.xlabel("Time:" + str(dt) + "(ps)")
    plt.legend()

plt.show()
