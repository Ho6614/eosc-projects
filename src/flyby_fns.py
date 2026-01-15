#!/usr/bin/env python
# coding: utf-8

# ### Team Members
# 
# - **Hanz Han** – 44320570
# - **Junmin Lee** – 53287991
# - **Shawn Kim** – 36887479

# In[3]:


import numpy as np
import matplotlib.pyplot as plt


# In[4]:


## Function 1
def grav_acc(s_x, s_y, Mp):
    """
    Calculate the gravitational acceleration acting on a spacecraft due to a planet.

    Parameters:
    s_x (float): x-component of the spacecraft's position vector in meters.
    s_y (float): y-component of the spacecraft's position vector in meters.
    Mp (float): Mass of the planet in kilograms.

    Returns:
    a_x (float): x-component of the gravitational acceleration (m/s^2).
    a_y (float): y-component of the gravitational acceleration (m/s^2).
    """
    ## Gravity
    G = 6.67e-11
    
    ## Compute the magnitude of the position vector |s|
    s_mag = np.sqrt(s_x**2 + s_y**2)
    
    ## Compute the magnitude of the acceleration |a|
    a_mag = (G * Mp) / s_mag**2
    
    ## Compute the components of acceleration (a_x, a_y)
    a_x = -a_mag * (s_x / s_mag)
    a_y = -a_mag * (s_y / s_mag)
    
    return a_x, a_y

## Function 2
def checkinit(s_x0, s_y0, v_x0, v_y0, Rp):
    """
    Checks if spacecraft's initial position and velocity satisfy the conditions before simulation.
    
    Conditions : 
    1. Spacecraft starts above the surface :
    sqrt(s_x0^2 + s_y0^2) > Rp
    2. The initial velocity is in positive y direction
    v_y0 > 0
    
    Parameters : 
    s_x0 (float) : Initial x-component of the spacecraft's position in meters.
    s_y0 (float) : Initial y-component of the spacecraft's position in meters.
    v_x0 (float) : Initial x-component of the spacecraft's velocity (m/s).
    v_y0 (float) : Initial y-component of the spacecraft's velocity (m/s).
    Rp (float) : Radiuos of the planet in meters.
    
    Returns : 
    None
    
    Raise : 
    ValueError : If spacecraft does not satisfy the condition.
    """
    
    s_mag = np.sqrt(s_x0**2 + s_y0**2)
    if s_mag <= Rp:
        raise ValueError("Initial position must be above the planetary surface (|s0| > Rp).")
    if v_y0 <= 0:
        raise ValueError("Initial velocity must be in the positive y-direction (v_y0 > 0).")

## Function 3
def sc_vel_pos_change(a_x, a_y, v_x, v_y, time_step):
    
    """
    Computes the instanteous change in position and velocity of the spacecraft in one timestep.
    
    Parameters : 
    a_x (float) : Instantaneous x-component of accerlation (m/s^2).
    a_y (float) : Instantaneous y-component of accerlation (m/s^2).
    v_x (float) : Current x-component of velocity (m/s).
    v_y (float) : Current y-component of velocity (m/s).
    time_step (float) : Time-step duration (s).
    
    Returns :
    ds_x (float) : Change in spacecraft x-position in time-step (meters).
    ds_x = v_x * time_step + 0.5 * a_x * time_step^2.
    ds_y (float) : Change in spacecraft y-position in time-step (meters).
    ds_y = v_y * time_step + 0.5 * a_y * time_step^2.
    dv_x (float) : Change in spacecraft x-velocity in time-step (m/s).
    dv_x = a_x * time_step
    dv_y (float) : Change in spacecraft y-velocity in time-step (m/s).
    dv_y = a_y * time_step

    """
    ## Compute the change in velocity components using acceleration
    dv_x = a_x * time_step
    dv_y = a_y * time_step

    ## Compute the change in position components using current velocity
    ds_x = v_x * time_step + 0.5 * a_x * time_step**2
    ds_y = v_y * time_step + 0.5 * a_y * time_step**2
    
    return ds_x, ds_y, dv_x, dv_y

## Function 4
def get_traj(s_x0, s_y0, v_x0, v_y0, time_step, total_time, Mp=3.3e23, Rp=2440e3):
    """
    Calculate how the spacecraft moves over time.
    
    Parameters :
    s_x0 (float): Initial x-component of position (m).
    s_y0 (float): Initial y-component of position (m).
    v_x0 (float): Initial x-component of velocity (m/s).
    v_y0 (float): Initial y-component of velocity (m/s).
    time_step (float): Time increment Delta t (s).
    total_time (float): Total integration time (s).
    Mp (float): Mass of the planet (kg).
    Rp (float): Radius of the planet.
    Returns : 
    time (ndarray of shape (nt+1,)) : Array of time from 0 to total_time. Each step is spaced by time_step.
    acc : (ndarray of shape (nt+1,2)) : Array of spacecraft accelerations with (acc_x, acc_y)
    vel : (ndarray of shape (nt+1,2)) : Array of spacecraft velocities with (vel_x, vel_y)
    pos : (ndarray of shape (nt+1,2)) : Array of spacecraft positions with (pos_x, pos_y)
    """
    
    ## Check initial conditions
    checkinit(s_x0, s_y0, v_x0, v_y0, Rp)
    ## Create a time array starting at 0 and ending at total_time, stepping by time_step
    time = np.arange(0, total_time + time_step, time_step)
    ## Number of interval
    nt = len(time) - 1
    ## Initialize arrays for acceleration, velocity, and position
    acc = np.zeros((nt + 1, 2))
    vel = np.zeros((nt + 1, 2))
    pos = np.zeros((nt + 1, 2))
    ## Set initial position and velocity
    pos[0, 0] = s_x0
    pos[0, 1] = s_y0
    vel[0, 0] = v_x0
    vel[0, 1] = v_y0
    ## Compute initial acceleration
    a_x0, a_y0 = grav_acc(s_x0, s_y0, Mp)
    acc[0, 0] = a_x0
    acc[0, 1] = a_y0
    ## Simulation loop
    for i in range(nt):
        ## Current position and velocity
        s_x = pos[i, 0]
        s_y = pos[i, 1]
        v_x = vel[i, 0]
        v_y = vel[i, 1]
        a_x = acc[i, 0]
        a_y = acc[i, 1]
        ## Compute changes in position and velocity
        ds_x, ds_y, dv_x, dv_y = sc_vel_pos_change(a_x, a_y, v_x, v_y, time_step)
        ## Update the position and velocity
        s_x_new = s_x + ds_x
        s_y_new = s_y + ds_y
        v_x_new = v_x + dv_x
        v_y_new = v_y + dv_y
        ## Save the updated position and velocity.
        pos[i + 1, 0] = s_x_new
        pos[i + 1, 1] = s_y_new
        vel[i + 1, 0] = v_x_new
        vel[i + 1, 1] = v_y_new
        ## Compute acceleration at the updated position
        a_x_new, a_y_new = grav_acc(s_x_new, s_y_new, Mp)
        acc[i + 1, 0] = a_x_new
        acc[i + 1, 1] = a_y_new
    
    return time, acc, vel, pos


# In[ ]:




