import mujoco as mj
from mujoco import viewer
import numpy as np
import time

def degree_to_radians(degrees):
    return degrees * np.pi / 180

def get_pos(model, data, name):
    joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name + "_joint")
    return data.qpos[model.jnt_qposadr[joint_id]]

def get_vel(model, data, name):
    joint_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name + "_joint")
    return data.qvel[model.jnt_dofadr[joint_id]]

def move_block(model, data, name, pos):
    curr_pos = get_pos(model, data, name)
    motor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, name + "_motor")
    torque = 40 * (pos - curr_pos)
    data.ctrl[motor_id] = torque

def lin_interp(t, t_total, start, end):
    return start + (t / t_total) * (end - start)

def build_phases(percent_phases, cycle_time):
    phases = []
    t = 0.0
    for frac, p0, p1 in percent_phases:
        t0 = t
        t1 = t + frac * cycle_time
        p0 = degree_to_radians(p0)
        p1 = degree_to_radians(p1)
        phases.append((t0, t1, p0, p1))
        t = t1
    return phases

def get_target_pos(t, phases, cycle_time, is_shifted=False):
    if is_shifted:
        t += (cycle_time) / 2.0
    t = t % cycle_time
    for t0, t1, p0, p1 in phases:
        if t0 <= t < t1:
            if p0 == p1:
                return p0
            return lin_interp(t - t0, t1 - t0, p0, p1)
    return phases[-1][3]

def simulate():
    model = mj.MjModel.from_xml_path('xml/main.xml')
    data = mj.MjData(model)
    viewer2 = viewer.launch_passive(model, data)
    dt = model.opt.timestep
    t = 0

    # Configuring leg starting position
    initial_time = 1.0
    thigh_start = [
        (1.0, 0.0, -45)
    ]
    thigh_start = build_phases(thigh_start, initial_time)
    leg_start = [
        (1.0, 0.0, 90)
    ]
    leg_start = build_phases(leg_start, initial_time)

    # Configuring walking animation
    cycle_time = 0.37
    thigh_phases = [
        (0.6, -40, -55),
        (0.2, -55, -90),
        (0.2, -90, -40)
    ]
    thigh_phases = build_phases(thigh_phases, cycle_time)
    leg_phases = [
        (0.6, 90, 80),
        (0.2, 80, 160),
        (0.2, 160, 90)
    ]
    leg_phases = build_phases(leg_phases, cycle_time)

    walk_start_time = np.ceil(initial_time / cycle_time) * cycle_time
    body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "body")
    while True:
        # Make camera follow robot
        pos = data.xpos[body_id]
        viewer2.cam.lookat[:] = pos

        for location in ["fl", "fr", "br", "bl"]:
            is_shifted = location == "fr" or location == "bl"
            # Moving legs to initial position
            if t < initial_time:
                move_block(model, data, "thigh" + location, get_target_pos(t, thigh_start, initial_time))
                move_block(model, data, "leg" + location, get_target_pos(t, leg_start, initial_time))
            # Moving first set of legs for walking
            if t >= walk_start_time and not is_shifted:
                move_block(model, data, "thigh" + location, get_target_pos(t, thigh_phases, cycle_time, is_shifted))
                move_block(model, data, "leg" + location, get_target_pos(t, leg_phases, cycle_time, is_shifted))
            # Moving second set of legs for walking
            if t >= walk_start_time and is_shifted:
                move_block(model, data, "thigh" + location, get_target_pos(t, thigh_phases, cycle_time, is_shifted))
                move_block(model, data, "leg" + location, get_target_pos(t, leg_phases, cycle_time, is_shifted))

        # Update simulation
        mj.mj_step(model, data)
        t += dt
        time.sleep(dt)
        viewer2.sync()

if __name__ == "__main__":
    simulate()

