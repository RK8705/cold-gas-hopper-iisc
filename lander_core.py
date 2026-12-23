"""
lander_core.py -- 6-DOF descent simulation for the cold-gas TVC hopper
=======================================================================
Pure NumPy (no GUI).  Run `python lander_core.py` for a quick console test,
or `streamlit run app.py` for the GUI.

CONVENTIONS
-----------
* Body frame: origin at the vehicle centre of mass (CoM).
  Model axes (right-handed):  x = Fusion X,  y = -Fusion Z,  z = Fusion Y
  (z is the thrust axis, pointing "up" the vehicle; the nozzle is at -z).
* Inertial frame: z up, origin on the floor.
* "Altitude" h (release / ignition / checkpoints) = height of the FEET above
  the ground, with the sensor zeroed while standing level (i.e.
  h = z_CoM - H_LEVEL).  The run ends at the real first foot contact, which is
  tilt-corrected using the 8 ball positions from the CAD.

STATUS OF PARAMETERS  (see the tag next to each field in Config)
-----------------------------------------------------------------
  [CAD]    taken from Hopper v9 in Fusion
  [USER]   given by you in the conversation
  [PLACE]  placeholder, replace when measured / redesigned
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict, field, replace
import numpy as np

G = 9.81
P_AMB = 101325.0

# ------------------------------------------------------------------ geometry [CAD]
BALL_R = 0.015                       # TPU ball radius (m)
_LAT = 0.12112                       # lateral ball-centre offset (m)
# 8 balls (4 lower = feet, 4 upper), centres relative to CoM, model axes
BALL_CENTERS = np.array(
    [[sx * _LAT - 0.000488, sy * _LAT, zc]
     for zc in (-0.19604, 0.18352) for sx in (1, -1) for sy in (1, -1)]
)
H_LEVEL = 0.19604 + BALL_R           # CoM height above ground when standing level (0.211 m)
NOZZLE_EXIT_Z = -0.1251              # nozzle exit plane, body z (m) -- drawing only
TOP_Z = 0.19                         # top of frame, body z (m)        -- drawing only

# Inertia about the CoM from CAD (model axes) at the CAD mass            [CAD]
I_CAD = np.array([[0.011488, 0.0, 0.000209],
                  [0.0, 0.011750, 0.0],
                  [0.000209, 0.0, 0.007400]])
M_CAD = 0.9269


# ------------------------------------------------------------------ configuration
@dataclass
class Config:
    # ---- mission ----
    mass: float = 1.5                    # kg                                   [USER] max budget
    release_h: float = 4.0               # m, feet above ground at release      [USER]
    ignition_h: float = 2.0              # m, feet above ground at TVC ignition [USER]
    tumble_dps: float = 5.0              # deg/s lateral tumble at release      [PLACE] unmeasured, sweep it
    tumble_az_deg: float = 0.0           # direction of that tumble axis (0 = about body x)
    spin_dps: float = 0.0                # deg/s spin about the thrust axis at release
    init_tilt_deg: float = 0.0           # initial tilt (about body y)

    # ---- thrust ----
    thrust_mode: str = "direct"          # "direct" | "physics"
    f_max_direct: float = 40.0           # N, max thrust in direct mode         [USER] nozzle redesign target
    feed_limit_on: bool = False          # cap thrust by feed-line mass flow
    feed_limit_kgs: float = 0.06         # kg/s                                  [PLACE] needs hose/valve/regulator data
    ve_ref: float = 505.9                # m/s, design exit velocity (used to turn a mass-flow cap into thrust)

    # ---- nozzle (physics mode) : interim until the redesign is final -------------
    p0_pa: float = 701325.0              # Pa abs (6 bar gauge)                  [USER]
    t0_k: float = 300.0
    gamma: float = 1.4
    r_gas: float = 287.0                 # dry air                               [USER]
    cd: float = 0.9                      # discharge coeff                       [PLACE] needs thrust-stand test
    throat_d_mm: float = 7.84            # sized for 40 N at Cd=1                [PLACE] redesign pending
    exit_d_mm: float = 9.86              #                                       [PLACE] redesign pending
    needle_half_angle_deg: float = 10.0  #                                       [CAD old nozzle] redesign pending
    needle_stroke_mm: float = 20.0       #                                       [USER]

    # ---- actuators: MG996R on 5 V ----
    gimbal_max_deg: float = 15.0         # per axis                              [USER]
    servo_noload_dps: float = 375.0      # 0.16 s / 60 deg                       [USER]
    servo_derate: float = 0.7            # loaded / no-load speed                [PLACE]
    linkage_ratio: float = 1.0           # nozzle deg per servo deg              [PLACE] read from CAD later
    gimbal_tau: float = 0.02             # s, servo position lag                 [PLACE]
    thrust_tau: float = 0.04             # s, valve/needle lag                   [PLACE]
    needle_slew_mm_s: float = 300.0      # mm/s, needle speed limit (physics)    [PLACE]

    # ---- geometry / inertia (one-body model) ----
    tvc_arm_m: float = 0.00654           # effective gimbal arm at 1.5 kg        [CAD, approx] see notes
    pivot_x_off_m: float = -0.00049      # pivot lateral offset from CoM         [CAD]
    scale_inertia_with_mass: bool = True  # I = I_CAD * mass / M_CAD             [CAD]

    # ---- controller ----
    ctrl: str = "PD"                     # "PD" | "SMC"
    smc_lambda: float = 6.0              # 1/s   surface slope
    smc_K: float = 8.0                   # rad/s^2 switching gain
    smc_phi: float = 0.4                 # rad/s boundary layer
    pd_kp: float = 25.0                  # rad/s^2 per rad
    pd_kd: float = 6.0                   # rad/s^2 per rad/s
    decel_margin: float = 1.10           # margin on the braking deceleration planned at ignition
    a_prof: float = 0.0                  # m/s^2 planned braking deceleration (0 = auto from mission)
    k_v: float = 12.0                    # 1/s   velocity-tracking gain
    lead_s: float = 0.02                 # s     guidance look-ahead (compensates thrust lag)
    v_td: float = 0.05                   # m/s target touchdown speed
    h_min: float = 0.0                   # m, floor on distance-to-ground in the guidance law
    lat_gain: float = 1.0                # rad per m/s: lateral-velocity -> tilt command (0 = off)
    thrust_vertical_ff: bool = True      # tilt body to cancel gimbal deflection (keeps thrust vertical)
    lat_tilt_max_deg: float = 10.0
    ctrl_rate_hz: float = 200.0
    servo_cmd_hz: float = 50.0           # gimbal command refresh (hobby servo PWM is ~50 Hz)  [PLACE]
    gimbal_lpf_hz: float = 15.0          # low-pass on the gimbal command (0 = off)           [PLACE]
    latency_s: float = 0.0               # sensing latency (state fed to controller is this old)

    # ---- thrust actuator extras ----
    thrust_dead_s: float = 0.0           # s, valve dead time between command and first thrust   [PLACE] measure from thrust-stand logs
    curve_angles_deg: tuple = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)   # servo angle -> thrust test [USER data, read off the plot; 0 deg point assumed]
    curve_forces_n: tuple = (0.0, 2.7, 5.75, 8.4, 10.7, 16.5, 21.3)
    curve_extrap_deg: float = 0.0        # allow linear extrapolation beyond the last measured angle (0 = clamp)

    # ---- disturbance and position hold ----
    pos_gain: float = 0.3                # rad per m: lateral position -> tilt command (returns the vehicle to x = y = 0)
    disturb_type: str = "none"           # none | force pulse | torque pulse | rate kick
    disturb_t_after_ign: float = 0.25    # s after ignition
    disturb_mag: float = 3.0             # N (force), N*m (torque) or deg/s (rate kick)
    disturb_dur: float = 0.05            # s (pulse types)
    disturb_az_deg: float = 0.0          # direction in the horizontal plane (0 = +x)

    # ---- success thresholds ----
    eps_v: float = 0.10                  # m/s
    eps_tilt_deg: float = 10.0
    eps_lat: float = 0.10                # m/s

    # ---- checkpoints (feet above ground) ----
    checkpoints_m: tuple = (1.5, 1.0, 0.5, 0.1)

    # ---- numerics ----
    dt: float = 0.0005
    t_max: float = 6.0

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ small helpers
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
                     [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]])


def quat_from_axis_angle(axis, ang):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(ang) < 1e-12:
        return np.array([1.0, 0, 0, 0])
    axis = axis / n
    return np.concatenate([[np.cos(ang / 2)], axis * np.sin(ang / 2)])


def clearance(y):
    """Height of the lowest ball's lowest point above the floor (tilt-corrected)."""
    R = quat_to_R(y[6:10])
    return y[2] + float((R[2, :] @ BALL_CENTERS.T).min()) - BALL_R


def foot_offset(q):
    """clearance - sensor altitude, depends on attitude only (>= 0 when tilted).
    The controller can compute this from the IMU quaternion, so it knows how far the
    lowest foot really is from the floor."""
    R = quat_to_R(q)
    return float((R[2, :] @ BALL_CENTERS.T).min()) - BALL_R + H_LEVEL


# ------------------------------------------------------------------ nozzle model
class Nozzle:
    """Needle-throttled convergent-divergent nozzle (physics mode).

    Needle position x runs 0 (throat just sealed) -> stroke (nearly open).
    Annular throat area A_t = pi (R_t^2 - r_n^2),  r_n = (d_closed - x) tan(theta).
    Ideal isentropic nozzle at the fixed exit area, with a Summerfield-type
    separation limit (Pe >= 0.4 Pamb).  Cd scales mass flow only.
    """
    def __init__(self, c: Config):
        g, R, T0, P0 = c.gamma, c.r_gas, c.t0_k, c.p0_pa
        Rt = c.throat_d_mm * 1e-3 / 2
        Ae = np.pi * (c.exit_d_mm * 1e-3 / 2) ** 2
        th = np.radians(c.needle_half_angle_deg)
        stroke = c.needle_stroke_mm * 1e-3
        self.xs = np.linspace(0.0, stroke, 301)
        d_closed = Rt / np.tan(th)
        rn = np.minimum(np.clip(d_closed - self.xs, 0, None) * np.tan(th), Rt)
        At = np.maximum(np.pi * (Rt**2 - rn**2), 1e-3 * np.pi * Rt**2)
        md = c.cd * At * P0 * np.sqrt(g / (R * T0)) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
        eps = Ae / At
        lo, hi = np.ones_like(eps), np.full_like(eps, 15.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f = (1 / mid) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * mid**2)) ** ((g + 1) / (2 * (g - 1)))
            lo = np.where(f < eps, mid, lo)
            hi = np.where(f < eps, hi, mid)
        M = 0.5 * (lo + hi)
        M_sep = np.sqrt(2 / (g - 1) * ((P0 / (0.4 * P_AMB)) ** ((g - 1) / g) - 1))
        M = np.minimum(M, M_sep)
        Pe = P0 * (1 + (g - 1) / 2 * M**2) ** (-g / (g - 1))
        Te = T0 / (1 + (g - 1) / 2 * M**2)
        Ve = M * np.sqrt(g * R * Te)
        Aex = At * (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M**2)) ** ((g + 1) / (2 * (g - 1)))
        F = md * Ve + (Pe - P_AMB) * Aex
        self.F = np.maximum.accumulate(np.maximum(F, 0.0))
        self.md = md
        self.A_ratio_open = float(Ae / At[-1])

    def F_of_x(self, x):
        return float(np.interp(x, self.xs, self.F))

    def x_of_F(self, F):
        return float(np.interp(F, self.F, self.xs))

    def x_cap_for_mdot(self, mdot):
        return float(np.interp(mdot, self.md, self.xs))


# ------------------------------------------------------------------ simulation
IDX_R, IDX_V, IDX_Q, IDX_W = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13)
IDX_DX, IDX_DY, IDX_ACT = 13, 14, 15


def simulate(c: Config) -> dict:
    m = c.mass
    I = I_CAD * (m / M_CAD) if c.scale_inertia_with_mass else I_CAD.copy()
    Iinv = np.linalg.inv(I)
    direct = c.thrust_mode == "direct"
    curve = c.thrust_mode == "curve"
    noz = Nozzle(c) if c.thrust_mode == "physics" else None
    if curve:
        ca = np.array(c.curve_angles_deg, float)
        cf = np.maximum.accumulate(np.array(c.curve_forces_n, float))
        slope_last = (cf[-1] - cf[-2]) / max(ca[-1] - ca[-2], 1e-9)
        ang_max = ca[-1] + max(c.curve_extrap_deg, 0.0)

        def F_of_ang(a):
            a = min(max(a, ca[0]), ang_max)
            return float(np.interp(a, ca, cf)) if a <= ca[-1] else float(cf[-1] + slope_last * (a - ca[-1]))

        def ang_of_F(F):
            if F <= cf[-1]:
                return float(np.interp(F, cf, ca))
            return float(min(ca[-1] + (F - cf[-1]) / max(slope_last, 1e-9), ang_max))

    # --- available thrust ---
    if direct:
        f_avail = c.f_max_direct
        if c.feed_limit_on:
            f_avail = min(f_avail, c.feed_limit_kgs * c.ve_ref)
        act_cap = f_avail
    elif curve:
        act_cap = ang_max
        f_avail = F_of_ang(ang_max)
    else:
        act_cap = noz.xs[-1]
        if c.feed_limit_on:
            act_cap = min(act_cap, noz.x_cap_for_mdot(c.feed_limit_kgs))
        f_avail = noz.F_of_x(act_cap)

    v_ign2 = 2.0 * G * max(c.release_h - c.ignition_h, 0.0)
    a_prof = c.a_prof if c.a_prof > 0 else c.decel_margin * max(v_ign2 - c.v_td**2, 0.0) / (2.0 * max(c.ignition_h, 0.05))
    a_prof = max(a_prof, 0.5)
    gmax = np.radians(c.gimbal_max_deg)
    grate = np.radians(c.servo_noload_dps * c.servo_derate * c.linkage_ratio)
    slew = c.needle_slew_mm_s * 1e-3
    r_eff = np.array([c.pivot_x_off_m, 0.0, c.tvc_arm_m])
    L, rx = c.tvc_arm_m, c.pivot_x_off_m

    ang_rate = c.servo_noload_dps * c.servo_derate        # deg/s, throttle servo (curve mode)

    def thrust_of(a):
        if direct:
            return a
        if curve:
            return F_of_ang(a)
        return noz.F_of_x(a)

    # --- right-hand side ---
    def rhs(y, cmd, powered, dist):
        v, q, w = y[IDX_V], y[IDX_Q], y[IDX_W]
        dx, dy, a = y[IDX_DX], y[IDX_DY], y[IDX_ACT]
        Rm = quat_to_R(q)
        if powered:
            F = thrust_of(a)
            u = np.array([np.tan(dx), np.tan(dy), 1.0])
            Fb = F * u / np.linalg.norm(u)
            acc = Rm @ Fb / m + np.array([0.0, 0.0, -G])
            tau = np.cross(r_eff, Fb)
        else:
            acc = np.array([0.0, 0.0, -G])
            tau = np.zeros(3)
        acc = acc + dist[0] / m              # external disturbance force (world frame)
        tau = tau + dist[1]                  # external disturbance torque (body frame)
        wdot = Iinv @ (tau - np.cross(w, I @ w))
        qdot = 0.5 * quat_mul(q, np.array([0.0, w[0], w[1], w[2]]))
        ddx = np.clip((cmd[0] - dx) / c.gimbal_tau, -grate, grate)
        ddy = np.clip((cmd[1] - dy) / c.gimbal_tau, -grate, grate)
        if direct:
            da = (cmd[2] - a) / c.thrust_tau
        elif curve:
            da = np.clip((cmd[2] - a) / c.thrust_tau, -ang_rate, ang_rate)
        else:
            da = np.clip((cmd[2] - a) / c.thrust_tau, -slew, slew)
        out = np.empty(16)
        out[0:3], out[3:6], out[6:10], out[10:13] = v, acc, qdot, wdot
        out[13], out[14], out[15] = ddx, ddy, da
        return out

    # --- controller (evaluated at ctrl_rate on the possibly-delayed state) ---
    def control(ym, F_act):
        v, q, w = ym[IDX_V], ym[IDX_Q], ym[IDX_W]
        Rm = quat_to_R(q)
        zb = Rm[:, 2]
        h = ym[2] - H_LEVEL + foot_offset(q)      # tilt-corrected height of lowest foot
        # throttle: descent-speed profile  v_ref(h) = sqrt(v_td^2 + 2 a_prof h)
        #   feed-forward = deceleration that follows the profile, plus feedback on speed error
        vd = max(-v[2], 0.0)
        h_eff = max(h - c.lead_s * vd, c.h_min)
        v_ref = np.sqrt(c.v_td**2 + 2.0 * a_prof * h_eff)
        a_cmd = a_prof * vd / v_ref + c.k_v * (vd - v_ref)
        a_cmd = max(a_cmd, -0.9 * G)
        # vertical share of the thrust vector (uses the actual gimbal angles)
        uu = np.array([np.tan(ym[IDX_DX]), np.tan(ym[IDX_DY]), 1.0])
        cz = float((Rm @ (uu / np.linalg.norm(uu)))[2])
        F_cmd = m * (G + a_cmd) / max(cz, 0.5)
        F_cmd = float(np.clip(F_cmd, 0.0, f_avail))
        if direct:
            act_cmd = F_cmd
        elif curve:
            act_cmd = min(ang_of_F(F_cmd), act_cap)
        else:
            act_cmd = min(noz.x_of_F(F_cmd), act_cap)
        # attitude: tilt error (rotation that brings body-z to desired z)
        # desired body-z: tilt so the THRUST vector (not the body axis) points where we want:
        #   - feed-forward: cancel the current gimbal deflection  (thrust_vertical_ff)
        #   - feedback: lateral velocity -> tilt                  (lat_gain)
        z_des = np.array([0.0, 0.0, 1.0])
        if c.thrust_vertical_ff:
            z_des[0] -= np.tan(ym[IDX_DX])
            z_des[1] -= np.tan(ym[IDX_DY])
        if c.lat_gain:
            z_des[0] -= c.lat_gain * v[0]
            z_des[1] -= c.lat_gain * v[1]
        if c.pos_gain:                                # return to the original (x, y) position
            z_des[0] -= c.pos_gain * ym[0]
            z_des[1] -= c.pos_gain * ym[1]
        lim = np.tan(np.radians(c.lat_tilt_max_deg))
        hz = np.hypot(z_des[0], z_des[1])
        if hz > lim:
            z_des[:2] *= lim / hz
        z_des /= np.linalg.norm(z_des)
        e_b = Rm.T @ np.cross(zb, z_des)
        if c.ctrl == "SMC":
            s = w[:2] - c.smc_lambda * e_b[:2]
            alpha = -c.smc_lambda * w[:2] - c.smc_K * np.clip(s / c.smc_phi, -1.0, 1.0)
        else:
            alpha = c.pd_kp * e_b[:2] - c.pd_kd * w[:2]
        tau_des = I @ np.array([alpha[0], alpha[1], 0.0]) + np.cross(w, I @ w)
        Fz = max(F_act, 2.0)
        Fy = -tau_des[0] / L
        Fx = (tau_des[1] + rx * Fz) / L
        dxc = float(np.clip(np.arctan2(Fx, Fz), -gmax, gmax))
        dyc = float(np.clip(np.arctan2(Fy, Fz), -gmax, gmax))
        if F_act < 0.5:
            dxc = dyc = 0.0
        return dxc, dyc, act_cmd, F_cmd

    # --- initial state ---
    z0 = c.release_h + H_LEVEL
    az = np.radians(c.tumble_az_deg)
    w0 = np.array([np.radians(c.tumble_dps) * np.cos(az),
                   np.radians(c.tumble_dps) * np.sin(az),
                   np.radians(c.spin_dps)])
    y = np.zeros(16)
    y[2] = z0
    y[IDX_Q] = quat_from_axis_angle([0, 1, 0], np.radians(c.init_tilt_deg))
    y[IDX_W] = w0

    dt = c.dt
    n_max = int(c.t_max / dt)
    hist = np.zeros((n_max + 2, 16))
    lag_steps = int(round(c.latency_s / dt))
    ctrl_div = max(1, int(round(1.0 / (c.ctrl_rate_hz * dt))))

    rows = []          # time series records
    events, checkpoints = [], []
    pending_cp = sorted(c.checkpoints_m, reverse=True)
    phase = "FREE_FALL"
    cmd = np.zeros(3)
    F_cmd = 0.0
    g_hold = np.zeros(2)
    g_filt = np.zeros(2)
    next_servo_t = 0.0
    dt_ctrl = ctrl_div * dt
    lpf_a = 1.0 - np.exp(-dt_ctrl * 2.0 * np.pi * c.gimbal_lpf_hz) if c.gimbal_lpf_hz > 0 else 1.0
    t_ign = None
    prev_y = y.copy()
    prev_h = y[2] - H_LEVEL
    prev_clr = clearance(y)
    events.append((0.0, f"Release: feet at {c.release_h:.2f} m, tumble {c.tumble_dps:.1f} deg/s"))
    touched = False
    y_end, t_end = y.copy(), 0.0
    act_q = deque()                       # (time, command) history for the valve dead time
    dist_logged = False
    kick_done = False

    def metrics(yy, tt, F_cmd_now):
        Rm = quat_to_R(yy[IDX_Q])
        zb = Rm[:, 2]
        h = yy[2] - H_LEVEL
        vd = max(-yy[5], 0.0)
        F_act = thrust_of(yy[IDX_ACT]) if phase == "BURN" else 0.0
        return dict(
            t=tt, h=h, vz=yy[5], vlat=float(np.hypot(yy[3], yy[4])),
            tilt=float(np.degrees(np.arccos(np.clip(zb[2], -1, 1)))),
            w=float(np.degrees(np.linalg.norm(yy[IDX_W]))),
            F_req=m * (G + vd**2 / (2 * max(h, c.h_min))),
            F_cmd=F_cmd_now, F_act=F_act, F_avail=f_avail,
            dx=float(np.degrees(yy[IDX_DX])), dy=float(np.degrees(yy[IDX_DY])),
            needle_mm=(float(yy[IDX_ACT] * 1e3) if not (direct or curve) else None),
            servo_deg=(float(yy[IDX_ACT]) if curve else None),
        )

    for i in range(n_max):
        t = i * dt
        hist[i] = y
        h = y[2] - H_LEVEL
        clr = clearance(y)

        if i > 0:
            # ignition crossing
            if phase == "FREE_FALL" and h <= c.ignition_h:
                f = (prev_h - c.ignition_h) / max(prev_h - h, 1e-12)
                yi = prev_y + f * (y - prev_y)
                t_ign = t - dt + f * dt
                phase = "BURN"
                mm = metrics(yi, t_ign, 0.0)
                events.append((t_ign, f"Ignition at {c.ignition_h:.2f} m: v={mm['vz']:.2f} m/s, "
                                      f"tilt={mm['tilt']:.1f} deg, rate={mm['w']:.1f} deg/s"))
                ignition_state = mm
            # checkpoints
            for cp in list(pending_cp):
                if prev_h > cp >= h:
                    f = (prev_h - cp) / max(prev_h - h, 1e-12)
                    yc = prev_y + f * (y - prev_y)
                    mm = metrics(yc, t - dt + f * dt, F_cmd)
                    mm["checkpoint_m"] = cp
                    checkpoints.append(mm)
                    events.append((mm["t"], f"Checkpoint {cp:.2f} m: v={mm['vz']:.2f} m/s, "
                                            f"needs {mm['F_req']:.1f} N, thrust {mm['F_act']:.1f} N"))
                    pending_cp.remove(cp)
            # touchdown
            if prev_clr > 0.0 >= clr:
                f = prev_clr / max(prev_clr - clr, 1e-12)
                y_end = prev_y + f * (y - prev_y)
                t_end = t - dt + f * dt
                touched = True
                break

        # controller update
        if phase == "BURN":
            if (i % ctrl_div) == 0:
                ym = hist[max(0, i - lag_steps)]
                dxc, dyc, actc, F_cmd = control(ym, thrust_of(y[IDX_ACT]))
                g_filt = g_filt + lpf_a * (np.array([dxc, dyc]) - g_filt)
                if t + 1e-9 >= next_servo_t:            # servo only sees a new command at its own refresh rate
                    g_hold = g_filt.copy()
                    next_servo_t = t + 1.0 / c.servo_cmd_hz
                if c.thrust_dead_s > 0:                  # valve dead time: the thrust command arrives late
                    act_q.append((t, actc))
                    tgt = t - c.thrust_dead_s
                    while len(act_q) > 1 and act_q[1][0] <= tgt:
                        act_q.popleft()
                    actc_eff = act_q[0][1] if act_q[0][0] <= tgt else 0.0
                else:
                    actc_eff = actc
                cmd = np.array([g_hold[0], g_hold[1], actc_eff])
            powered = True
        else:
            cmd = np.zeros(3)
            F_cmd = 0.0
            powered = False

        mm = metrics(y, t, F_cmd)
        mm.update(x=y[0], y=y[1], z=y[2], phase=phase, clr=clr,
                  zb_x=float(quat_to_R(y[IDX_Q])[0, 2]), zb_y=float(quat_to_R(y[IDX_Q])[1, 2]),
                  q=y[IDX_Q].copy(), wb=y[IDX_W].copy())
        rows.append(mm)

        prev_y, prev_h, prev_clr = y.copy(), h, clr

        # external disturbance (only after ignition)
        dist = (np.zeros(3), np.zeros(3))
        if c.disturb_type != "none" and t_ign is not None:
            t0d = t_ign + c.disturb_t_after_ign
            azd = np.radians(c.disturb_az_deg)
            dvec = np.array([np.cos(azd), np.sin(azd), 0.0])
            if c.disturb_type == "rate kick":
                if (not kick_done) and t >= t0d:
                    y[IDX_W] = y[IDX_W] + np.radians(c.disturb_mag) * dvec
                    kick_done = True
                    events.append((t, f"Disturbance: rate kick {c.disturb_mag:.1f} deg/s"))
            elif t0d <= t < t0d + c.disturb_dur:
                if c.disturb_type == "force pulse":
                    dist = (c.disturb_mag * dvec, np.zeros(3))
                elif c.disturb_type == "torque pulse":
                    dist = (np.zeros(3), c.disturb_mag * dvec)
                if not dist_logged:
                    unit = "N" if c.disturb_type == "force pulse" else "N*m"
                    events.append((t, f"Disturbance: {c.disturb_type} {c.disturb_mag:.2f} {unit} for {c.disturb_dur:.3f} s"))
                    dist_logged = True

        # RK4 step
        k1 = rhs(y, cmd, powered, dist)
        k2 = rhs(y + 0.5 * dt * k1, cmd, powered, dist)
        k3 = rhs(y + 0.5 * dt * k2, cmd, powered, dist)
        k4 = rhs(y + dt * k3, cmd, powered, dist)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[IDX_Q] /= np.linalg.norm(y[IDX_Q])
        if direct:
            y[IDX_ACT] = max(y[IDX_ACT], 0.0)
        elif curve:
            y[IDX_ACT] = float(np.clip(y[IDX_ACT], 0.0, ang_max))
        else:
            y[IDX_ACT] = float(np.clip(y[IDX_ACT], 0.0, noz.xs[-1]))
    else:
        y_end, t_end = y.copy(), n_max * dt

    mm_end = metrics(y_end, t_end, F_cmd)
    # touchdown summary
    td = dict(
        landed=touched, t=t_end, vz=mm_end["vz"], vlat=mm_end["vlat"], tilt=mm_end["tilt"], w=mm_end["w"],
        h_sensor=mm_end["h"], x=float(y_end[0]), y=float(y_end[1]),
    )
    td["pass_v"] = abs(td["vz"]) <= c.eps_v
    td["pass_tilt"] = td["tilt"] <= c.eps_tilt_deg
    td["pass_lat"] = td["vlat"] <= c.eps_lat
    td["soft"] = bool(touched and td["pass_v"] and td["pass_tilt"] and td["pass_lat"])
    events.append((t_end, ("Touchdown" if touched else "NO TOUCHDOWN (time limit)") +
                   f": v_z={td['vz']:.2f} m/s, lateral={td['vlat']:.2f} m/s, tilt={td['tilt']:.1f} deg  ->  "
                   + ("SOFT LANDING" if td["soft"] else "THRESHOLD EXCEEDED")))

    # keep a final row so plots reach touchdown
    mm_end.update(x=float(y_end[0]), y=float(y_end[1]), z=float(y_end[2]), phase="BURN" if phase == "BURN" else phase,
                  clr=0.0, zb_x=float(quat_to_R(y_end[IDX_Q])[0, 2]), zb_y=float(quat_to_R(y_end[IDX_Q])[1, 2]),
                  q=y_end[IDX_Q].copy(), wb=y_end[IDX_W].copy())
    rows.append(mm_end)

    burn = [r for r in rows if r["phase"] == "BURN"]
    g_lim = c.gimbal_max_deg - 0.05
    summary = dict(
        free_fall_s=t_ign if t_ign is not None else float("nan"),
        ignition=ignition_state if t_ign is not None else None,
        f_avail=f_avail, a_prof=a_prof,
        peak_gimbal_deg=max((max(abs(r["dx"]), abs(r["dy"])) for r in burn), default=0.0),
        gimbal_sat_frac=(sum(1 for r in burn if max(abs(r["dx"]), abs(r["dy"])) >= g_lim) / len(burn)) if burn else 0.0,
        peak_thrust=max((r["F_act"] for r in burn), default=0.0),
        min_margin=min((r["F_avail"] / r["F_req"] for r in burn if r["F_req"] > 0), default=float("nan")),
        nozzle_area_ratio_open=(None if (direct or curve) else noz.A_ratio_open),
        f_full_open=(c.f_max_direct if direct else (f_avail if curve else noz.F_of_x(noz.xs[-1]))),
    )
    # disturbance recovery, measured against the same run without the disturbance
    dm = None
    if c.disturb_type != "none" and t_ign is not None:
        base = simulate(replace(c, disturb_type="none"))
        br = base["rows"]
        t0d = t_ign + c.disturb_t_after_ign
        n = min(len(rows), len(br))
        idx = [k for k in range(n) if rows[k]["t"] >= t0d and rows[k]["phase"] == "BURN"]
        if len(idx) > 2:
            dtilt = [abs(rows[k]["tilt"] - br[k]["tilt"]) for k in idx]
            dpos = [float(np.hypot(rows[k]["x"] - br[k]["x"], rows[k]["y"] - br[k]["y"])) for k in idx]
            tol = max(0.5, 0.15 * max(dtilt))
            bad = [j for j, d in enumerate(dtilt) if d > tol]
            if not bad:
                rec = 0.0
            elif bad[-1] >= len(idx) - 1:
                rec = None
            else:
                rec = rows[idx[bad[-1] + 1]]["t"] - t0d
            dm = dict(type=c.disturb_type, t0=t0d, peak_tilt_dev=max(dtilt), peak_pos_dev=max(dpos),
                      tilt_recovery_s=rec, tol=tol, final_pos_err=float(np.hypot(y_end[0], y_end[1])),
                      base_final_pos_err=float(np.hypot(base["touchdown"]["x"], base["touchdown"]["y"])),
                      base_soft=base["touchdown"]["soft"])
    summary["disturb"] = dm
    return dict(config=c, rows=rows, events=sorted(events, key=lambda e: e[0]),
                checkpoints=sorted(checkpoints, key=lambda r: -r["checkpoint_m"]),
                touchdown=td, summary=summary, nozzle=noz)


def run_summary_row(res: dict, label: str = "") -> dict:
    row = _run_summary_row(res, label)
    dm = res["summary"].get("disturb")
    if dm:
        row.update({"disturbance": dm["type"], "peak_tilt_dev_deg": round(dm["peak_tilt_dev"], 1),
                    "final_pos_err_m": round(dm["final_pos_err"], 3)})
    return row


def _run_summary_row(res: dict, label: str = "") -> dict:
    c, td, sm = res["config"], res["touchdown"], res["summary"]
    row = {"run": label, "mass_kg": c.mass, "release_m": c.release_h, "ignition_m": c.ignition_h,
           "tumble_dps": c.tumble_dps, "mode": c.thrust_mode, "Fmax_N": round(sm["f_avail"], 1),
           "ctrl": c.ctrl}
    for cp in res["checkpoints"]:
        k = f"{cp['checkpoint_m']:.2f}m"
        row[f"v@{k}"] = round(cp["vz"], 2)
        row[f"Freq@{k}"] = round(cp["F_req"], 1)
        row[f"margin@{k}"] = round(cp["F_avail"] / cp["F_req"], 2) if cp["F_req"] > 0 else None
    row.update({"td_vz": round(td["vz"], 3), "td_lat": round(td["vlat"], 3), "td_tilt": round(td["tilt"], 1),
                "result": "SOFT" if td["soft"] else ("HARD" if td["landed"] else "NO LANDING")})
    return row


if __name__ == "__main__":
    import time
    t0 = time.time()
    res = simulate(Config())
    print(f"sim time {time.time()-t0:.2f}s")
    for t, s in res["events"]:
        print(f"  t={t:6.3f}s  {s}")
    print(res["summary"])
