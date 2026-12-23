"""
Cold-gas TVC hopper -- descent simulation GUI
Run with:   streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import lander_core as lc
from lander_core import Config, simulate, run_summary_row

st.set_page_config(page_title="Cold-gas hopper | descent sim", layout="wide")

_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}

D = Config()  # defaults

# ======================================================================= sidebar form
st.sidebar.title("Parameters")
st.sidebar.caption("Change values, then press **Run simulation**. "
                   "Tags: [CAD] from Hopper v9, [USER] you gave it, [PLACE] placeholder.")
if st.sidebar.button("Reset all parameters to defaults"):
    for k in [k for k in st.session_state if k.startswith("p_")]:
        del st.session_state[k]
    st.rerun()

with st.sidebar.form("params"):
    run_label = st.text_input("Run label (for the comparison table)", value="", key="p_label")

    with st.expander("Mission", expanded=True):
        mass = st.number_input("Mass (kg)  [USER max budget]", 0.5, 3.0, D.mass, 0.05, key="p_mass")
        release_h = st.number_input("Release height, feet above ground (m)", 0.5, 12.0, D.release_h, 0.1, key="p_rel",
                                    help="Above ~2 m the VL53L0X (2 m range) cannot see the ground - sensor not final.")
        ignition_h = st.number_input("Ignition height, feet above ground (m)", 0.2, 11.0, D.ignition_h, 0.1, key="p_ign")
        tumble = st.number_input("Release tumble rate (deg/s)  [PLACE]", 0.0, 120.0, D.tumble_dps, 1.0, key="p_tum",
                                 help="Unmeasured. Sweep it - it is the biggest unknown in the free-fall phase.")
        tumble_az = st.number_input("Tumble axis direction (deg, 0 = about body x)", 0.0, 360.0, D.tumble_az_deg, 5.0, key="p_taz")
        spin = st.number_input("Spin about thrust axis (deg/s)", 0.0, 120.0, D.spin_dps, 1.0, key="p_spin")
        init_tilt = st.number_input("Initial tilt (deg)", 0.0, 30.0, D.init_tilt_deg, 0.5, key="p_itilt")

    with st.expander("Thrust", expanded=True):
        mode_ui = st.selectbox("Thrust mode", ["direct", "physics", "curve", "pressure fit"], index=0, key="p_mode",
                               help="direct: you set the maximum thrust.  physics: nozzle equations.  "
                                    "curve: your measured servo-angle vs thrust table.  "
                                    "pressure fit: maximum thrust from your measured fit F = 5.41 P - 2.47 (P in bar gauge).")
        f_max = st.number_input("Max thrust, direct mode (N)  [USER redesign target]", 5.0, 120.0, D.f_max_direct, 1.0, key="p_fmax")
        sup_p = st.number_input("Supply pressure, gauge (bar)  [pressure fit]", 0.5, 12.0, 7.0, 0.5, key="p_supp",
                                help="Measured 1 to 3 bar only. Above 3 bar the fit is an extrapolation.")
        sup_band = st.selectbox("Fit band  [pressure fit]", ["nominal", "lower 95% (approx.)", "upper 95% (approx.)"], key="p_band",
                                help="Band half-width read off the plot: about 0.75 N up to 3 bar, then growing about 0.64 N per bar.")
        st.caption("Measured servo angle vs thrust table  [curve mode]")
        curve_df = st.data_editor(pd.DataFrame({"servo angle (deg)": list(D.curve_angles_deg), "thrust (N)": list(D.curve_forces_n)}),
                                  num_rows="dynamic", key="p_curve_df", hide_index=True, **STRETCH)
        curve_ext = st.number_input("Extrapolate beyond the last angle by (deg)  [curve]", 0.0, 60.0, 0.0, 1.0, key="p_cext",
                                    help="0 = clamp at the last measured point (30 deg, 21.3 N).")
        feed_on = st.checkbox("Limit thrust by feed-line mass flow", value=D.feed_limit_on, key="p_feed_on",
                              help="At 40 N the nozzle needs 0.079 kg/s (about 3,900 L/min of free air).")
        feed_lim = st.number_input("Feed-line limit (kg/s)  [PLACE]", 0.005, 0.3, D.feed_limit_kgs, 0.005, format="%.3f", key="p_feed")

    with st.expander("Nozzle (physics mode, redesign pending)"):
        p0_bar = st.number_input("Chamber pressure (bar abs)  [USER 6 bar gauge]", 2.0, 15.0, D.p0_pa / 1e5, 0.05, key="p_p0")
        cd = st.number_input("Discharge coefficient Cd  [PLACE]", 0.5, 1.0, D.cd, 0.01, key="p_cd")
        throat = st.number_input("Throat diameter (mm)  [PLACE]", 3.0, 15.0, D.throat_d_mm, 0.05, key="p_thr")
        exit_d = st.number_input("Exit diameter (mm)  [PLACE]", 4.0, 20.0, D.exit_d_mm, 0.05, key="p_exd")
        n_ang = st.number_input("Needle half-angle (deg)", 2.0, 30.0, D.needle_half_angle_deg, 0.5, key="p_nang")
        stroke = st.number_input("Needle stroke (mm)  [USER]", 5.0, 40.0, D.needle_stroke_mm, 1.0, key="p_strk")

    with st.expander("Actuators (MG996R @ 5 V)"):
        g_max = st.number_input("Gimbal limit (deg per axis)  [USER]", 5.0, 30.0, D.gimbal_max_deg, 0.5, key="p_gmax")
        sv_nl = st.number_input("Servo no-load speed (deg/s)  [USER 0.16 s/60 deg]", 100.0, 900.0, D.servo_noload_dps, 5.0, key="p_svnl")
        sv_dr = st.number_input("Loaded / no-load speed ratio  [PLACE]", 0.2, 1.0, D.servo_derate, 0.05, key="p_svdr")
        link = st.number_input("Linkage ratio (nozzle deg per servo deg)  [PLACE]", 0.2, 3.0, D.linkage_ratio, 0.05, key="p_link")
        g_tau = st.number_input("Gimbal position lag (s)  [PLACE]", 0.002, 0.2, D.gimbal_tau, 0.002, format="%.3f", key="p_gtau")
        t_tau = st.number_input("Thrust (valve/needle) lag (s)  [PLACE]", 0.002, 0.3, D.thrust_tau, 0.002, format="%.3f", key="p_ttau")
        t_dead = st.number_input("Valve dead time (s)  [PLACE]", 0.0, 1.0, D.thrust_dead_s, 0.01, key="p_dead",
                                 help="Delay between the thrust command and any thrust. Measure it from the thrust-stand logs.")
        n_slew = st.number_input("Needle speed limit (mm/s), physics mode  [PLACE]", 20.0, 2000.0, D.needle_slew_mm_s, 10.0, key="p_nslew")

    with st.expander("Vehicle geometry (one-body model)"):
        arm_mm = st.number_input("Effective TVC arm (mm)  [CAD, approx]", 1.0, 20.0, D.tvc_arm_m * 1e3, 0.1, key="p_arm",
                                 help="Pivot-to-CoM is 13.74 mm. Swinging nozzle mass shifts the CoM and cuts the effective "
                                      "arm to about 6.5 mm at 1.5 kg (first-order estimate).")
        off_mm = st.number_input("Pivot lateral offset (mm)  [CAD]", -2.0, 2.0, D.pivot_x_off_m * 1e3, 0.01, key="p_off")
        scale_I = st.checkbox("Scale CAD inertia with mass", value=D.scale_inertia_with_mass, key="p_scaleI")

    with st.expander("Controller"):
        ctrl = st.selectbox("Attitude controller", ["PD", "SMC"], key="p_ctrl")
        lam = st.number_input("SMC surface slope lambda (1/s)", 0.5, 40.0, D.smc_lambda, 0.5, key="p_lam")
        Ksw = st.number_input("SMC switching gain K (rad/s^2)", 0.5, 40.0, D.smc_K, 0.5, key="p_K")
        phi = st.number_input("SMC boundary layer (rad/s)", 0.02, 3.0, D.smc_phi, 0.02, key="p_phi")
        kp = st.number_input("PD Kp (rad/s^2 per rad)", 1.0, 200.0, D.pd_kp, 1.0, key="p_kp")
        kd = st.number_input("PD Kd (rad/s^2 per rad/s)", 0.5, 50.0, D.pd_kd, 0.5, key="p_kd")
        kv = st.number_input("Descent-speed tracking gain (1/s)", 0.5, 60.0, D.k_v, 0.5, key="p_kv")
        lead = st.number_input("Guidance look-ahead (s)", 0.0, 0.2, D.lead_s, 0.005, format="%.3f", key="p_lead")
        v_td = st.number_input("Target touchdown speed (m/s)", 0.0, 0.5, D.v_td, 0.01, key="p_vtd")
        a_prof = st.number_input("Planned braking decel (m/s^2, 0 = auto)", 0.0, 60.0, D.a_prof, 0.5, key="p_aprof")
        dmargin = st.number_input("Braking margin factor (auto mode)", 1.0, 2.0, D.decel_margin, 0.05, key="p_dm")
        lat_gain = st.number_input("Lateral-velocity to tilt gain (rad per m/s)", 0.0, 4.0, D.lat_gain, 0.1, key="p_lat")
        tvff = st.checkbox("Tilt body to keep thrust vertical", value=D.thrust_vertical_ff, key="p_tvff")
        tilt_lim = st.number_input("Max commanded tilt (deg)", 1.0, 25.0, D.lat_tilt_max_deg, 0.5, key="p_tlim")
        c_rate = st.number_input("Control rate (Hz)", 20.0, 2000.0, D.ctrl_rate_hz, 10.0, key="p_crate")
        servo_hz = st.number_input("Servo command refresh (Hz)  [PLACE]", 10.0, 500.0, D.servo_cmd_hz, 5.0, key="p_servohz",
                                   help="Hobby servo PWM is usually about 50 Hz; the gimbal only sees a new command at this rate.")
        lpf = st.number_input("Gimbal command low-pass (Hz, 0 = off)  [PLACE]", 0.0, 200.0, D.gimbal_lpf_hz, 1.0, key="p_lpf",
                              help="Smooths the command so the servo does not buzz. 15 Hz removes most of the jitter at 50 Hz refresh.")
        latency = st.number_input("Sensing latency (ms)  [sensor not final]", 0.0, 200.0, D.latency_s * 1e3, 1.0, key="p_lat_ms")

    with st.expander("Disturbance and position hold"):
        dist_type = st.selectbox("Disturbance", ["none", "force pulse", "torque pulse", "rate kick"], key="p_dtype",
                                 help="Applied after ignition. force: N along the chosen direction. torque: N*m about the chosen axis. rate kick: deg/s added to the body rate.")
        dist_t = st.number_input("Time after ignition (s)", 0.0, 1.5, D.disturb_t_after_ign, 0.05, key="p_dt0")
        dist_mag = st.number_input("Magnitude (N, N*m or deg/s, by type)", 0.0, 200.0, D.disturb_mag, 0.5, key="p_dmag")
        dist_dur = st.number_input("Pulse duration (s)", 0.005, 0.5, D.disturb_dur, 0.005, format="%.3f", key="p_ddur")
        dist_az = st.number_input("Direction in the horizontal plane (deg, 0 = +x)", 0.0, 360.0, D.disturb_az_deg, 15.0, key="p_daz")
        pos_gain = st.number_input("Position-hold gain (rad of tilt per m)", 0.0, 3.0, D.pos_gain, 0.05, key="p_pgain",
                                   help="Tilts the thrust back toward x = y = 0. 0 = no position hold.")

    with st.expander("Checkpoints and pass/fail"):
        cp_text = st.text_input("Checkpoint heights above feet (m, comma separated)", "1.5, 1.0, 0.5, 0.1", key="p_cp")
        eps_v = st.number_input("Max touchdown vertical speed (m/s)", 0.01, 2.0, D.eps_v, 0.01, key="p_ev")
        eps_t = st.number_input("Max touchdown tilt (deg)", 1.0, 45.0, D.eps_tilt_deg, 0.5, key="p_et")
        eps_l = st.number_input("Max touchdown lateral speed (m/s)", 0.01, 2.0, D.eps_lat, 0.01, key="p_el")

    with st.expander("Numerics"):
        dt = st.selectbox("Time step (s)", [0.0005, 0.001, 0.00025], index=0, key="p_dt")
        t_max = st.number_input("Max sim time (s)", 2.0, 20.0, D.t_max, 1.0, key="p_tmax")

    submitted = st.form_submit_button("Run simulation", type="primary", **STRETCH)


def build_config() -> tuple[Config | None, str]:
    try:
        cps = tuple(sorted({float(x) for x in cp_text.replace(";", ",").split(",") if x.strip()}, reverse=True))
    except ValueError:
        return None, "Checkpoint list must be numbers separated by commas."
    if ignition_h >= release_h:
        return None, "Ignition height must be below the release height."
    mode, f_max_eff, fit_note = mode_ui, f_max, ""
    if mode_ui == "pressure fit":
        nominal = 5.41 * sup_p - 2.47
        hw = 0.75 if sup_p <= 3.0 else 0.75 + 0.64 * (sup_p - 3.0)
        f_max_eff = max(1.0, nominal + {"nominal": 0.0, "lower 95% (approx.)": -hw, "upper 95% (approx.)": hw}[sup_band])
        mode = "direct"
        fit_note = (f"Pressure fit: {sup_p:.1f} bar gauge gives {nominal:.1f} N nominal (band about +/-{hw:.1f} N), "
                    f"using {f_max_eff:.1f} N ({sup_band})" + ("; extrapolated beyond 3 bar" if sup_p > 3.0 else ""))
    ang = frc = None
    cdf = curve_df.dropna().sort_values(curve_df.columns[0])
    if mode_ui == "curve":
        if len(cdf) < 2 or cdf.iloc[:, 0].nunique() < 2:
            return None, "The servo-angle table needs at least two different angles."
    if len(cdf) >= 2:
        ang, frc = tuple(float(v) for v in cdf.iloc[:, 0]), tuple(float(v) for v in cdf.iloc[:, 1])
    cfg = Config(
        mass=mass, release_h=release_h, ignition_h=ignition_h, tumble_dps=tumble, tumble_az_deg=tumble_az,
        spin_dps=spin, init_tilt_deg=init_tilt, thrust_mode=mode, f_max_direct=f_max_eff, feed_limit_on=feed_on,
        feed_limit_kgs=feed_lim, p0_pa=p0_bar * 1e5, cd=cd, throat_d_mm=throat, exit_d_mm=exit_d,
        needle_half_angle_deg=n_ang, needle_stroke_mm=stroke, gimbal_max_deg=g_max, servo_noload_dps=sv_nl,
        servo_derate=sv_dr, linkage_ratio=link, gimbal_tau=g_tau, thrust_tau=t_tau, needle_slew_mm_s=n_slew,
        tvc_arm_m=arm_mm * 1e-3, pivot_x_off_m=off_mm * 1e-3, scale_inertia_with_mass=scale_I, ctrl=ctrl,
        smc_lambda=lam, smc_K=Ksw, smc_phi=phi, pd_kp=kp, pd_kd=kd, k_v=kv, lead_s=lead, v_td=v_td,
        a_prof=a_prof, decel_margin=dmargin, lat_gain=lat_gain, thrust_vertical_ff=tvff, lat_tilt_max_deg=tilt_lim,
        ctrl_rate_hz=c_rate, servo_cmd_hz=servo_hz, gimbal_lpf_hz=lpf, latency_s=latency * 1e-3, eps_v=eps_v, eps_tilt_deg=eps_t, eps_lat=eps_l,
        checkpoints_m=cps, dt=float(dt), t_max=t_max, thrust_dead_s=t_dead, curve_extrap_deg=curve_ext,
        pos_gain=pos_gain, disturb_type=dist_type, disturb_t_after_ign=dist_t, disturb_mag=dist_mag,
        disturb_dur=dist_dur, disturb_az_deg=dist_az)
    if ang is not None:
        cfg.curve_angles_deg, cfg.curve_forces_n = ang, frc
    st.session_state["fit_note"] = fit_note
    return cfg, ""


if "history" not in st.session_state:
    st.session_state.history = []
if "run_no" not in st.session_state:
    st.session_state.run_no = 0

if submitted or "res" not in st.session_state:
    cfg, err = build_config()
    if err:
        st.error(err)
    else:
        with st.spinner("Integrating..."):
            res = simulate(cfg)
        st.session_state.run_no += 1
        label = run_label.strip() or f"run {st.session_state.run_no}"
        res["label"] = label
        st.session_state.res = res
        st.session_state.history.append(run_summary_row(res, label))

res = st.session_state.get("res")
if res is None:
    st.stop()
cfg: Config = res["config"]
td, sm = res["touchdown"], res["summary"]
rows = res["rows"]

# ======================================================================= header + verdict
st.title("Cold-gas hopper: descent trajectory simulation")
st.caption(f"Run: **{res['label']}**  |  one-body 6-DOF, quaternion attitude, RK4 at {cfg.dt*1e3:.2f} ms  |  "
           "ideal state feedback unless latency is set  |  placeholders are tagged in the sidebar")

if td["soft"]:
    st.success(f"SOFT LANDING at t = {td['t']:.3f} s")
elif td["landed"]:
    st.error(f"THRESHOLD EXCEEDED at touchdown (t = {td['t']:.3f} s)")
else:
    st.error("NO TOUCHDOWN within the time limit")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Vertical speed", f"{td['vz']:.2f} m/s", f"limit {cfg.eps_v:.2f}", delta_color="off")
c2.metric("Lateral speed", f"{td['vlat']:.2f} m/s", f"limit {cfg.eps_lat:.2f}", delta_color="off")
c3.metric("Tilt", f"{td['tilt']:.1f} deg", f"limit {cfg.eps_tilt_deg:.0f}", delta_color="off")
c4.metric("Free fall", f"{sm['free_fall_s']:.3f} s")
c5.metric("Peak thrust", f"{sm['peak_thrust']:.1f} N", f"available {sm['f_avail']:.1f}", delta_color="off")
chk = [("vertical speed", td["pass_v"]), ("tilt", td["pass_tilt"]), ("lateral speed", td["pass_lat"])]
st.caption("Pass/fail:  " + "   ".join(f"{'PASS' if ok else 'FAIL'} {n}" for n, ok in chk))

if sm["ignition"] is not None:
    ig = sm["ignition"]
    st.caption(f"At ignition ({cfg.ignition_h:.2f} m): speed {abs(ig['vz']):.2f} m/s, tilt {ig['tilt']:.1f} deg, "
               f"rate {ig['w']:.1f} deg/s, thrust needed to stop {ig['F_req']:.1f} N.")
if st.session_state.get("fit_note"):
    st.caption(st.session_state["fit_note"])
dm = sm.get("disturb")
if dm:
    st.subheader("Disturbance recovery (compared with the same run without the disturbance)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Peak tilt excursion", f"{dm['peak_tilt_dev']:.1f} deg")
    d2.metric("Peak lateral displacement", f"{dm['peak_pos_dev']:.2f} m")
    d3.metric("Tilt back to normal after", "not before touchdown" if dm["tilt_recovery_s"] is None else f"{dm['tilt_recovery_s']:.2f} s")
    d4.metric("Final position error from start (x, y = 0)", f"{dm['final_pos_err']:.3f} m", f"undisturbed {dm['base_final_pos_err']:.3f} m", delta_color="off")
    st.caption(f"{dm['type']} at t = {dm['t0']:.2f} s. Recovery means the tilt is within {dm['tol']:.1f} deg of the undisturbed run.")
elif cfg.disturb_type != "none":
    st.caption("The disturbance would arrive after touchdown or before ignition, so nothing was applied.")
warn = []
if sm["min_margin"] < 1.1:
    warn.append(f"Thrust margin is thin: available/needed dips to {sm['min_margin']:.2f}.")
if sm["gimbal_sat_frac"] > 0.1:
    warn.append(f"Gimbal sits at its limit for {sm['gimbal_sat_frac']*100:.0f}% of the burn: attitude authority is the bottleneck.")
if cfg.release_h > 2.0:
    warn.append("Release above 2 m is beyond the VL53L0X range (sensor not final).")
for w in warn:
    st.warning(w)


# ======================================================================= plotting helpers
def series(key):
    return np.array([r[key] for r in rows], dtype=float)


def timeseries_figure():
    t = series("t")
    ph = np.array([r["phase"] for r in rows])
    t_ign = sm["free_fall_s"]
    has_act = cfg.thrust_mode in ("physics", "curve")
    n_rows = 5 + (1 if has_act else 0) + 1
    titles = ["Feet altitude (m)", "Speeds (m/s)", "Attitude (deg, deg/s)", "Thrust (N)", "Gimbal deflection (deg)"]
    if has_act:
        titles.append("Needle position (mm)" if cfg.thrust_mode == "physics" else "Throttle servo angle (deg)")
    titles.append("Lateral position, start = 0 (m)")
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.035, subplot_titles=titles)
    fig.add_trace(go.Scatter(x=t, y=series("h"), name="altitude", line=dict(color="#1f77b4")), 1, 1)
    fig.add_hline(y=cfg.ignition_h, line_dash="dot", line_color="gray", row=1, col=1)
    for cp in res["checkpoints"]:
        fig.add_trace(go.Scatter(x=[cp["t"]], y=[cp["checkpoint_m"]], mode="markers", marker=dict(size=9, color="#d62728"),
                                 name=f"{cp['checkpoint_m']:.2f} m", showlegend=False,
                                 hovertemplate=f"checkpoint {cp['checkpoint_m']:.2f} m<br>t=%{{x:.3f}} s<br>"
                                               f"v={cp['vz']:.2f} m/s<br>needs {cp['F_req']:.1f} N<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=series("vz"), name="vertical", line=dict(color="#ff7f0e")), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=series("vlat"), name="lateral", line=dict(color="#9467bd")), 2, 1)
    tilt = series("tilt")
    fig.add_trace(go.Scatter(x=t, y=tilt, name="tilt (deg)", line=dict(color="#2ca02c")), 3, 1)
    fig.add_trace(go.Scatter(x=t, y=series("w"), name="rate |w| (deg/s)", line=dict(color="#8c564b", dash="dot")), 3, 1)
    burn = ph == "BURN"
    fig.add_trace(go.Scatter(x=t, y=np.where(burn, series("F_cmd"), np.nan), name="commanded", line=dict(color="#17becf", dash="dot")), 4, 1)
    fig.add_trace(go.Scatter(x=t, y=np.where(burn, series("F_act"), np.nan), name="actual", line=dict(color="#d62728")), 4, 1)
    fig.add_trace(go.Scatter(x=t, y=np.where(burn, series("F_req"), np.nan), name="needed to stop", line=dict(color="#7f7f7f")), 4, 1)
    fig.add_hline(y=sm["f_avail"], line_dash="dash", line_color="#bcbd22", row=4, col=1)
    fig.add_trace(go.Scatter(x=t, y=series("dx"), name="gimbal x", line=dict(color="#e377c2")), 5, 1)
    fig.add_trace(go.Scatter(x=t, y=series("dy"), name="gimbal y", line=dict(color="#17becf")), 5, 1)
    for s_ in (cfg.gimbal_max_deg, -cfg.gimbal_max_deg):
        fig.add_hline(y=s_, line_dash="dash", line_color="gray", row=5, col=1)
    if has_act:
        key_ = "needle_mm" if cfg.thrust_mode == "physics" else "servo_deg"
        nd = [np.nan if r[key_] is None else r[key_] for r in rows]
        fig.add_trace(go.Scatter(x=t, y=np.where(burn, nd, np.nan), name="throttle actuator", line=dict(color="#1f77b4")), 6, 1)
    fig.add_trace(go.Scatter(x=t, y=series("x"), name="x position", line=dict(color="#d62728")), n_rows, 1)
    fig.add_trace(go.Scatter(x=t, y=series("y"), name="y position", line=dict(color="#2ca02c")), n_rows, 1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", row=n_rows, col=1)
    if sm.get("disturb"):
        fig.add_vline(x=sm["disturb"]["t0"], line_dash="dot", line_color="#d62728", row="all", col="all")
    if not np.isnan(t_ign):
        for r_ in range(1, n_rows + 1):
            fig.add_vrect(x0=t_ign, x1=td["t"], fillcolor="orange", opacity=0.07, line_width=0, row=r_, col=1)
    fig.update_xaxes(title_text="time (s)", row=n_rows, col=1)
    fig.update_layout(height=250 * n_rows, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.04),
                      hovermode="x unified")
    return fig


def animation_figure(plane: str, view: str):
    t = series("t"); z = series("z"); xs = series("x"); ys = series("y")
    h = series("h")
    if plane == "Auto":
        plane = "XZ" if np.abs(series("zb_x")).max() >= np.abs(series("zb_y")).max() else "YZ"
    pi = 0 if plane == "XZ" else 1
    lat = xs if pi == 0 else ys
    n = len(rows)
    step = max(1, int(round(0.01 / cfg.dt)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    if view.startswith("Landing"):
        idx = [i for i in idx if h[i] <= 1.0] or idx
        if idx[0] > 0:
            idx = [idx[0]] + idx
    q_all = np.array([r["q"] for r in rows])
    dxs = np.radians(series("dx")); dys = np.radians(series("dy")); Fa = series("F_act")

    def geom(i):
        Rm = lc.quat_to_R(q_all[i]); r = np.array([xs[i], ys[i], z[i]])
        top = r + Rm @ np.array([0, 0, lc.TOP_Z]); exitp = r + Rm @ np.array([0, 0, lc.NOZZLE_EXIT_Z])
        balls = (Rm @ lc.BALL_CENTERS.T).T + r
        u = np.array([np.tan(dxs[i]), np.tan(dys[i]), 1.0]); u /= np.linalg.norm(u)
        plume_end = exitp - (Rm @ u) * (Fa[i] / max(sm["f_avail"], 1.0)) * 0.30
        if plume_end[2] < 0.0 < exitp[2]:                      # do not draw the exhaust through the floor
            plume_end = exitp + (plume_end - exitp) * (exitp[2] / (exitp[2] - plume_end[2]))
        lx, lz = [], []
        for k, b in enumerate(balls):
            att = r + Rm @ np.array([0, 0, -0.02 if k < 4 else 0.02])
            lx += [att[pi], b[pi], None]; lz += [att[2], b[2], None]
        return dict(axis=([top[pi], exitp[pi]], [top[2], exitp[2]]),
                    low=(balls[:4, pi], balls[:4, 2]), up=(balls[4:, pi], balls[4:, 2]),
                    legs=(lx, lz), plume=([exitp[pi], plume_end[pi]], [exitp[2], plume_end[2]]),
                    com=([r[pi]], [r[2]]))

    g0 = geom(idx[0])
    span = max(0.6, 1.3 * np.abs(lat).max() + 0.35)
    zmax = (z[idx[0]] + 0.3) if not view.startswith("Landing") else (1.0 + lc.H_LEVEL + 0.2)
    ground = go.Scatter(x=[-span, span], y=[0, 0], mode="lines", line=dict(color="#555", width=3), showlegend=False, hoverinfo="skip")
    path = go.Scatter(x=lat[idx], y=z[idx], mode="lines", line=dict(color="#aaa", dash="dot", width=1), name="CoM path", hoverinfo="skip")
    traces = [
        ground, path,
        go.Scatter(x=g0["legs"][0], y=g0["legs"][1], mode="lines", line=dict(color="#888", width=2), name="frame", hoverinfo="skip"),
        go.Scatter(x=g0["axis"][0], y=g0["axis"][1], mode="lines", line=dict(color="#222", width=5), name="body axis", hoverinfo="skip"),
        go.Scatter(x=g0["up"][0], y=g0["up"][1], mode="markers", marker=dict(size=13, color="#bbb", line=dict(width=1, color="#666")), name="upper balls", hoverinfo="skip"),
        go.Scatter(x=g0["low"][0], y=g0["low"][1], mode="markers", marker=dict(size=13, color="#1f77b4", line=dict(width=1, color="#124")), name="feet", hoverinfo="skip"),
        go.Scatter(x=g0["plume"][0], y=g0["plume"][1], mode="lines", line=dict(color="#ff7f0e", width=7), name="exhaust", hoverinfo="skip"),
        go.Scatter(x=g0["com"][0], y=g0["com"][1], mode="markers", marker=dict(size=9, color="red", symbol="x"), name="CoM", hoverinfo="skip"),
    ]
    frames = []
    for i in idx:
        g = geom(i)
        title = (f"t = {t[i]:.3f} s | {rows[i]['phase']} | feet {h[i]:.2f} m | v = {series('vz')[i]:.2f} m/s | "
                 f"tilt {series('tilt')[i]:.1f} deg | thrust {Fa[i]:.1f} N | gimbal ({np.degrees(dxs[i]):.1f}, {np.degrees(dys[i]):.1f}) deg")
        frames.append(go.Frame(name=f"{i}", traces=[2, 3, 4, 5, 6, 7], layout=go.Layout(title_text=title), data=[
            go.Scatter(x=g["legs"][0], y=g["legs"][1]), go.Scatter(x=g["axis"][0], y=g["axis"][1]),
            go.Scatter(x=g["up"][0], y=g["up"][1]), go.Scatter(x=g["low"][0], y=g["low"][1]),
            go.Scatter(x=g["plume"][0], y=g["plume"][1]), go.Scatter(x=g["com"][0], y=g["com"][1])]))
    dur = 40          # ms per frame (each frame is 10 ms of simulated time, so 0.25x real time)
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title_text="press Play", height=720 if not view.startswith("Landing") else 640,
        xaxis=dict(range=[-span, span], title=f"{'x' if pi == 0 else 'y'} (m)", constrain="domain"),
        yaxis=dict(range=[-0.08, zmax], title="height (m)", scaleanchor="x", scaleratio=1),
        margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.02, xanchor="left", yanchor="top", buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=dur, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
            dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, y=-0.02, x=0.18, len=0.8, currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label="", args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for f in frames])])
    return fig


def animation_figure_3d(view: str, camera: str):
    t = series("t"); z = series("z"); xs = series("x"); ys = series("y"); h = series("h")
    n = len(rows)
    step = max(1, int(round(0.01 / cfg.dt)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    close = view.startswith("Landing")
    if close:
        idx = [i for i in idx if h[i] <= 1.0] or idx
    q_all = np.array([r["q"] for r in rows])
    dxs = np.radians(series("dx")); dys = np.radians(series("dy")); Fa = series("F_act")
    BC = lc.BALL_CENTERS

    def join(segs):
        X, Y, Z = [], [], []
        for a, b in segs:
            X += [a[0], b[0], None]; Y += [a[1], b[1], None]; Z += [a[2], b[2], None]
        return X, Y, Z

    def geom(i):
        Rm = lc.quat_to_R(q_all[i]); r = np.array([xs[i], ys[i], z[i]])
        top = r + Rm @ np.array([0, 0, lc.TOP_Z]); exitp = r + Rm @ np.array([0, 0, lc.NOZZLE_EXIT_Z])
        balls = (Rm @ BC.T).T + r
        u = np.array([np.tan(dxs[i]), np.tan(dys[i]), 1.0]); u /= np.linalg.norm(u)
        plume_end = exitp - (Rm @ u) * (Fa[i] / max(sm["f_avail"], 1.0)) * 0.30
        if plume_end[2] < 0.0 < exitp[2]:                      # do not draw the exhaust through the floor
            plume_end = exitp + (plume_end - exitp) * (exitp[2] / (exitp[2] - plume_end[2]))
        lo, up = [0, 1, 3, 2, 0], [4, 5, 7, 6, 4]
        cage = [(balls[a], balls[b]) for a, b in zip(lo[:-1], lo[1:])]
        cage += [(balls[a], balls[b]) for a, b in zip(up[:-1], up[1:])]
        cage += [(balls[k], balls[k + 4]) for k in range(4)]
        legs = [(r + Rm @ np.array([0, 0, -0.02 if k < 4 else 0.02]), balls[k]) for k in range(8)]
        return dict(cage=join(cage), legs=join(legs), axis=join([(top, exitp)]),
                    up=(balls[4:, 0], balls[4:, 1], balls[4:, 2]), low=(balls[:4, 0], balls[:4, 1], balls[:4, 2]),
                    plume=join([(exitp, plume_end)]), com=([r[0]], [r[1]], [r[2]]),
                    drop=join([(r, np.array([r[0], r[1], 0.0]))]))

    g0 = geom(idx[0])
    span = max(0.6, 1.3 * max(np.abs(xs).max(), np.abs(ys).max()) + 0.35)
    zmax = (1.0 + lc.H_LEVEL + 0.2) if close else (z[idx[0]] + 0.3)
    c = max(1.0, zmax / (2 * span))
    eyes = {"Isometric": dict(x=1.4 * c, y=-1.4 * c, z=0.7 * c), "Front": dict(x=0.0, y=-1.9 * c, z=0.25 * c),
            "Side": dict(x=1.9 * c, y=0.0, z=0.25 * c), "Top": dict(x=0.0, y=-0.02, z=2.4 * c)}
    gray = [[0, "#8d99a6"], [1, "#8d99a6"]]
    traces = [
        go.Surface(x=[-span, span], y=[-span, span], z=[[0, 0], [0, 0]], showscale=False, opacity=0.35, colorscale=gray, hoverinfo="skip"),
        go.Scatter3d(x=xs[idx], y=ys[idx], z=z[idx], mode="lines", line=dict(color="#999", dash="dot", width=3), hoverinfo="skip"),
        go.Scatter3d(x=g0["cage"][0], y=g0["cage"][1], z=g0["cage"][2], mode="lines", line=dict(color="#555", width=4), hoverinfo="skip"),
        go.Scatter3d(x=g0["legs"][0], y=g0["legs"][1], z=g0["legs"][2], mode="lines", line=dict(color="#888", width=3), hoverinfo="skip"),
        go.Scatter3d(x=g0["axis"][0], y=g0["axis"][1], z=g0["axis"][2], mode="lines", line=dict(color="#111", width=9), hoverinfo="skip"),
        go.Scatter3d(x=g0["up"][0], y=g0["up"][1], z=g0["up"][2], mode="markers", marker=dict(size=7, color="#bbb", line=dict(width=1, color="#666")), hoverinfo="skip"),
        go.Scatter3d(x=g0["low"][0], y=g0["low"][1], z=g0["low"][2], mode="markers", marker=dict(size=8, color="#1f77b4", line=dict(width=1, color="#124")), hoverinfo="skip"),
        go.Scatter3d(x=g0["plume"][0], y=g0["plume"][1], z=g0["plume"][2], mode="lines", line=dict(color="#ff7f0e", width=10), hoverinfo="skip"),
        go.Scatter3d(x=g0["com"][0], y=g0["com"][1], z=g0["com"][2], mode="markers", marker=dict(size=5, color="red", symbol="x"), hoverinfo="skip"),
        go.Scatter3d(x=g0["drop"][0], y=g0["drop"][1], z=g0["drop"][2], mode="lines", line=dict(color="#c44", dash="dot", width=3), hoverinfo="skip"),
    ]
    frames = []
    for i in idx:
        g = geom(i)
        title = (f"t = {t[i]:.3f} s | {rows[i]['phase']} | feet {h[i]:.2f} m | v = {series('vz')[i]:.2f} m/s | "
                 f"tilt {series('tilt')[i]:.1f} deg | thrust {Fa[i]:.1f} N | gimbal ({np.degrees(dxs[i]):.1f}, {np.degrees(dys[i]):.1f}) deg")
        frames.append(go.Frame(name=f"{i}", traces=[2, 3, 4, 5, 6, 7, 8, 9], layout=go.Layout(title_text=title), data=[
            go.Scatter3d(x=g[k][0], y=g[k][1], z=g[k][2]) for k in ("cage", "legs", "axis", "up", "low", "plume", "com", "drop")]))
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title_text="press Play, drag to orbit, scroll to zoom", height=760, margin=dict(l=0, r=0, t=50, b=0), showlegend=False,
        scene=dict(xaxis=dict(range=[-span, span], title="x (m)"), yaxis=dict(range=[-span, span], title="y (m)"),
                   zaxis=dict(range=[0, zmax], title="height (m)"), aspectmode="data", camera=dict(eye=eyes[camera])),
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.02, xanchor="left", yanchor="bottom", buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=40, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
            dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, y=0.0, x=0.18, len=0.8, currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label="", args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for f in frames])])
    return fig


def checkpoint_table() -> pd.DataFrame:
    out = []
    for cp in res["checkpoints"]:
        out.append({"feet altitude (m)": cp["checkpoint_m"], "time (s)": round(cp["t"], 3),
                    "vertical speed (m/s)": round(cp["vz"], 2), "lateral speed (m/s)": round(cp["vlat"], 2),
                    "tilt (deg)": round(cp["tilt"], 1), "rate (deg/s)": round(cp["w"], 1),
                    "thrust needed to stop (N)": round(cp["F_req"], 1), "thrust commanded (N)": round(cp["F_cmd"], 1),
                    "thrust actual (N)": round(cp["F_act"], 1), "thrust available (N)": round(cp["F_avail"], 1),
                    "margin (avail/needed)": round(cp["F_avail"] / cp["F_req"], 2) if cp["F_req"] > 0 else None,
                    "gimbal x/y (deg)": f"{cp['dx']:.1f} / {cp['dy']:.1f}",
                    "needle (mm)": None if cp["needle_mm"] is None else round(cp["needle_mm"], 1)})
    return pd.DataFrame(out)


def timeseries_dataframe() -> pd.DataFrame:
    keys = ["t", "phase", "h", "clr", "x", "y", "z", "vz", "vlat", "tilt", "w", "F_cmd", "F_act", "F_req", "dx", "dy", "needle_mm"]
    return pd.DataFrame([{k: r.get(k) for k in keys} for r in rows])


# ======================================================================= tabs
tab_anim, tab_ts, tab_cp, tab_cmp, tab_sw, tab_notes = st.tabs(
    ["Trajectory animation", "Time histories", "Checkpoints and events", "Run comparison", "Parameter sweep", "Model notes"])

with tab_anim:
    mode3d = st.radio("Animation", ["3D", "2D side view"], horizontal=True, key="v_mode")
    a1, a2 = st.columns(2)
    view = a2.selectbox("View", ["Full descent", "Landing close-up (last 1 m)"], key="v_view")
    if mode3d == "3D":
        cam = a1.selectbox("Camera", ["Isometric", "Front", "Side", "Top"], key="v_cam")
        st.plotly_chart(animation_figure_3d(view, cam), **STRETCH)
        st.caption("Drag to orbit, scroll to zoom, double-click to reset the view. Blue = lower balls (feet), grey = upper balls, "
                   "orange = exhaust (length scales with thrust), red x = CoM, dotted red line = height above the floor.")
    else:
        plane = a1.selectbox("Side-view plane", ["Auto", "XZ", "YZ"], key="v_plane")
        st.plotly_chart(animation_figure(plane, view), **STRETCH)
        st.caption("Schematic frame drawn from the CAD ball positions: blue = lower balls (feet), grey = upper balls, "
                   "orange = exhaust (length scales with thrust), red x = CoM.")

with tab_ts:
    st.plotly_chart(timeseries_figure(), **STRETCH)
    st.download_button("Download time series (CSV)", timeseries_dataframe().to_csv(index=False).encode(),
                       file_name="descent_timeseries.csv", mime="text/csv")

with tab_cp:
    st.subheader("Checkpoints (feet above ground)")
    cdf = checkpoint_table()
    if len(cdf):
        st.dataframe(cdf, hide_index=True, **STRETCH)
    else:
        st.info("No checkpoint was crossed during the burn.")
    st.subheader("Event log")
    st.dataframe(pd.DataFrame([{"t (s)": round(t_, 3), "event": s_} for t_, s_ in res["events"]]), hide_index=True, **STRETCH)

with tab_cmp:
    st.caption("Every run you press is added here, so you can compare mass, thrust, heights and tumble side by side.")
    hdf = pd.DataFrame(st.session_state.history)
    st.dataframe(hdf, hide_index=True, **STRETCH)
    b1, b2 = st.columns(2)
    b1.download_button("Download comparison (CSV)", hdf.to_csv(index=False).encode(), file_name="run_comparison.csv", mime="text/csv")
    if b2.button("Clear comparison table"):
        st.session_state.history = []
        st.rerun()

with tab_sw:
    st.caption("Runs the current sidebar settings repeatedly while one parameter is varied.")
    SW = {"Release tumble (deg/s)": ("tumble_dps", 0.0, 20.0), "Mass (kg)": ("mass", 1.0, 2.0),
          "Max thrust, direct (N)": ("f_max_direct", 30.0, 50.0), "Effective TVC arm (m)": ("tvc_arm_m", 0.004, 0.0137),
          "Ignition height (m)": ("ignition_h", 1.0, 3.0), "Thrust lag (s)": ("thrust_tau", 0.01, 0.1),
          "Sensing latency (s)": ("latency_s", 0.0, 0.06), "Valve dead time (s)": ("thrust_dead_s", 0.0, 0.2),
          "Disturbance magnitude": ("disturb_mag", 0.0, 10.0), "Discharge coefficient": ("cd", 0.6, 1.0)}
    s1, s2, s3, s4 = st.columns(4)
    pname = s1.selectbox("Parameter", list(SW), key="sw_p")
    fld, d0, d1 = SW[pname]
    lo = s2.number_input("From", value=float(d0), format="%.4f", key=f"sw_lo_{fld}")
    hi = s3.number_input("To", value=float(d1), format="%.4f", key=f"sw_hi_{fld}")
    npts = s4.number_input("Points", 2, 15, 7, 1, key="sw_n")
    if st.button("Run sweep"):
        base, err = build_config()
        if err:
            st.error(err)
        else:
            vals = np.linspace(lo, hi, int(npts)); recs = []
            bar = st.progress(0.0)
            for k, v in enumerate(vals):
                kw = base.to_dict(); kw[fld] = float(v); kw["checkpoints_m"] = tuple(base.checkpoints_m)
                r_ = simulate(Config(**kw)); tdv = r_["touchdown"]
                recs.append({pname: round(float(v), 4), "result": "SOFT" if tdv["soft"] else ("HARD" if tdv["landed"] else "NO LANDING"),
                             "vz (m/s)": round(tdv["vz"], 3), "lateral (m/s)": round(tdv["vlat"], 3), "tilt (deg)": round(tdv["tilt"], 1),
                             "min thrust margin": round(r_["summary"]["min_margin"], 2)})
                bar.progress((k + 1) / len(vals))
            st.session_state.sweep = pd.DataFrame(recs)
    if "sweep" in st.session_state:
        sdf = st.session_state.sweep
        st.dataframe(sdf, hide_index=True, **STRETCH)
        xcol = sdf.columns[0]
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=sdf[xcol], y=sdf["vz (m/s)"].abs(), name="|vertical|", mode="lines+markers"))
        f2.add_trace(go.Scatter(x=sdf[xcol], y=sdf["lateral (m/s)"], name="lateral", mode="lines+markers"))
        f2.add_hline(y=cfg.eps_v, line_dash="dash", line_color="gray")
        f2.update_layout(height=320, xaxis_title=xcol, yaxis_title="touchdown speed (m/s)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(f2, **STRETCH)

with tab_notes:
    st.markdown(f"""
**Frames.** Body origin at the CoM; model axes x = Fusion X, y = -Fusion Z, z = Fusion Y (thrust axis, up).
Altitude means *feet above ground* with the sensor zeroed while standing level, so CoM height = altitude + {lc.H_LEVEL:.3f} m.
The run ends at the first real foot contact, found from the 8 CAD ball positions, so tilt makes contact happen earlier.

**Equations integrated** (RK4):  m a = R F_body + m g;  I w_dot + w x (I w) = r x F_body;  q_dot = 1/2 q (x) [0, w].
F_body = F (tan dx, tan dy, 1)/norm;  r = (pivot offset, 0, effective arm).  Gimbal and thrust are rate-limited first-order actuators.

**Thrust.** Direct mode uses your maximum thrust.  Physics mode uses choked flow through the needle-throttled throat,
isentropic expansion to the fixed exit area, and a Summerfield separation limit; Cd scales mass flow only.

**Guidance.** Descent-speed profile v_ref = sqrt(v_td^2 + 2 a_prof h) with feed-forward plus speed feedback and a short look-ahead
for thrust lag.  Height used is the tilt-corrected clearance of the lowest foot.  **Attitude:** PD (default) or sliding-mode on the tilt error, with the gimbal command low-passed and refreshed at the servo rate,
plus a lateral-velocity loop and a feed-forward that tilts the body so the thrust vector stays vertical.

**Known limits.** One-body model: the swinging nozzle mass is lumped into the effective TVC arm (tunable).  No aerodynamic drag, no hose force,
ideal sensing unless latency is set, Cd and nozzle are interim, release tumble is unmeasured, and no behaviour after first contact is modelled.
Free-fall check: simulated 0.6386 s and 6.264 m/s from 2 m of drop match the closed form.
""")
