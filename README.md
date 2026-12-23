# Cold-gas hopper - descent simulation

    pip install -r requirements.txt
    streamlit run app.py            # GUI
    python lander_core.py           # console run of the default scenario

Files
- `lander_core.py` - physics, nozzle model, guidance + attitude controller, checkpoint logging (NumPy only)
- `app.py`         - Streamlit GUI: sidebar parameters, animation, time histories, checkpoints, run comparison, sweeps
- Everything tunable is a field of `Config` in `lander_core.py` (and a widget in the sidebar).

Conventions
- Body origin = CoM. Model axes: x = Fusion X, y = -Fusion Z, z = Fusion Y (thrust axis, up).
- Altitude = feet above ground, sensor zeroed standing level (CoM height = altitude + 0.211 m).
- The run ends at the first real foot contact (8 CAD ball positions, tilt-corrected).

Parameter status
- [CAD] Hopper v9: inertia (scaled to mass), CoM, pivot position, ball positions, needle shape of the OLD nozzle
- [USER] mass 1.5 kg, 6 bar gauge, +/-15 deg gimbal, MG996R 0.16 s/60 deg, 40 N target, 20 mm needle stroke, heights
- [PLACE] release tumble, Cd, throat/exit diameters (nozzle redesign pending), thrust and gimbal lags, servo derate,
  linkage ratio, effective TVC arm (6.54 mm), servo command refresh (50 Hz) and command filter (15 Hz), feed-line limit, sensing latency (0 = ideal)

Results from placeholder runs are pipeline validation, not hardware predictions.
