"""
Synthetic auxiliary-load generator for a PGM smelter power factor project.

Produces 1-minute kW and kvar data over the Eskom high-demand season
(1 June - 31 August 2026, the only months the reactive energy charge applies) for the smelter's auxiliary machinery
(the furnace itself is deliberately NOT modelled).

Core modelling idea
-------------------
Reactive power is driven by whether a machine is ENERGISED, not by how hard
it works:
    running  -> kvar ~ Q0 (magnetising kvar)   [+ optional small load term]
    stopped  -> kvar = 0
    starting -> short spike above Q0 (inrush)
Real power (kW) does follow load, which is why PF still shifts with load.

IMPORTANT: every number below is a GENERIC, ILLUSTRATIVE ASSUMPTION. It is
not taken from any real plant. Change them freely.

Limitations (state these in your README):
  * 1-minute resolution averages away the true seconds-long inrush, so the
    inrush multipliers are "minute-averaged" values.
  * Supply voltage variation is ignored.
  * The load-dependence of kvar is switched off (load_dep = 0) by default.
  * A forecaster trained on this data learns this simulator's rules; results
    show the method works, not how it would perform on a real plant.

Outputs
-------
  data/plant_load.csv : timestamp, total_kw, total_kvar, total_kva, pf,
                   n_units_on, and one <unit>_on (0/1) column per unit
  data/events.csv     : scheduled events (matte taps, slag taps, planned maintenance)
"""
from dataclasses import dataclass

import os

import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)  # run from the repo root

SEED = 42
DAYS = 92                    # 1 Jun - 31 Aug 2026 = Eskom high-demand season
START = "2026-06-01 00:00"  # a Monday, so day-of-week 0 = Monday

rng = np.random.default_rng(SEED)
T = DAYS * 1440
t_idx = np.arange(T)
hour = (t_idx // 60) % 24
is_day = (hour >= 6) & (hour < 18)


# ----------------------------------------------------------------------
# Unit definitions (illustrative values)
# ----------------------------------------------------------------------
@dataclass
class Unit:
    name: str
    kw: float            # typical running kW
    q0: float            # magnetising kvar while energised
    inrush_mult: float   # minute-averaged kvar multiplier in start window
    inrush_min: int      # minutes the start window lasts
    load_dep: float = 0.0  # 0 = kvar independent of load; >0 adds a load term


UNITS = {
    "flash_dryer":        Unit("flash_dryer",        450, 300, 2.0, 1),
    "compressor":         Unit("compressor",         250, 150, 3.0, 1),
    "esp":                Unit("esp",                200, 150, 1.0, 1),
    "ct_fan_1":           Unit("ct_fan_1",            55,  40, 3.0, 1),
    "ct_fan_2":           Unit("ct_fan_2",            55,  40, 3.0, 1),
    "ct_fan_3":           Unit("ct_fan_3",            55,  40, 3.0, 1),
    "ct_fan_4":           Unit("ct_fan_4",            55,  40, 3.0, 1),
    "fcw_pump_a":         Unit("fcw_pump_a",         110,  75, 3.0, 1),
    "fcw_pump_b":         Unit("fcw_pump_b",         110,  75, 3.0, 1),
    "matte_crane":        Unit("matte_crane",         90,  60, 2.0, 1),
    "primary_crusher":    Unit("primary_crusher",    355, 230, 3.5, 2),
    "secondary_crusher":  Unit("secondary_crusher",  250, 170, 3.5, 2),
    "conv_concentrate":   Unit("conv_concentrate",    75,  50, 3.0, 1),
    "conv_matte":         Unit("conv_matte",          37,  25, 3.0, 1),
    "conv_slag":          Unit("conv_slag",           55,  38, 3.0, 1),
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def add_window(mask, start, dur):
    s = max(int(start), 0)
    e = min(int(start + dur), len(mask))
    if s < e:
        mask[s:e] = True


def delay(mask, k):
    """Delay a boolean mask by k minutes (the mask's first value fills the gap)."""
    out = np.empty_like(mask)
    out[:k] = mask[0]
    out[k:] = mask[:-k]
    return out


def advance(mask, k):
    """Advance a boolean mask by k minutes (the mask's last value fills the gap)."""
    out = np.empty_like(mask)
    out[-k:] = mask[-1]
    out[:-k] = mask[k:]
    return out


def apply_trips(on, rate_per_day, dur_range):
    """Randomly knock a unit offline (unscheduled, unlearnable events)."""
    out = on.copy()
    n = rng.poisson(rate_per_day * DAYS)
    for _ in range(n):
        s = int(rng.integers(0, T))
        d = int(rng.integers(*dur_range))
        out[s:s + d] = False
    return out


def event_times(base_hours, jitter_sd):
    times = []
    for d in range(DAYS):
        for h in base_hours:
            t = d * 1440 + int(h * 60 + rng.normal(0, jitter_sd))
            if 0 <= t < T:
                times.append(t)
    return np.array(sorted(times))


# ----------------------------------------------------------------------
# Scheduled events (learnable signals)
# ----------------------------------------------------------------------
matte_taps = event_times([2, 8, 14, 20], jitter_sd=10)
slag_taps = event_times([0.5, 4.5, 8.5, 12.5, 16.5, 20.5], jitter_sd=8)

# Planned maintenance: every Wednesday 07:00-11:00, downstream circuit off
maint = np.zeros(T, bool)
maint_starts = []
for d in range(DAYS):
    if d % 7 == 2:
        add_window(maint, d * 1440 + 7 * 60, 240)
        maint_starts.append(d * 1440 + 7 * 60)

# ----------------------------------------------------------------------
# On/off state and load fraction for each unit
# ----------------------------------------------------------------------
on = {}
load = {n: np.ones(T) for n in UNITS}

# Flash dryer: continuous, occasional trips, throughput higher in the day
dryer = apply_trips(np.ones(T, bool), 0.15, (30, 90))
on["flash_dryer"] = dryer
load["flash_dryer"] = np.where(is_day, 0.97, 0.90)

# Concentrate conveyor follows the dryer with a 3-minute start-sequence delay
on["conv_concentrate"] = delay(dryer, 3)

# ESP: continuous, very rare trips
on["esp"] = apply_trips(np.ones(T, bool), 0.02, (20, 60))
load["esp"] = 0.95 + 0.03 * np.sin(2 * np.pi * t_idx / 1440)

# Compressor: always energised, cycles loaded (1.0) / unloaded (0.3).
# kvar stays at Q0 either way -- this is the "on/off, not load" idea.
comp_lf = np.empty(T)
t, loaded = 0, True
while t < T:
    day = 6 <= (t // 60) % 24 < 18
    if loaded:
        d = int(rng.integers(4, 8)) if day else int(rng.integers(2, 5))
    else:
        d = int(rng.integers(2, 5)) if day else int(rng.integers(4, 8))
    comp_lf[t:t + d] = 1.0 if loaded else 0.3
    t += d
    loaded = not loaded
on["compressor"] = apply_trips(np.ones(T, bool), 0.05, (20, 60))
load["compressor"] = comp_lf

# Cooling tower fans: staged by ambient temperature with hysteresis.
# Winter (Jun-Aug) temperatures: roughly 8-22 C over the day (illustrative).
daily_offset = rng.normal(0, 2, DAYS)[t_idx // 1440]
temp = 15 + 7 * np.sin(2 * np.pi * (hour - 9) / 24) + daily_offset
thresholds = [13, 16, 19, 21]
hyst = 1.5
state = [False] * 4
fans = np.zeros((4, T), bool)
for i in range(T):
    for f in range(4):
        if not state[f] and temp[i] > thresholds[f]:
            state[f] = True
        elif state[f] and temp[i] < thresholds[f] - hyst:
            state[f] = False
        fans[f, i] = state[f]
for f in range(4):
    on[f"ct_fan_{f + 1}"] = fans[f]

# Furnace water cooling pumps: duty/standby swap every 7 days at 09:00,
# incoming pump starts 2 minutes before the outgoing one stops
pa = np.zeros(T, bool)
pb = np.zeros(T, bool)
bounds = [0] + [d * 1440 + 9 * 60 for d in range(7, DAYS, 7)] + [T]
for k in range(len(bounds) - 1):
    s, e = bounds[k], bounds[k + 1]
    target = pa if k % 2 == 0 else pb
    target[max(s - 2, 0):e] = True
on["fcw_pump_a"] = pa
on["fcw_pump_b"] = pb

# Matte ladle crane: bursts in the 20 minutes after each matte tap,
# plus occasional day-shift lifts
crane = np.zeros(T, bool)
for tap in matte_taps:
    tt = tap
    while tt < tap + 20:
        on_d = int(rng.integers(2, 4))
        add_window(crane, tt, on_d)
        tt += on_d + int(rng.integers(1, 3))
for idx in np.nonzero((rng.random(T) < 1 / 60) & is_day)[0]:
    add_window(crane, idx, 2)
on["matte_crane"] = crane

# Matte crushing campaign: starts ~2 h after each matte tap.
# Primary first, secondary 4 min later, matte conveyor wraps around both.
prim = np.zeros(T, bool)
sec_win = np.zeros(T, bool)
conv_win = np.zeros(T, bool)
for tap in matte_taps:
    s = tap + 120 + int(rng.normal(0, 10))
    d = max(int(rng.normal(45, 5)), 20)
    add_window(prim, s, d)
    add_window(sec_win, s + 4, d + 1)
    add_window(conv_win, s - 2, d + 10)
prim &= ~maint
prim = apply_trips(prim, 0.2, (10, 30))
# Secondary and conveyor follow the (possibly tripped) primary
sec = sec_win & ~maint & (prim | delay(prim, 5))
conv_m = conv_win & ~maint & (prim | delay(prim, 10) | advance(prim, 2))
on["primary_crusher"] = prim
on["secondary_crusher"] = sec
on["conv_matte"] = conv_m

# Slag conveyor: runs ~25 min around each slag tap
slag = np.zeros(T, bool)
for tap in slag_taps:
    add_window(slag, tap - 2, int(rng.normal(25, 3)))
on["conv_slag"] = slag


# ----------------------------------------------------------------------
# Convert on/off + load into kW and kvar
# ----------------------------------------------------------------------
def unit_power(u: Unit, on_mask, lf):
    start = on_mask & ~np.r_[True, on_mask[:-1]]
    inrush = np.zeros(T, bool)
    for k in range(u.inrush_min):
        shifted = np.zeros(T, bool)
        shifted[k:] = start[:T - k]
        inrush |= shifted
    inrush &= on_mask

    noise_p = rng.normal(1, 0.03, T)
    noise_q = rng.normal(1, 0.02, T)

    kw = on_mask * u.kw * lf * noise_p
    kvar = on_mask * u.q0 * (1 + u.load_dep * (lf - 1)) * noise_q

    kw = np.where(inrush, kw * (1 + 0.4 * (u.inrush_mult - 1)), kw)
    kvar = np.where(inrush, kvar * u.inrush_mult, kvar)
    return kw, kvar


total_kw = np.zeros(T)
total_kvar = np.zeros(T)
out = {"timestamp": pd.date_range(START, periods=T, freq="min")}

for name, u in UNITS.items():
    kw, kvar = unit_power(u, on[name], load[name])
    total_kw += kw
    total_kvar += kvar
    out[f"{name}_on"] = on[name].astype(int)

out["total_kw"] = total_kw.round(1)
out["total_kvar"] = total_kvar.round(1)
kva = np.sqrt(total_kw ** 2 + total_kvar ** 2)
out["total_kva"] = kva.round(1)
out["pf"] = np.where(kva > 0, total_kw / np.where(kva > 0, kva, 1), 1.0).round(4)
out["n_units_on"] = sum(on[n].astype(int) for n in UNITS)

df = pd.DataFrame(out)
cols = ["timestamp", "total_kw", "total_kvar", "total_kva", "pf", "n_units_on"]
cols += [c for c in df.columns if c.endswith("_on") and c != "n_units_on"]
df[cols].to_csv("data/plant_load.csv", index=False)

ts = df["timestamp"]
events = (
    [("matte_tap", ts[i]) for i in matte_taps]
    + [("slag_tap", ts[i]) for i in slag_taps]
    + [("planned_maintenance_start", ts[i]) for i in maint_starts]
)
pd.DataFrame(events, columns=["event_type", "timestamp"]).sort_values(
    "timestamp"
).to_csv("data/events.csv", index=False)

print(f"Wrote data/plant_load.csv ({len(df)} rows) and data/events.csv ({len(events)} events)")
