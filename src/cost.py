"""
Cost of poor power factor under the Eskom Megaflex reactive energy charge.

How the charge works (Eskom Tariffs and Charges Booklet 2026/27, Megaflex)
------------------------------------------------------------------------
* It bills reactive energy (kvarh) supplied in EXCESS of 30% of the active
  energy (kWh), which Eskom describes as "0.96 power factor or less".
* The excess is worked out per 30-minute integrating period, then summed
  for the month. A brief PF dip inside a block costs nothing by itself;
  what matters is each block's total kvarh against 0.3 x its kWh.
* Only blocks in the PEAK and STANDARD time-of-use periods count.
  Off-peak blocks are never charged.
* Only in the HIGH-DEMAND SEASON (1 June - 31 August). Low season is R0.
* Rate (2026/27, excl. VAT): 34.49 c/kVArh = R0.3449 per kvarh.

Assumptions (state these in the README)
---------------------------------------
* Weekday TOU hours (high-demand season): peak 06-08 and 17-20,
  standard 08-17 and 20-22, off-peak 22-06. Taken from a secondary source
  citing the 2026/27 booklet; confirm against the booklet's Appendix A.
* Saturday and Sunday windows are NOT CONFIRMED. The values below are
  placeholders (see SATURDAY_STANDARD and SUNDAY_STANDARD) and only
  affect weekend blocks.
* Public holidays follow the Megaflex rule in the booklet's Appendix D:
  New Year's Day, Good Friday, Family Day, Christmas Day and Day of
  Goodwill count as Sundays; other holidays count as Saturdays (as Sundays
  if they fall on a Sunday). Only the holidays in the simulated window
  are listed in PUBLIC_HOLIDAYS; extend it for other periods.
* Net kvar is integrated across each block, so leading and lagging
  minutes offset each other inside a block, and a block with net leading
  reactive energy is charged nothing. Check this against how the real
  meter registers reactive energy before relying on it.
* VAT is not included.

Network demand charge (also in this file)
-----------------------------------------
* R per kVA per month on the highest 30-minute average demand, in kVA,
  in the billing month, counting PEAK and STANDARD periods only
  (booklet: "chargeable demand"). Unlike the reactive charge it is not
  limited to the high-demand season, but this file only defines the
  high-season TOU hours, so it refuses data from other months.
* kVA is worked out from the block totals: sqrt(kWh^2 + kvarh^2) / 0.5 h.
  Leading kvar counts the same as lagging kvar here, so over-compensation
  does raise kVA.
* The rate depends on supply voltage (SUPPLY_VOLTAGE below): an assumption.

Network capacity charge (helper only)
-------------------------------------
* R per kVA per month on the "annual utilised capacity": the higher of the
  notified maximum demand (NMD, a contract figure) and the actual maximum
  demand, in kVA, across all periods. Correcting PF only lowers this if the
  NMD is lowered too, so it is shown as a conditional saving, not as part of
  the default cost. The excess-demand (NMD exceedance) rules are not modelled.

Usage
-----
    from cost import reactive_charge
    blocks = reactive_charge(df["total_kw"], df["total_kvar"], df.index)
    blocks.groupby(blocks.index.month)["cost_rand"].sum()
"""
import numpy as np
import pandas as pd

RATE_R_PER_KVARH = 0.3449       # Megaflex, high-demand season, excl. VAT
KVARH_PER_KWH_LIMIT = 0.30      # excess kvarh is measured above 30% of kWh
HIGH_DEMAND_MONTHS = (6, 7, 8)  # 1 June - 31 August

# (start_hour, end_hour) windows that count as peak OR standard (= billable).
WEEKDAY_BILLABLE = [(6, 22)]            # peak 06-08, 17-20; standard 08-17, 20-22
SATURDAY_STANDARD = [(7, 12), (18, 20)]  # PLACEHOLDER - not confirmed
SUNDAY_STANDARD = [(18, 20)]             # PLACEHOLDER - two-hour evening window, time not confirmed

# Public holidays in the simulated window, by Megaflex treatment.
PUBLIC_HOLIDAYS = {
    "2026-06-16": "saturday",  # Youth Day
    "2026-08-10": "saturday",  # Women's Day observed (9 Aug falls on a Sunday)
}


def day_type(ts: pd.Timestamp) -> str:
    """'weekday', 'saturday' or 'sunday' after applying the holiday rule."""
    key = ts.strftime("%Y-%m-%d")
    if key in PUBLIC_HOLIDAYS:
        return PUBLIC_HOLIDAYS[key]
    dow = ts.day_of_week
    return "weekday" if dow < 5 else ("saturday" if dow == 5 else "sunday")


def is_peak_or_standard(ts: pd.Timestamp) -> bool:
    """True if a block starting at ts is in a peak or standard period, using
    the high-demand-season hours defined above (no season check)."""
    windows = {
        "weekday": WEEKDAY_BILLABLE,
        "saturday": SATURDAY_STANDARD,
        "sunday": SUNDAY_STANDARD,
    }[day_type(ts)]
    h = ts.hour + ts.minute / 60
    return any(start <= h < end for start, end in windows)


def is_billable_block(ts: pd.Timestamp) -> bool:
    """True if the REACTIVE charge applies to a block starting at ts:
    peak/standard period AND high-demand season."""
    return ts.month in HIGH_DEMAND_MONTHS and is_peak_or_standard(ts)


def reactive_charge(kw, kvar, index, rate=RATE_R_PER_KVARH) -> pd.DataFrame:
    """Half-hourly reactive energy charge.

    kw, kvar : 1-minute average power (kW, kvar), same length as index.
               Pass NET kvar (after capacitor compensation) to cost a
               controller; pass raw kvar for the uncorrected case.
    index    : 1-minute DatetimeIndex (timestamp = start of the minute).
    Returns one row per 30-minute block with kwh, kvarh, billable flag,
    excess_kvarh and cost_rand.
    """
    d = pd.DataFrame(
        {"kwh": np.asarray(kw) / 60.0, "kvarh": np.asarray(kvar) / 60.0},
        index=pd.DatetimeIndex(index),
    )
    blocks = d.resample("30min").sum()
    blocks["billable"] = [is_billable_block(ts) for ts in blocks.index]
    excess = (blocks["kvarh"] - KVARH_PER_KWH_LIMIT * blocks["kwh"]).clip(lower=0)
    blocks["excess_kvarh"] = excess.where(blocks["billable"], 0.0)
    blocks["cost_rand"] = blocks["excess_kvarh"] * rate
    return blocks


def monthly_cost(blocks: pd.DataFrame) -> pd.Series:
    """Rand charged per calendar month."""
    return blocks["cost_rand"].groupby(blocks.index.to_period("M")).sum()


# Network charges, R per kVA per month, 2026/27, excl. VAT, Megaflex
# (Eskom Tariffs and Charges Booklet), by supply voltage.
NETWORK_DEMAND_RATES = {"<500V": 52.65, ">=500V,<66kV": 26.29, ">=66kV,<=132kV": 10.36, ">132kV": 0.0}
NETWORK_CAPACITY_RATES = {"<500V": 42.66, ">=500V,<66kV": 39.13, ">=66kV,<=132kV": 14.16, ">132kV": 0.0}
SUPPLY_VOLTAGE = ">=500V,<66kV"  # ASSUMPTION: change to match the supply


def demand_blocks(kw, kvar, index) -> pd.DataFrame:
    """Half-hourly apparent power: kwh, kvarh, kva (30-min average) and
    whether the block is in a chargeable (peak or standard) period."""
    idx = pd.DatetimeIndex(index)
    d = pd.DataFrame({"kwh": np.asarray(kw) / 60.0, "kvarh": np.asarray(kvar) / 60.0}, index=idx)
    blocks = d.resample("30min").sum()
    blocks["kva"] = np.hypot(blocks["kwh"], blocks["kvarh"]) / 0.5
    blocks["chargeable"] = [is_peak_or_standard(ts) for ts in blocks.index]
    return blocks


def network_demand_charge(kw, kvar, index, rate=None) -> pd.DataFrame:
    """Network demand charge per month: highest chargeable 30-minute kVA
    in the month times the R/kVA rate. Pass net kvar to cost a controller."""
    if rate is None:
        rate = NETWORK_DEMAND_RATES[SUPPLY_VOLTAGE]
    months = set(pd.DatetimeIndex(index).month)
    if not months <= set(HIGH_DEMAND_MONTHS):
        raise ValueError("TOU windows are only defined for Jun-Aug; other months are not modelled")
    b = demand_blocks(kw, kvar, index)
    c = b[b["chargeable"]]
    max_kva = c["kva"].groupby(c.index.to_period("M")).max()
    return pd.DataFrame({"max_kva": max_kva, "cost_rand": max_kva * rate})


def network_capacity_charge_per_month(max_demand_kva, nmd_kva, rate=None) -> float:
    """Monthly network capacity charge: annual utilised capacity (the higher
    of NMD and actual maximum demand, kVA) times the R/kVA/month rate."""
    if rate is None:
        rate = NETWORK_CAPACITY_RATES[SUPPLY_VOLTAGE]
    return max(nmd_kva, max_demand_kva) * rate


def _self_test():
    # Hand check: Monday 2026-06-01 10:00-10:30, constant 1000 kW and 500 kvar.
    # kWh = 500, kvarh = 250, limit = 0.3 * 500 = 150, excess = 100 kvarh,
    # cost = 100 * 0.3449 = R34.49.
    idx = pd.date_range("2026-06-01 10:00", periods=30, freq="min")
    b = reactive_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert len(b) == 1 and b["billable"].iloc[0]
    assert abs(b["excess_kvarh"].iloc[0] - 100.0) < 1e-9
    assert abs(b["cost_rand"].iloc[0] - 34.49) < 1e-9
    # Same load at 23:00 (off-peak) costs nothing.
    idx = pd.date_range("2026-06-01 23:00", periods=30, freq="min")
    b = reactive_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert b["cost_rand"].iloc[0] == 0
    # Same load in September (low-demand season) costs nothing.
    idx = pd.date_range("2026-09-01 10:00", periods=30, freq="min")
    b = reactive_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert b["cost_rand"].iloc[0] == 0
    # Kvar at exactly 30% of kW (PF ~0.958) costs nothing.
    idx = pd.date_range("2026-06-01 10:00", periods=30, freq="min")
    b = reactive_charge(np.full(30, 1000.0), np.full(30, 300.0), idx)
    assert b["cost_rand"].iloc[0] == 0
    # A holiday counts as a Saturday: Youth Day (Tue 16 Jun) 15:00 is outside
    # the placeholder Saturday windows, so it is not billable.
    idx = pd.date_range("2026-06-16 15:00", periods=30, freq="min")
    b = reactive_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert not b["billable"].iloc[0]
    # Network demand charge, hand check: 1000 kW, 500 kvar for 30 min.
    # kWh = 500, kvarh = 250, kVA = sqrt(500^2 + 250^2) / 0.5 = 1118.03
    idx = pd.date_range("2026-06-01 10:00", periods=30, freq="min")
    d = network_demand_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert abs(d["max_kva"].iloc[0] - 1118.034) < 1e-3
    assert abs(d["cost_rand"].iloc[0] - 1118.034 * 26.29) < 1e-2
    # Leading kvar counts the same as lagging kvar in kVA.
    d2 = network_demand_charge(np.full(30, 1000.0), np.full(30, -500.0), idx)
    assert abs(d2["max_kva"].iloc[0] - 1118.034) < 1e-3
    # Off-peak (23:00) is not chargeable: the month has no chargeable blocks.
    idx = pd.date_range("2026-06-01 23:00", periods=30, freq="min")
    d3 = network_demand_charge(np.full(30, 1000.0), np.full(30, 500.0), idx)
    assert len(d3) == 0
    # Data outside Jun-Aug is refused.
    try:
        network_demand_charge(np.full(30, 1000.0), np.full(30, 500.0),
                              pd.date_range("2026-09-01 10:00", periods=30, freq="min"))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    # Capacity charge uses the higher of NMD and actual demand.
    assert network_capacity_charge_per_month(900, 1000) == 1000 * 39.13
    assert network_capacity_charge_per_month(1200, 1000) == 1200 * 39.13
    print("cost.py self-test passed")


if __name__ == "__main__":
    _self_test()
