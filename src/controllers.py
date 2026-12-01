"""
Capacitor bank controllers.

The pieces
----------
CapacitorBank        the physical bank: fixed-size on/off steps with rules
                     about when a step may be switched.
DeadbandController   the decision logic: "should I add a step, remove one,
                     or do nothing?" It looks at ONE number, `need`.
run_controller       steps through the data minute by minute, lets the
                     controller drive the bank, and returns net kvar.

The key idea: the reactive and the forecast-based controller are the SAME
DeadbandController. They differ only in which `need` signal they are fed:

    need = plant kvar - 0.3 * plant kW      (kvar that must be cancelled
                                             to stay at the 30% limit)

    reactive  : need measured in the current minute
    forecast  : need predicted a few minutes ahead (built from the
                forecaster, written later)

Timing: a decision made from minute t takes effect in minute t+1. This
one-minute delay is what makes a reactive controller "always a step behind".

Units: kvar. "Surplus" = capacitors supplying more than is needed
(leading), "uncorrected" = still above the limit (lagging, charged).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cost import KVARH_PER_KWH_LIMIT


# ----------------------------------------------------------------------
# 1. The capacitor bank
# ----------------------------------------------------------------------
@dataclass
class BankConfig:
    n_steps: int = 6
    step_kvar: float = 200.0
    discharge_lockout_min: int = 5  # a step must stay OFF this long before it can go back ON
    min_on_min: int = 5             # a step must stay ON this long before it can be switched OFF


class CapacitorBank:
    """A bank of identical on/off steps.

    Each step remembers how many minutes ago it last changed state
    (`since`). That counter enforces the two physical rules:
      * discharge lockout: cannot switch ON until it has been off long enough
      * minimum on time:   cannot switch OFF until it has been on long enough
    """

    def __init__(self, cfg: BankConfig):
        self.cfg = cfg
        self.on = np.zeros(cfg.n_steps, dtype=bool)
        self.since = np.full(cfg.n_steps, 10**6)  # all steps start off and fully discharged

    @property
    def n_on(self) -> int:
        return int(self.on.sum())

    @property
    def supplied_kvar(self) -> float:
        return self.n_on * self.cfg.step_kvar

    def tick(self):
        """Call once per minute, after decisions: ages every step's timer."""
        self.since += 1

    def try_switch_on(self) -> bool:
        ok = np.flatnonzero(~self.on & (self.since >= self.cfg.discharge_lockout_min))
        if len(ok) == 0:
            return False  # all steps are on, or still discharging
        i = ok[0]
        self.on[i], self.since[i] = True, 0
        return True

    def try_switch_off(self) -> bool:
        ok = np.flatnonzero(self.on & (self.since >= self.cfg.min_on_min))
        if len(ok) == 0:
            return False  # nothing is on, or all steps are inside their minimum on time
        i = ok[0]
        self.on[i], self.since[i] = False, 0
        return True


# ----------------------------------------------------------------------
# 2. The decision logic
# ----------------------------------------------------------------------
class DeadbandController:
    """Add or remove ONE step at a time, using an asymmetric dead band.

    uncorrected = need - supplied_kvar
        > 0  : plant still needs cancelling (above the 30% limit, CHARGED)
        < 0  : bank is supplying more than needed (leading surplus, not charged)

    Rules:
      * add a step when uncorrected > add_frac * step
      * remove a step when surplus > remove_frac * step
      * in between: do nothing (the dead band)
      * the condition must hold for `delay_min` minutes in a row first,
        which filters out one-minute spikes such as motor inrush.

    Why asymmetric: Eskom only charges the lagging side. Leaving some
    uncorrected kvar costs money every minute, while a small surplus costs
    nothing. So the controller adds steps readily (add_frac is small) but
    removes them only when a whole step would still leave no charge
    (remove_frac = 1.0). After an add, the surplus is at most
    (1 - add_frac) * step, which is inside the dead band, so the
    controller does not flip back and forth.

    Larger surpluses are not free in reality (overvoltage, wasted
    switching), which is why the surplus is still bounded to a step.
    """

    def __init__(self, add_frac: float = 0.25, remove_frac: float = 1.0, delay_min: int = 2):
        self.add_frac = add_frac
        self.remove_frac = remove_frac
        self.delay_min = delay_min
        self._add_count = 0
        self._remove_count = 0

    def decide(self, need: float, bank: CapacitorBank) -> int:
        """Returns +1 if a step was switched on, -1 if off, 0 otherwise."""
        step = bank.cfg.step_kvar
        uncorrected = need - bank.supplied_kvar

        if uncorrected > self.add_frac * step:
            self._add_count += 1
            self._remove_count = 0
        elif uncorrected < -self.remove_frac * step:
            self._remove_count += 1
            self._add_count = 0
        else:
            self._add_count = self._remove_count = 0

        # If the bank refuses (lockout / min-on), the counter is kept, so
        # the step is switched as soon as the rules allow it.
        if self._add_count >= self.delay_min and bank.try_switch_on():
            self._add_count = 0
            return +1
        if self._remove_count >= self.delay_min and bank.try_switch_off():
            self._remove_count = 0
            return -1
        return 0


# ----------------------------------------------------------------------
# 3. Running a controller over the data
# ----------------------------------------------------------------------
def run_controller(kw, kvar, bank_cfg: BankConfig = None, controller=None, need_signal=None) -> pd.DataFrame:
    """Simulate one controller minute by minute.

    kw, kvar     : plant 1-minute power (kW, kvar), e.g. df["total_kw"].
    controller   : a DeadbandController, or None for "no correction".
    need_signal  : the `need` the controller sees at each minute.
                   None -> the current minute's measured need (REACTIVE).
                   For the forecast-based controller, pass the forecast
                   need (it must only use information available at minute t).

    Returns a DataFrame (same index as kw) with supplied_kvar, steps_on and
    net_kvar. Pass net_kvar to cost.reactive_charge to cost the controller.
    """
    bank_cfg = bank_cfg or BankConfig()
    kw_a, kvar_a = np.asarray(kw, float), np.asarray(kvar, float)
    n = len(kw_a)
    need_actual = kvar_a - KVARH_PER_KWH_LIMIT * kw_a
    signal = need_actual if need_signal is None else np.asarray(need_signal, float)

    bank = CapacitorBank(bank_cfg)
    supplied, steps_on = np.zeros(n), np.zeros(n, dtype=int)
    for t in range(n):
        supplied[t], steps_on[t] = bank.supplied_kvar, bank.n_on  # what the bank supplies THIS minute
        if controller is not None:
            controller.decide(signal[t], bank)                     # takes effect NEXT minute
        bank.tick()

    return pd.DataFrame(
        {"supplied_kvar": supplied, "steps_on": steps_on, "net_kvar": kvar_a - supplied},
        index=getattr(kw, "index", None),
    )


def summarise(name, kw, kvar, result, index):
    """One row of results: rand charged, switching operations, leading minutes."""
    from cost import network_demand_charge, reactive_charge

    reactive = reactive_charge(kw, result["net_kvar"], index)["cost_rand"].sum()
    demand = network_demand_charge(kw, result["net_kvar"], index)["cost_rand"].sum()
    return {
        "controller": name,
        "reactive_rand": round(reactive),
        "demand_rand": round(demand),
        "total_rand": round(reactive + demand),
        "switch_ops": int(np.abs(np.diff(result["steps_on"])).sum()),
        "pct_minutes_leading": round(100 * float((result["net_kvar"] < 0).mean()), 1),
    }


# ----------------------------------------------------------------------
# 4. Self-tests and a demo run
# ----------------------------------------------------------------------
def _self_test():
    cfg = BankConfig()
    b = CapacitorBank(cfg)
    assert b.try_switch_on() and b.n_on == 1 and b.supplied_kvar == 200
    # Minimum on time: cannot switch it off straight away.
    assert not b.try_switch_off()
    for _ in range(cfg.min_on_min):
        b.tick()
    assert b.try_switch_off() and b.n_on == 0
    # Discharge lockout: asking for the same step one minute later is refused...
    b.tick()
    on_again = b.try_switch_on()  # a different, never-used step is still available
    assert on_again  # steps are independent, so another step can go on
    # ...but if every step has just been used, none can be re-energised yet.
    b2 = CapacitorBank(BankConfig(n_steps=1))
    assert b2.try_switch_on()
    for _ in range(b2.cfg.min_on_min):
        b2.tick()
    assert b2.try_switch_off()
    b2.tick()
    assert not b2.try_switch_on()              # still discharging
    for _ in range(b2.cfg.discharge_lockout_min):
        b2.tick()
    assert b2.try_switch_on()                  # lockout over
    # Cannot exceed the number of steps.
    b3 = CapacitorBank(cfg)
    assert sum(b3.try_switch_on() for _ in range(10)) == cfg.n_steps
    # Controller on a constant need of 490 kvar settles at 2 steps (400 kvar):
    # uncorrected 90 is inside the add threshold (0.25*200 = 50)? No: 90 > 50,
    # so a third step is added, leaving a 110 kvar surplus (inside the dead band).
    n = 60
    res = run_controller(pd.Series(np.full(n, 1000.0)), pd.Series(np.full(n, 790.0)),
                         cfg, DeadbandController())  # need = 790 - 300 = 490
    assert res["steps_on"].iloc[-1] == 3, res["steps_on"].iloc[-1]
    assert (res["steps_on"].diff().abs().fillna(0).sum()) == 3  # no hunting
    print("controllers.py self-test passed")


if __name__ == "__main__":
    _self_test()

    df = pd.read_csv("data/plant_load.csv", parse_dates=["timestamp"]).set_index("timestamp")
    kw, kvar = df["total_kw"], df["total_kvar"]
    rows = [
        summarise("no correction", kw, kvar,
                  run_controller(kw, kvar, controller=None), df.index),
        summarise("reactive (default settings)", kw, kvar,
                  run_controller(kw, kvar, controller=DeadbandController()), df.index),
    ]
    print(pd.DataFrame(rows).to_string(index=False))
