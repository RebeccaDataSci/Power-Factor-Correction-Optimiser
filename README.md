# Power factor correction for a PGM smelter: what it saves, and does a forecaster add anything?

A simulation study of the auxiliary machinery of a PGM smelter (flash dryer, compressor, electrostatic precipitator, cooling water, furnace water pumps, matte crane, crushers and conveyors) under the **Eskom Megaflex** tariff.

Two questions:

1. **How much does a capacitor bank (power factor correction, PFC) save?**
2. **Can a load forecaster make the bank's controller any better than a simple reactive one?**

> **Everything here runs on simulated data.** No plant or employer data is used. The furnace is not modelled (it would be a natural extension). Equipment sizes are illustrative.

## Background: why power factor matters

Power is among the most important concepts in electrical engineering, because it determines how much energy flows from a circuit to whatever device is attached to it. In an AC system it comes in three forms. **Active (real) power, in kW,** is the part of the electricity a plant actually uses: it turns motor shafts, drives crushers and pumps, and produces heat. **Reactive power, in kvar,** does no useful work. Motors, transformers and other inductive equipment need it to build their magnetic fields, so it is stored and released again every cycle and flows back and forth between the plant and the grid. **Apparent power, in kVA,** is the total power the supply has to deliver, made up of the active power and the reactive power together. The two do not simply add up, because they are 90° out of phase. They combine like the two shorter sides of a right triangle, with apparent power as the longest side: S² = P² + Q² (see the triangle below).

![The power triangle](images/power_triangle.png)

**Power factor** is the ratio of active power (kW) to apparent power (kVA). It tells you how efficiently the electrical system converts supplied power into useful work. A power factor of 1 (100%) means perfect efficiency: all the power drawn is useful. Put another way, power factor is like the accuracy score of an electrical system. Mathematically it is cos φ, the cosine of the phase angle between voltage and current. (The formulas above are for a single-phase supply; three-phase adds a factor of √3.)

**Why it costs money.** Under Eskom's Megaflex tariff a plant pays for reactive energy above 30% of its active energy (a power factor of about 0.96), and its network demand charge is set on kVA, so poor power factor raises that too.

**Power factor correction (PFC)** is a technique used to improve the efficiency of electrical systems by reducing reactive power and increasing the power factor closer to unity. It works by compensating for the reactive power in the system, which adjusts the phase difference between voltage and current. In practice this is done with a **bank of capacitors** that supply the reactive power on site, switched in and out in steps. Too little correction means charges, and too much pushes the plant into leading reactive power, which raises kVA. A **controller** decides when to add or remove a step, and that is what this project studies.

I chose this problem because I worked as an electrician at a PGM smelter.

## Findings (August, the month no decision was based on)

![Controller comparison](images/controller_comparison.png)

| Controller (6 x 200 kvar bank) | Total charged | Switchings |
|---|---|---|
| No correction | R127,792 | 0 |
| Reactive, raw signal | R51,874 | 701 |
| Reactive, smoothed 5 min | R51,685 | 517 |
| Reactive, smoothed 15 min | R52,274 | 259 |
| ML forecast (10-min average) | R51,892 | 277 |

*Total charged = Megaflex reactive energy charge + network demand charge, excl. VAT.*

- **The capacitor bank does the saving**: about 59% of these two charges (R127,792 down to about R51,900 in August; 61% in July). Controller choice barely changes the cost.
- **Bank size**: 400 kvar is not enough (R70,985), 600 kvar gives R54,976, and 800 kvar and above is close to the floor. The sixth 200 kvar step is never used.
- **What is left is almost all network demand charge.** The controller aims at the Eskom 30% limit (power factor about 0.96), not unity.
- **The forecast cuts switching by about 60%** compared with the raw reactive controller at the same cost. **But a plain 15-minute average does almost as well without any model.** Any edge for machine learning here is small, and differences of a few hundred rand are within noise.
- With a 3-step bank, all smoothing controllers and the forecast are equal in cost.

On its own task the forecaster is clearly better than persistence (average error 14.3 kvar against 38.1 in August), but on this simulated plant that does not turn into meaningful extra savings. That is an honest result, not a failure.

## How it works

- **`need`** = `total_kvar - 0.3 x total_kw`: the kvar the bank must cancel to stay at the 30% limit. This is the one signal the controller reads, and the one the forecaster predicts.
- **Reactive power follows whether a machine is energised**, not how hard it works (with a short start-up spike). kW follows load, so power factor still varies.
- **Controller:** one dead-band controller adds or removes one capacitor step at a time (5-minute discharge lockout, 5-minute minimum on-time). Only the input signal changes between controllers.
- **Forecaster:** gradient boosting (compared with ridge regression and a persistence baseline) predicting the average `need` over the next 10 minutes. Features use only the past, and the code checks this. June trains, July validates, August is tested once.

## Repository

```
src/
  simulate.py     generates the data (fixed seed)
  cost.py         Megaflex reactive energy and network demand charges
  controllers.py  capacitor bank and controllers
  forecast.py     features, models, scoring
  plotting.py     charts
notebooks/
  01_data_and_cost.ipynb          data, checks, uncorrected cost
  02_forecaster.ipynb             forecaster
  03_controller_comparison.ipynb  controllers, August test, conclusions
images/           charts used above
data/             generated on first run (not committed)
```

## Run it

```
pip install -r requirements.txt
python src/simulate.py                                                   # optional: notebooks do this automatically
python src/cost.py && python src/controllers.py && python src/forecast.py   # self-tests
jupyter lab notebooks/
```

The data is generated automatically on first use. Run the notebooks in order.

## Assumptions and limitations

- **Tariff:** Megaflex 2026/27 rates, excl. VAT: R0.3449/kvarh on reactive energy above 30% of active energy, per 30-minute block, peak and standard periods, June to August; network demand R26.29/kVA/month on the highest 30-minute kVA in peak and standard periods. Supply voltage assumed 500 V to under 66 kV. Check against the current Eskom tariff book before using the numbers for anything real.
- **Time-of-use hours:** weekday windows come from a secondary source citing the tariff book. **Saturday and Sunday windows are placeholders**, and 16 June and 10 August 2026 are treated as Saturdays.
- Leading and lagging kvar are netted within each half hour (to be checked against a real meter). Only lagging energy is charged for reactive energy, while leading kvar raises kVA.
- Network capacity charges are not in the cost, because they only change if the notified maximum demand is renegotiated.
- The simulator contains the patterns the forecaster learns (tap schedules, start sequences), so results show the method works, not how it would perform on a real plant.
- One winter season, auxiliary loads only. Controller settings were not tuned. Switching wear has no rand value.

## Next steps

Aim the controller closer to unity and measure the demand charge saving, model the furnace, test other bank configurations, and try real meter data.

## Author

Rebecca Mosima: electrician (MQA-certified), BSc Geology & Chemistry, PGDip Data Science (Wits).

[LinkedIn](https://linkedin.com/in/rebecca-mosima-29246410a) | [GitHub](https://github.com/RebeccaDataSci)
