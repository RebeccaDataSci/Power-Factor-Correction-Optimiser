"""
Charts for the notebooks.

Design rules used throughout
----------------------------
* One accent colour (blue) marks the thing the chart is about; everything
  else is context in gray. Colour is never the only carrier of meaning:
  series are named by direct labels or panel titles.
* One y-axis per panel. Quantities with different units get separate panels.
* Thin marks, hairline gridlines, no chart borders.
* Charts are saved as PNG on a white background so they look the same on
  GitHub in light and dark mode.
"""
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ACCENT = "#257de0"     # the series the chart is about
CONTEXT = "#b3b3b3"    # everything else
INK = "#191919"        # primary text
INK2 = "#666666"       # axis text, subtitles
GRID = "#e7e7e7"       # hairline gridlines
BASELINE = "#c2c2c2"   # axis line

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _style(ax, grid_axis="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(length=0, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _titles(fig, title, subtitle=None, top=0.97):
    fig.text(0.01, top, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, top - 0.055, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def _save(fig, save):
    if save:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200, bbox_inches="tight")


# ----------------------------------------------------------------------
def plot_load_profile(df, start, end, save=None):
    """Real power, reactive power and power factor over a short window.
    One series per panel, so no legend is needed; the panel title names it."""
    d = df.loc[start:end]
    panels = [("total_kw", "Real power (kW)"),
              ("total_kvar", "Reactive power (kvar)"),
              ("pf", "Power factor")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, gridspec_kw={"hspace": 0.45})
    for ax, (col, label) in zip(axes, panels):
        ax.plot(d.index, d[col], color=ACCENT, linewidth=1.4)
        ax.set_title(label, loc="left", fontsize=10, color=INK2, pad=6)
        _style(ax)
    ax = axes[2]
    ax.set_ylim(0.6, 1.0)
    ax.axhline(0.96, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(d.index[-1], 0.965, "0.96 (Eskom limit)", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    fig.subplots_adjust(top=0.86)
    _titles(fig, "Two days of simulated smelter auxiliary load",
            "Reactive power steps up and down as machines start and stop. The power factor stays "
            "well below 0.96, so the plant is charged.")
    _save(fig, save)
    return fig


def plot_forecast_vs_actual(actual, forecast, title, subtitle=None, save=None):
    """Actual value (context, gray) against the model's forecast (accent)."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(actual.index, actual.values, color=CONTEXT, linewidth=2.2)
    ax.plot(forecast.index, forecast.values, color=ACCENT, linewidth=1.8)
    _style(ax)
    ax.set_ylabel("kvar", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 30]))
    ax.margins(x=0.01)
    # direct labels at the right end of each line (text in ink, a coloured dot beside it).
    # The label of the higher line goes up and the lower one goes down, so each label
    # stays next to its own dot and the two never cross or overlap.
    x_end = actual.index[-1]
    ends = {"Actual": actual.iloc[-1], "Forecast": forecast.iloc[-1]}
    for name, colour in [("Actual", CONTEXT), ("Forecast", ACCENT)]:
        y = ends[name]
        other = ends["Forecast" if name == "Actual" else "Actual"]
        dy = 8 if y >= other else -8
        ax.plot([x_end], [y], marker="o", markersize=6, color=colour, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(name, (x_end, y), xytext=(10, dy), textcoords="offset points",
                    fontsize=9.5, color=INK, va="center")
    fig.subplots_adjust(top=0.78, right=0.9)
    _titles(fig, title, subtitle)
    _save(fig, save)
    return fig


def plot_controller_comparison(res, highlight="ML forecast (10-min avg)", save=None, title=None, subtitle=None):
    """Two bar panels with the same rows: total charged (rand) and switchings.
    One row is highlighted (accent); the rest are context (gray). Bars start at
    zero. Every bar carries its value, so no axis is needed."""
    rows = list(res["controller"])
    cost, ops = list(res["total_rand"]), list(res["switch_ops"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, values, heading, fmt in [(axes[0], cost, "Total charged in the month (R)", lambda v: f"R{v:,.0f}"),
                                     (axes[1], ops, "Capacitor switchings in the month", lambda v: f"{v:,.0f}")]:
        colours = [ACCENT if r == highlight else CONTEXT for r in rows]
        ypos = list(range(len(rows)))
        ax.barh(ypos, values, height=0.52, color=colours)
        ax.set_title(heading, loc="left", fontsize=10, color=INK2, pad=8)
        _style(ax, grid_axis="x")
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(0, max(values) * 1.28 if max(values) else 1)
        for y, v in zip(ypos, values):
            ax.text(v + max(values) * 0.015, y, fmt(v), va="center", ha="left", fontsize=9.5, color=INK)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows, fontsize=10, color=INK)
    axes[0].invert_yaxis()
    fig.subplots_adjust(top=0.78, left=0.2)
    _titles(fig, title or "Same cost, different wear",
            subtitle or "Any controller with a capacitor bank cuts the charges by more than half. The forecast switches far less than the raw reactive controller.",
            top=0.99)
    _save(fig, save)
    return fig
