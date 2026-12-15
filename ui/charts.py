"""Serialise a CategoryAnalysis into a self-contained TradingView lightweight-charts document."""
from __future__ import annotations

import json
import math
import pathlib
from datetime import datetime, timezone

import streamlit.components.v1 as components

from core.config import CATEGORIES, LIGHTWEIGHT_CHARTS_URL, TF_MINUTES
from core.indicators.category import CategoryAnalysis
from core.indicators.forecast import Forecast
from ui.theme import palette

# The design draws the fast EMA in deep steel and the slow one in pale steel; the long averages step
# down the neutral ramp so four lines stay tellable apart without adding a second hue.
EMA_COLORS = {21: "#416180", 50: "#94BCE3", 100: "#98989B", 200: "#5D5D60"}


def _f(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else v


def _clean_chart_payload(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            key: clean
            for key, item in value.items()
            if (clean := _clean_chart_payload(item)) is not None
        }
    if isinstance(value, list):
        return [
            clean for item in value
            if (clean := _clean_chart_payload(item)) is not None
        ]
    return value


def _chart_payload(a: CategoryAnalysis, dark: bool, signal: bool, forecast: Forecast | None,
                   gamma: dict | None, forecast_tf: str | None) -> dict:
    p = palette(dark, signal)
    df = a.chart_df
    n = len(df)
    t = (df["timestamp"] // 1000).astype("int64").tolist()
    last_t = t[-1]
    interval = TF_MINUTES[a.chart_tf] * 60
    cat = CATEGORIES[a.key]
    # the desk's horizon as a span of time, in this chart's bars: a coarser view keeps the same reach
    horizon = max(1, math.ceil(cat.horizon_bars * TF_MINUTES[cat.chart_tf] / TF_MINUTES[a.chart_tf]))

    candles = [{"time": t[i], "open": _f(df["open"].iloc[i]), "high": _f(df["high"].iloc[i]),
                "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])} for i in range(n)]

    # how far into the future the time axis must extend
    future_targets = [last_t + max(horizon, 12) * interval]
    forecast_steps = forecast.steps if forecast is not None and forecast.available else []
    if forecast_steps:
        future_targets.append(forecast_steps[-1].time_ms // 1000)
    future_n = min(90, max(12, math.ceil((max(future_targets) - last_t) / interval)))
    whitespace = [{"time": last_t + k * interval} for k in range(1, future_n + 1)]

    emas = []
    for period, series in a.ema.series.items():
        vals = series.tail(n).tolist()
        data = [{"time": t[i], "value": _f(vals[i])} for i in range(n) if _f(vals[i]) is not None]
        emas.append({"period": period, "color": EMA_COLORS.get(period, p["muted"]), "data": data})

    # Keep the chart to nearby structure and a few option levels; the snapshot below carries every value.
    levels = []
    for kind in ("resistance", "support"):
        matching = [lv for lv in a.levels if lv.kind == kind]
        matching.sort(key=lambda lv: abs(lv.price - a.price))
        for lv in matching[:2]:
            levels.append({"price": _f(lv.price), "title": f"{'R' if kind == 'resistance' else 'S'} {lv.touches}x",
                           "color": p["down"] if kind == "resistance" else p["up"]})
    if gamma and gamma.get("available"):
        for key, title, color in (("call_wall", "Ceiling wall", p["down"]),
                                  ("zero_gamma_level", "Gamma flip", p["accent"]),
                                  ("put_wall", "Floor wall", p["up"])):
            price = _f(gamma.get(key))
            if price is not None:
                existing = next((lv for lv in levels if round(lv["price"], 2) == round(price, 2)), None)
                if existing:
                    existing["title"] += f" · {title}"
                else:
                    levels.append({"price": price, "title": title, "color": color})
    levels.sort(key=lambda lv: abs(lv["price"] - a.price))
    levels = levels[:6]

    projection, band_high, band_low = [], [], []
    if forecast_steps:
        source_tf = forecast_tf or a.chart_tf
        source_interval = TF_MINUTES[source_tf] * 60
        group_size = max(1, math.ceil(interval / source_interval))
        band_high = [{"time": last_t, "value": _f(forecast.price)}]
        band_low = [{"time": last_t, "value": _f(forecast.price)}]
        for start in range(0, len(forecast_steps), group_size):
            group = forecast_steps[start:start + group_size]
            first, final = group[0], group[-1]
            projected_time = last_t + (len(projection) + 1) * interval
            projection.append({
                "time": projected_time, "open": _f(first.open),
                "high": _f(max(step.high for step in group)), "low": _f(min(step.low for step in group)),
                "close": _f(final.close),
            })
            band_high.append({"time": projected_time, "value": _f(final.band_high)})
            band_low.append({"time": projected_time, "value": _f(final.band_low)})

    rvals = a.rsi.tolist()
    rsi_data = [{"time": t[i], "value": _f(rvals[i])} for i in range(n) if _f(rvals[i]) is not None]
    markers = []
    for d in a.divergences:
        color = p["up"] if d.direction == "bullish" else p["down"]
        for (ts_ms, _v) in d.rsi_points:
            markers.append({"time": ts_ms // 1000, "position": "belowBar" if d.direction == "bullish" else "aboveBar",
                            "color": color, "shape": "circle", "text": ("~" if d.status == "forming" else "") + d.kind[0].upper() + "D"})
    markers.sort(key=lambda m: m["time"])

    return {
        "theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
        "title": f"{a.label} · {a.chart_tf}" + (f" view · call on {cat.chart_tf}" if a.chart_tf != cat.chart_tf else ""),
        "candles": candles, "whitespace": whitespace, "emas": emas, "levels": levels,
        "projection": projection, "bandHigh": band_high, "bandLow": band_low, "now": last_t,
        "rsi": {"data": rsi_data, "markers": markers},
        "visibleBars": 140,
    }


def chart_payload(a: CategoryAnalysis, dark: bool, signal: bool = False) -> dict:
    """The base chart payload without an optional forecast, for existing callers."""
    return _chart_payload(a, dark, signal, None, None, None)


def projected_chart_payload(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                            forecast_tf: str, signal: bool = False) -> dict:
    """The chart payload with the forecast projected onto the selected view's timeline."""
    return _chart_payload(a, dark, signal, forecast, gamma, forecast_tf)


_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap" rel="stylesheet">
<style>html,body{margin:0;padding:0;background:__PANEL__;font-family:Barlow,system-ui,sans-serif}#wrap{position:relative}#chart{width:100%;height:__HEIGHT__px}
#legend{position:absolute;left:10px;top:8px;z-index:5;font-size:11px;color:__TEXT__;display:flex;gap:10px;flex-wrap:wrap}
#legend span::before{content:"";display:inline-block;width:10px;height:2px;margin-right:4px;vertical-align:middle;background:var(--c)}</style>
<script src="__LIB__"></script></head><body><div id="wrap"><div id="legend"></div><div id="chart"></div></div>
<script>
const PAYLOAD = __PAYLOAD__;
(function(){
const P = PAYLOAD, T = P.theme, LW = LightweightCharts;
const el = document.getElementById('chart');
// On a phone the price-line titles make the right axis wider than the candles; keep just the price there.
const NARROW = el.clientWidth < 640;
const chart = LW.createChart(el, {
  width: el.clientWidth, height: __HEIGHT__,
  layout: { background: { type: 'solid', color: T.panel }, textColor: T.text, fontFamily: 'Barlow, system-ui, sans-serif',
            panes: { separatorColor: T.border, separatorHoverColor: T.border, enableResize: false } },
  grid: { vertLines: { color: T.grid }, horzLines: { color: T.grid } },
  rightPriceScale: { borderColor: T.border },
  timeScale: { borderColor: T.border, timeVisible: true, secondsVisible: false, rightOffset: 2 },
  crosshair: { mode: 0 },
  // a vertical swipe over the chart scrolls the page instead of panning the price axis
  handleScroll: { vertTouchDrag: false },
});
const rgba = (hex, a) => { const h = hex.replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
  return 'rgba(' + (n >> 16 & 255) + ',' + (n >> 8 & 255) + ',' + (n & 255) + ',' + a + ')'; };
const candles = chart.addSeries(LW.CandlestickSeries, { upColor: T.panel, downColor: T.down, borderVisible: true, borderUpColor: T.up, borderDownColor: T.down, wickUpColor: T.up, wickDownColor: T.down, lastValueVisible: false });
candles.setData(P.candles.concat(P.whitespace));
const legend = document.getElementById('legend');
P.emas.forEach(e => {
  const s = chart.addSeries(LW.LineSeries, { color: e.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
  s.setData(e.data);
  const tag = document.createElement('span'); tag.style.setProperty('--c', e.color); tag.textContent = 'EMA' + e.period; legend.appendChild(tag);
});
P.levels.forEach(l => candles.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: LW.LineStyle.Dashed,
  axisLabelVisible: true, title: NARROW ? '' : l.title }));
if (P.projection && P.projection.length) {
  const projected = chart.addSeries(LW.CandlestickSeries, {
    upColor: 'rgba(0,0,0,0)', downColor: 'rgba(0,0,0,0)', borderVisible: true,
    borderUpColor: rgba(T.accent, 0.8), borderDownColor: rgba(T.accent, 0.8),
    wickUpColor: rgba(T.accent, 0.7), wickDownColor: rgba(T.accent, 0.7),
    priceLineVisible: false, lastValueVisible: false,
  });
  projected.setData(P.projection);
  [['bandHigh', '68% range'], ['bandLow', '68% range']].forEach(([key, title]) => {
    const series = chart.addSeries(LW.LineSeries, { color: rgba(T.accent, 0.3), lineWidth: 1,
      lineStyle: LW.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
    series.setData(P[key]);
  });
  const projectedTag = document.createElement('span');
  projectedTag.style.setProperty('--c', T.accent);
  projectedTag.textContent = 'Hollow: median path · dashed: 68% range';
  legend.appendChild(projectedTag);
}
const rsi = chart.addSeries(LW.LineSeries, { color: T.accent, lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: 'RSI 14' }, 1);
rsi.setData(P.rsi.data);
[70, 30].forEach(v => rsi.createPriceLine({ price: v, color: T.muted, lineWidth: 1, lineStyle: LW.LineStyle.Dotted, axisLabelVisible: false }));
if (P.rsi.markers.length) LW.createSeriesMarkers(rsi, P.rsi.markers);
const panes = chart.panes(); if (panes[1]) panes[1].setHeight(Math.round(__HEIGHT__ * 0.24));

class VLineRenderer {
  constructor(x, color, dash, label) { this._x = x; this._color = color; this._dash = dash; this._label = label; }
  draw(target) {
    target.useBitmapCoordinateSpace(s => {
      if (this._x === null || this._x === undefined) return;
      const ctx = s.context, hr = s.horizontalPixelRatio, vr = s.verticalPixelRatio;
      const x = Math.round(this._x * hr);
      ctx.save();
      ctx.strokeStyle = this._color; ctx.lineWidth = Math.max(1, Math.floor(hr));
      if (this._dash) ctx.setLineDash([4 * hr, 4 * hr]);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, s.bitmapSize.height); ctx.stroke();
      if (this._label) {
        ctx.setLineDash([]); ctx.fillStyle = this._color; ctx.font = `${11 * vr}px Barlow, sans-serif`;
        const y = this._dash ? s.bitmapSize.height - 6 * vr : 12 * vr;  // fib labels at the foot, now-label at the head
        ctx.fillText(this._label, x + 4 * hr, y);
      }
      ctx.restore();
    });
  }
}
class VLineView {
  constructor(src) { this._src = src; this._x = null; }
  update() { this._x = this._src._chart.timeScale().timeToCoordinate(this._src._time); }
  renderer() { return new VLineRenderer(this._x, this._src._color, this._src._dash, this._src._label); }
}
class VLine {
  constructor(chart, time, color, dash, label) { this._chart = chart; this._time = time; this._color = color; this._dash = dash; this._label = label; this._views = [new VLineView(this)]; }
  updateAllViews() { this._views.forEach(v => v.update()); }
  paneViews() { return this._views; }
}
candles.attachPrimitive(new VLine(chart, P.now, T.now, false, 'now'));

const total = P.candles.length + P.whitespace.length;
chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, P.candles.length - P.visibleBars), to: total });
new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth })).observe(el);
})();
</script></body></html>"""


def _build_chart_html(a: CategoryAnalysis, dark: bool, height: int, signal: bool, payload: dict) -> str:
    p = palette(dark, signal)
    payload_json = json.dumps(payload, separators=(",", ":"))
    return (_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__TEXT__", p["text"]).replace("__PAYLOAD__", payload_json))


def build_chart_html(a: CategoryAnalysis, dark: bool, height: int = 560, signal: bool = False) -> str:
    return _build_chart_html(a, dark, height, signal, chart_payload(a, dark, signal))


def build_projected_chart_html(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                               forecast_tf: str, height: int = 560, signal: bool = False) -> str:
    return _build_chart_html(a, dark, height, signal,
                             projected_chart_payload(a, dark, forecast, gamma, forecast_tf, signal))


def render_chart(a: CategoryAnalysis, dark: bool, height: int = 560, signal: bool = False) -> None:
    components.html(build_chart_html(a, dark, height, signal), height=height + 6, scrolling=False)


def render_projected_chart(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                           forecast_tf: str, height: int = 560, signal: bool = False) -> None:
    components.html(build_projected_chart_html(a, dark, forecast, gamma, forecast_tf, height, signal),
                    height=height + 6, scrolling=False)


# ---------- the forecast pane (his Section 8) ----------
FORECAST_CONTEXT_BARS = 40   # real candles shown before the path: enough to read it against, no more
CHART_MIN_TOUCH = 0.05       # a level price has under a 5% chance of reaching only squashes the price scale


def forecast_payload(a: CategoryAnalysis, f, dark: bool, signal: bool = False) -> dict:
    """The clean forecast chart: the last few real candles, the median path as hollow candles, the 68%
    range around it, and the levels with the odds of trading there. No indicators, by design."""
    p = palette(dark, signal)
    df = a.chart_df.tail(FORECAST_CONTEXT_BARS)
    candles = [{"time": int(df["timestamp"].iloc[i]) // 1000, "open": _f(df["open"].iloc[i]),
                "high": _f(df["high"].iloc[i]), "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])}
               for i in range(len(df))]
    now = candles[-1]["time"] if candles else 0
    path = [{"time": s.time_ms // 1000, "open": round(s.open, 2), "high": round(s.high, 2),
             "low": round(s.low, 2), "close": round(s.close, 2)} for s in f.steps]
    start = [{"time": now, "value": round(f.price, 2)}]
    band_hi = start + [{"time": s.time_ms // 1000, "value": round(s.band_high, 2)} for s in f.steps]
    band_lo = start + [{"time": s.time_ms // 1000, "value": round(s.band_low, 2)} for s in f.steps]
    levels = [{"price": round(lv.price, 2), "title": f"{lv.label} {lv.p_touch:.0%}",
               "color": p["down"] if lv.side == "above" else p["up"]} for lv in f.levels
              if lv.p_touch >= CHART_MIN_TOUCH]
    return _clean_chart_payload({
            "theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "candles": candles, "path": path, "bandHigh": band_hi, "bandLow": band_lo, "levels": levels,
            "now": now, "intraday": TF_MINUTES[a.chart_tf] < 1440})


_FORECAST_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap" rel="stylesheet">
<style>html,body{margin:0;padding:0;background:__PANEL__;font-family:Barlow,system-ui,sans-serif}#wrap{position:relative}#chart{width:100%;height:__HEIGHT__px}
#axis{position:absolute;left:10px;top:8px;z-index:5;font-size:11px;color:__TEXT__}</style>
<script src="__LIB__"></script></head><body><div id="wrap"><div id="axis"></div><div id="chart"></div></div>
<script>
const P = __PAYLOAD__;
(function(){
const T = P.theme, LW = LightweightCharts, el = document.getElementById('chart');
// every time on this chart reads UTC first, PKT (UTC+5, no daylight saving) after it
const pad = n => String(n).padStart(2, '0');
const DAYS = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'], MONS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const hm = d => pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes());
const full = t => { const u = new Date(t * 1000), k = new Date(t * 1000 + 5 * 3600 * 1000);
  return hm(u) + ' UTC (' + hm(k) + ' PKT - ' + DAYS[k.getUTCDay()] + ' ' + pad(k.getUTCDate()) + ' ' + MONS[k.getUTCMonth()] + ')'; };
const tick = t => { const u = new Date(t * 1000), k = new Date(t * 1000 + 5 * 3600 * 1000);
  return P.intraday ? hm(u) + ' · ' + hm(k) : pad(u.getUTCDate()) + ' ' + MONS[u.getUTCMonth()]; };
// the axis ticks are short, so the legend names the two clocks; hover gives the full time and date
document.getElementById('axis').textContent = P.intraday ? 'Time axis: UTC · PKT · hollow candles = median path, dashed = 68% range'
                                                          : 'Dates in UTC (hover for PKT) · hollow candles = median path, dashed = 68% range';
const chart = LW.createChart(el, {
  width: el.clientWidth, height: __HEIGHT__,
  layout: { background: { type: 'solid', color: T.panel }, textColor: T.text, fontFamily: 'Barlow, system-ui, sans-serif' },
  grid: { vertLines: { visible: false }, horzLines: { color: T.grid } },
  rightPriceScale: { borderColor: T.border },
  timeScale: { borderColor: T.border, timeVisible: true, secondsVisible: false, rightOffset: 1, tickMarkFormatter: tick },
  localization: { timeFormatter: full },
  crosshair: { mode: 0 }, handleScroll: false, handleScale: false,
});
const real = chart.addSeries(LW.CandlestickSeries, { upColor: T.panel, downColor: T.down, borderVisible: true, borderUpColor: T.up, borderDownColor: T.down, wickUpColor: T.up, wickDownColor: T.down, priceLineVisible: false });
real.setData(P.candles);
// the path: hollow outlines in the accent, so it can never be mistaken for candles that printed
const path = chart.addSeries(LW.CandlestickSeries, { upColor: 'rgba(0,0,0,0)', downColor: 'rgba(0,0,0,0)', borderVisible: true,
  borderUpColor: T.accent, borderDownColor: T.accent, wickUpColor: T.accent, wickDownColor: T.accent,
  priceLineVisible: false, lastValueVisible: true, title: 'median path' });
path.setData(P.path);
[['bandHigh', '84%'], ['bandLow', '16%']].forEach(([k, label]) => {
  const s = chart.addSeries(LW.LineSeries, { color: T.muted, lineWidth: 1, lineStyle: LW.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, title: label });
  s.setData(P[k]);
});
P.levels.forEach(l => real.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: LW.LineStyle.Dotted, axisLabelVisible: true, title: el.clientWidth < 640 ? '' : l.title }));
chart.timeScale().fitContent();
new ResizeObserver(() => { chart.applyOptions({ width: el.clientWidth }); chart.timeScale().fitContent(); }).observe(el);
})();
</script></body></html>"""


def build_forecast_html(a: CategoryAnalysis, f, dark: bool, height: int = 360, signal: bool = False) -> str:
    p = palette(dark, signal)
    payload = json.dumps(forecast_payload(a, f, dark, signal), separators=(",", ":"))
    return (_FORECAST_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__TEXT__", p["muted"]).replace("__PAYLOAD__", payload))


def render_forecast_chart(a: CategoryAnalysis, f, dark: bool, height: int = 360, signal: bool = False) -> None:
    components.html(build_forecast_html(a, f, dark, height, signal), height=height + 6, scrolling=False)


# ---------- the Quant Forecast chart (Hammad's Section C) ----------
QF_CONTEXT_HOURS = 36        # real hours shown before the plan was made


def _invalidation_prices(inv) -> list[float]:
    if inv is None:
        return []
    if isinstance(inv, dict):
        vals = inv.values()
    elif isinstance(inv, (list, tuple, set)):
        vals = inv
    else:
        vals = [inv]
    out: list[float] = []
    for v in vals:
        fv = _f(v)
        if fv is not None:
            out.append(fv)
    return out


def qf_chart_payload(plan: dict, h1, dark: bool = True, signal: bool = True, now_ms: int | None = None) -> dict:
    """The pure-forecasting chart (Hammad, 28 Oct, revised in message 8): dark, hourly candles up to a
    vertical "now" line, then the forecast as solid green and red 1-hour candles with a faint 68% envelope,
    chop windows as faint background bands, and the invalidation, predicted high, predicted low and air
    pockets as right-axis badges only - no text over the candles. A locked day draws its range so far as
    one grey band to the end of the day.

    Always drawn on the dark signal palette, whatever the page's mode: the chart is the terminal."""
    p = palette(True, True)
    t = h1["timestamp"].astype("int64")
    start = plan["created_ms"] - QF_CONTEXT_HOURS * 3_600_000
    df = h1[(t >= start) & (t <= (now_ms or plan["end_ms"]))]
    candles = [{"time": int(df["timestamp"].iloc[i]) // 1000, "open": _f(df["open"].iloc[i]),
                "high": _f(df["high"].iloc[i]), "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])}
               for i in range(len(df))]
    origin = {"time": plan["created_ms"] // 1000, "value": plan["origin"]}
    hours = plan.get("hours") or []
    path = [origin] + [{"time": h["t_ms"] // 1000, "value": h["median"]} for h in hours]
    band_hi = [origin] + [{"time": h["t_ms"] // 1000, "value": h["band_high"]} for h in hours]
    band_lo = [origin] + [{"time": h["t_ms"] // 1000, "value": h["band_low"]} for h in hours]
    # message 8: the path is drawn as solid 1-hour candles; chop windows are faint background bands, and
    # expansion windows carry no box of their own (the candles show the move)
    from core.quant_forecast import projected_candles
    proj = [{"time": c["t_ms"] // 1000, "open": c["open"], "high": c["high"], "low": c["low"], "close": c["close"]}
            for c in projected_candles(plan)]
    boxes = [{"t1": w["start_ms"] // 1000, "t2": w["end_ms"] // 1000, "p1": w["lower"], "p2": w["upper"],
              "kind": w["phase"]} for w in plan.get("windows") or [] if w["phase"] == "chop"]
    lines = []
    if hours:
        ph, pl = plan["projected_high"], plan["projected_low"]
        lines += [{"price": ph["price"], "kind": "high", "color": p["up"], "style": "dotted"},
                  {"price": pl["price"], "kind": "low", "color": p["up"], "style": "dotted"}]
        left = plan["created_ms"] // 1000
        for z in plan.get("liquidation_zones") or []:
            boxes.append({"t1": left, "t2": plan["end_ms"] // 1000, "p1": z["low"], "p2": z["high"],
                          "kind": "liq" if z["oi_surge"] else "lvn"})
            lines.append({"price": round((z["low"] + z["high"]) / 2, 2), "kind": "liq" if z["oi_surge"] else "lvn",
                          "color": p["down"] if z["oi_surge"] else p["muted"], "style": "dotted"})
    elif plan.get("day_range"):
        lo, hi = plan["day_range"]
        boxes.append({"t1": plan["created_ms"] // 1000, "t2": plan["end_ms"] // 1000, "p1": lo, "p2": hi, "kind": "chop"})
        lines += [{"price": hi, "kind": "range", "color": p["muted"], "style": "dotted"},
                  {"price": lo, "kind": "range", "color": p["muted"], "style": "dotted"}]
    lines += [{"price": v, "kind": "invalidation", "color": p["down"], "style": "solid"}
              for v in _invalidation_prices(plan.get("invalidation"))]
    last_real = candles[-1]["time"] if candles else 0
    future = [h["t_ms"] // 1000 for h in hours] or list(range(plan["created_ms"] // 1000 + 3600,
                                                              plan["end_ms"] // 1000 + 1, 3600))
    whitespace = [{"time": s} for s in future if s > last_real]
    now = (now_ms or plan["created_ms"]) // 1000
    return {"theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "candles": candles, "whitespace": whitespace, "path": path, "proj": proj, "bandHigh": band_hi,
            "bandLow": band_lo, "boxes": boxes, "lines": lines, "now": now, "origin": origin["time"]}


_QF_TEMPLATE = (pathlib.Path(__file__).with_name("qf_chart.html")).read_text(encoding="utf-8")


def build_qf_chart_html(plan: dict, h1, dark: bool = True, height: int = 520, signal: bool = True,
                        now_ms: int | None = None) -> str:
    """`dark` and `signal` are accepted for the call sites' sake; the chart is always the dark terminal."""
    if "horizon" in plan and "trajectory" in plan:
        return build_qf_horizon_chart_html(plan, h1, dark, height, signal, now_ms)
    p = palette(True, True)
    payload = json.dumps(qf_chart_payload(plan, h1, True, True, now_ms), separators=(",", ":"))
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", payload))


def render_qf_chart(plan: dict, h1, dark: bool = True, height: int = 520, signal: bool = True,
                    now_ms: int | None = None) -> None:
    if "horizon" in plan and "trajectory" in plan:
        render_qf_horizon_chart(plan, h1, dark, height, signal, now_ms)
        return
    components.html(build_qf_chart_html(plan, h1, dark, height, signal, now_ms), height=height + 6, scrolling=False)


def qf_horizon_chart_payload(sim: dict, frame, dark: bool = True, signal: bool = True,
                             now_ms: int | None = None) -> dict:
    """Serialise a multi-horizon simulation for the existing QF chart shell."""
    p = palette(dark, signal)
    horizon = str(sim.get("horizon") or "")
    active_view = sim.get("active_scenario_view") or {}
    projected_source = active_view or sim
    bar_ms = {
        "1h": 15 * 60_000,
        "4h": 3_600_000,
        "1d": 4 * 3_600_000,
        "1w": 86_400_000,
        "1M": 7 * 86_400_000,
    }.get(horizon, 3_600_000)
    cutoff_ms = int(now_ms or sim.get("created_ms") or 0)
    window_open_ms = int(sim.get("window_open_ms") or 0)
    window_close_ms = int(sim.get("window_close_ms") or 0)
    if (window_open_ms and window_close_ms
            and not window_open_ms <= cutoff_ms < window_close_ms):
        stored_anchor_ms = int(sim.get("created_ms") or window_open_ms)
        if stored_anchor_ms > 0:
            cutoff_ms = stored_anchor_ms
    if frame is None or getattr(frame, "empty", True):
        candles = []
    else:
        df = frame.copy()
        if cutoff_ms:
            df = df[df["timestamp"].astype("int64") + bar_ms <= cutoff_ms]
        df = df.tail(30)
        candles = []
        for _, row in df.iterrows():
            values = [_f(row[key]) for key in ("open", "high", "low", "close")]
            if all(value is not None and math.isfinite(float(value)) for value in values):
                candles.append({
                    "time": int(row["timestamp"]) // 1000,
                    "open": values[0], "high": values[1],
                    "low": values[2], "close": values[3],
                })

    last_real_ms = int(candles[-1]["time"] * 1000) if candles else 0
    last_closed_ms = last_real_ms + bar_ms if last_real_ms else 0
    projection_start_ms = max(cutoff_ms, last_closed_ms)
    if not projection_start_ms:
        projection_start_ms = int(sim.get("created_ms") or 0)
    projection_start = projection_start_ms // 1000
    source_candles = (
        projected_source.get("projected_candles")
        or sim.get("projected_candles") or []
    )
    trajectory = active_view.get("trajectory") or sim.get("trajectory") or []
    timestamps = active_view.get("timestamps") or sim.get("timestamps") or []
    if not trajectory and source_candles:
        trajectory = [
            candle.get("close")
            for candle in source_candles
        ]
        timestamps = [
            candle.get("timestamp_ms", candle.get("t_ms"))
            for candle in source_candles
        ]
    band68_lo = projected_source.get("band68_low") or sim.get("band68_low") or []
    band68_hi = projected_source.get("band68_high") or sim.get("band68_high") or []
    band95_lo = projected_source.get("band95_low") or sim.get("band95_low") or []
    band95_hi = projected_source.get("band95_high") or sim.get("band95_high") or []
    band997_lo = projected_source.get("band997_low") or sim.get("band997_low") or []
    band997_hi = projected_source.get("band997_high") or sim.get("band997_high") or []
    origin_price = _f(active_view.get("projection_origin"))
    if origin_price is None:
        origin_price = _f(sim.get("origin"))
    if origin_price is None and source_candles:
        origin_price = _f(source_candles[0].get("open"))
    if origin_price is None and trajectory:
        origin_price = _f(trajectory[0])
    path = ([{"time": projection_start, "value": origin_price}]
            if origin_price is not None else [])
    band68_h = list(path)
    band68_l = list(path)
    band95_h = list(path)
    band95_l = list(path)
    band997_h = list(path)
    band997_l = list(path)
    for i, value in enumerate(trajectory):
        chart_value = _f(value)
        if chart_value is None:
            continue
        try:
            t_ms = int(timestamps[i]) if i < len(timestamps) else projection_start_ms
        except (TypeError, ValueError, OverflowError):
            continue
        if t_ms <= projection_start_ms:
            continue
        t = t_ms // 1000
        path.append({"time": t, "value": chart_value})
        for values, target in (
            (band68_hi, band68_h), (band68_lo, band68_l),
            (band95_hi, band95_h), (band95_lo, band95_l),
            (band997_hi, band997_h), (band997_lo, band997_l),
        ):
            band_value = _f(values[i]) if i < len(values) else None
            if band_value is not None:
                target.append({"time": t, "value": band_value})
    exact_target = (active_view.get("target") or {}).get("price")
    if exact_target is None:
        exact_target = sim.get("exact_target_price")
    if exact_target is None:
        exact_target = (sim.get("scenario_a") or {}).get("exact_target_price")
    if exact_target is None:
        exact_target = (sim.get("projected_close") or {}).get(
            "price", sim.get("exact_target_price"))
    exact_target = _f(exact_target)
    if path and exact_target is not None:
        path[-1]["value"] = exact_target
    last_real = candles[-1]["time"] if candles else projection_start
    future = [x["time"] for x in path if x["time"] > last_real]
    projected_candles = []
    for index, candle in enumerate(source_candles):
        try:
            candle_ms = int(candle.get("timestamp_ms") or candle.get("t_ms") or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        if candle_ms <= projection_start_ms:
            continue
        prices = {
            key: _f(candle.get(key))
            for key in ("open", "high", "low", "close")
        }
        if any(value is None or not math.isfinite(float(value))
               for value in prices.values()):
            continue
        floor = _f(band68_lo[index]) if index < len(band68_lo) else None
        ceiling = _f(band68_hi[index]) if index < len(band68_hi) else None
        if floor is not None and ceiling is not None and floor <= ceiling:
            prices["open"] = min(max(prices["open"], floor), ceiling)
            prices["close"] = min(max(prices["close"], floor), ceiling)
            prices["low"] = max(floor, min(prices["low"], prices["open"], prices["close"]))
            prices["high"] = min(ceiling, max(prices["high"], prices["open"], prices["close"]))
        projected_candles.append({
            "time": candle_ms // 1000,
            **prices,
            "timePkt": str(candle.get("time_pkt") or ""),
        })
    chart_end_ms = window_close_ms
    if chart_end_ms <= projection_start_ms:
        stored_times = [
            int(value) for value in timestamps
            if _f(value) is not None and int(value) > projection_start_ms
        ]
        stored_times.extend(
            int(candle["time"]) * 1000
            for candle in projected_candles
            if int(candle["time"]) * 1000 > projection_start_ms
        )
        for level in (
            active_view.get("projected_high") or sim.get("projected_high") or {},
            active_view.get("projected_low") or sim.get("projected_low") or {},
            active_view.get("projected_close") or sim.get("projected_close") or {},
        ):
            try:
                level_ms = int(level.get("t_ms") or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if level_ms > projection_start_ms:
                stored_times.append(level_ms)
        chart_end_ms = max(stored_times, default=projection_start_ms)
    previous_verdict = sim.get("previous_window_verdict") or {}
    previous_candles = []
    for candle in previous_verdict.get("projected_candles") or []:
        try:
            candle_time = int(candle.get("timestamp_ms"))
        except (TypeError, ValueError, OverflowError):
            continue
        prices = {
            key: _f(candle.get(key))
            for key in ("open", "high", "low", "close")
        }
        if all(value is not None for value in prices.values()):
            previous_candles.append({"time": candle_time // 1000, **prices})
    exact_time = (active_view.get("projected_close") or {}).get("t_ms")
    if exact_time is None:
        exact_time = (sim.get("scenario_a") or {}).get("exact_target_time_ms")
    if exact_time is None:
        exact_time = (sim.get("projected_close") or {}).get(
            "t_ms", sim.get("exact_target_time_ms"))
    def end_badge(values, title, color):
        return ({"price": float(values[-1]["value"]), "title": title, "color": color}
                if values else None)

    axis_badges = [
        badge for badge in (
            {"price": exact_target, "title": "Exact Destination", "color": p["accent"]}
            if exact_target is not None else None,
            end_badge(band68_h, "sigma1_up", p["up"]),
            end_badge(band68_l, "sigma1_dn", p["up"]),
            end_badge(band95_h, "sigma2_up", p["muted"]),
            end_badge(band95_l, "sigma2_dn", p["muted"]),
        ) if badge is not None
    ]
    lines = []
    boxes = []
    dealer_levels = []
    return {"theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "horizon": horizon,
            "candles": candles, "whitespace": [{"time": t} for t in future],
            "path": path,
            "bandHigh": band68_h, "bandLow": band68_l,
            "band95High": band95_h, "band95Low": band95_l,
            "band997High": band997_h, "band997Low": band997_l,
            "projectedCandles": projected_candles,
            "previousWindow": {
                "candles": previous_candles,
                "met": bool(previous_verdict.get("met")),
                "label": "✓ MET" if previous_verdict.get("met") else "✗ MISSED",
                "closeTime": int(previous_verdict.get("window_close_ms") or 0) // 1000,
                "closePrice": (previous_verdict.get("outcome") or {}).get("close"),
            } if previous_candles else None,
            "dealerLevels": dealer_levels,
            "axisBadges": axis_badges,
            "boxes": boxes, "lines": lines,
            "projectedOnly": False,
            "now": cutoff_ms // 1000 if cutoff_ms else projection_start,
            "origin": projection_start,
            "anchorPrice": origin_price,
            "windowClose": chart_end_ms // 1000}


def build_qf_horizon_chart_html(sim: dict, frame, dark: bool = True, height: int = 520,
                                signal: bool = True, now_ms: int | None = None) -> str:
    p = palette(dark, signal)
    payload = json.dumps(
        _clean_chart_payload(qf_horizon_chart_payload(sim, frame, dark, signal, now_ms)),
        separators=(",", ":"), allow_nan=False)
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", payload))


def render_qf_horizon_chart(sim: dict, frame, dark: bool = True, height: int = 520,
                            signal: bool = True, now_ms: int | None = None) -> None:
    components.html(build_qf_horizon_chart_html(sim, frame, dark, height, signal, now_ms),
                    height=height + 24, scrolling=False)


def build_qf_projected_candles_chart_html(sim: dict, frame, dark: bool = True, height: int = 420,
                                          signal: bool = True, now_ms: int | None = None) -> str:
    payload = qf_horizon_chart_payload(sim, frame, dark, signal, now_ms)
    active_view = sim.get("active_scenario_view") or {}
    active_status = str(
        active_view.get("status") or sim.get("plan_status") or ""
    ).upper()
    scenario_b_active = active_status.startswith("SCENARIO B")

    def pkt_time(value):
        if value is None:
            return ""
        return datetime.fromtimestamp(
            (int(value) + 5 * 60 * 60 * 1000) / 1000,
            timezone.utc,
        ).strftime("%Y-%m-%d %H:%M PKT")

    invalidation_a = (
        sim.get("invalidation_a")
        or (sim.get("scenario_a") or {}).get("invalidation_a")
        or sim.get("invalidation") or {}
    )
    invalidation_b = (
        sim.get("invalidation_b")
        or (sim.get("scenario_b_plan") or {}).get("invalidation_b")
        or {}
    )
    high = active_view.get("projected_high") or sim.get("projected_high") or {}
    low = active_view.get("projected_low") or sim.get("projected_low") or {}
    exact_price = (active_view.get("target") or {}).get("price")
    if exact_price is None:
        exact_price = sim.get("exact_target_price")
    if exact_price is None:
        exact_price = (sim.get("scenario_a") or {}).get("exact_target_price")
    exact_time = sim.get("exact_target_time_ms")
    if exact_time is None:
        exact_time = (sim.get("scenario_a") or {}).get("exact_target_time_ms")
    if exact_time is None:
        exact_time = (sim.get("projected_close") or {}).get("t_ms")

    lines, badges = [], []
    def add_line(label, price, kind, color, stamp=""):
        numeric = _f(price)
        if numeric is None or not math.isfinite(float(numeric)):
            return
        title = f"{label} · {stamp}" if stamp else label
        lines.append({
            "price": float(numeric), "kind": kind, "color": color,
            "style": "solid", "title": title,
        })
        badges.append({
            "price": float(numeric), "title": title, "color": color,
        })

    def add_invalidation(levels, label, kind):
        for side, price in (levels or {}).items():
            add_line(
                f"{label} ({side})", price, kind, payload["theme"]["down"])

    add_invalidation(invalidation_a, "Invalidation A", "invalidation")
    add_invalidation(invalidation_b, "Invalidation B", "invalidationB")
    add_line("Projected High", high.get("price"), "high", payload["theme"]["up"],
             pkt_time(high.get("t_ms")))
    add_line("Projected Low", low.get("price"), "low", payload["theme"]["up"],
             pkt_time(low.get("t_ms")))
    add_line("Exact Target", exact_price, "exactTarget", payload["theme"]["accent"],
             pkt_time(exact_time))

    zones = sim.get("trade_zones") or {}
    projected_times = [item["time"] for item in payload["projectedCandles"]]
    zone_start = payload["origin"]
    zone_end = max(projected_times, default=zone_start)
    boxes = []
    for zone_key, label, color in (
        ("short_zone", "Short Reversal Zone", payload["theme"]["down"]),
        ("long_zone", "Long Reversal Zone", payload["theme"]["up"]),
    ):
        zone = zones.get(zone_key) or {}
        zone_low, zone_high = _f(zone.get("low")), _f(zone.get("high"))
        if (zone_low is None or zone_high is None or not math.isfinite(float(zone_low))
                or not math.isfinite(float(zone_high)) or zone_low > zone_high):
            continue
        boxes.append({
            "t1": zone_start, "t2": zone_end,
            "p1": float(zone_low), "p2": float(zone_high),
            "kind": "resistance" if zone_key == "short_zone" else "support",
        })
        add_line(f"{label} low", zone_low, "reversalZone", color)
        add_line(f"{label} high", zone_high, "reversalZone", color)

    payload.update({
        "candles": [],
        "whitespace": [],
        "path": [],
        "bandHigh": [],
        "bandLow": [],
        "band95High": [],
        "band95Low": [],
        "band997High": [],
        "band997Low": [],
        "projectedCandles": [
            {key: candle[key] for key in ("time", "open", "high", "low", "close")}
            for candle in payload["projectedCandles"]
        ],
        "previousWindow": None,
        "dealerLevels": [],
        "axisBadges": badges,
        "lines": lines,
        "boxes": boxes,
    })
    payload["projectedOnly"] = True
    p = palette(dark, signal)
    text = json.dumps(_clean_chart_payload(payload), separators=(",", ":"), allow_nan=False)
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", text))


def render_qf_projected_candles_chart(sim: dict, frame, dark: bool = True, height: int = 420,
                                      signal: bool = True, now_ms: int | None = None) -> None:
    components.html(build_qf_projected_candles_chart_html(sim, frame, dark, height, signal, now_ms),
                    height=height + 24, scrolling=False)
