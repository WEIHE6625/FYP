const root = document.documentElement;
const themeToggle = document.getElementById("theme-toggle");
const chartGroups = new Map();
let priceChartType = "line";
const day = 86400000;

// Read chart data from the server-rendered JSON elements.
function readData(id) {
    const source = document.getElementById(id);
    return source ? JSON.parse(source.textContent) : null;
}

// Plotly date strings without an offset represent calendar dates, not local time.
function dateValue(value) {
    if (typeof value === "number") return value;
    const text = String(value).replace(" ", "T");
    return Date.parse(text.length === 10 || /(?:Z|[+-]\d\d:\d\d)$/.test(text) ? text : `${text}Z`);
}

function plotDate(value) {
    return new Date(value).toISOString().slice(0, 23);
}

// Keep the viewport inside the complete supplied date range.
function boundedRange(group, range) {
    const [first, last] = group.bounds;
    if (!range.every(Number.isFinite)) return [...group.bounds];
    const fullSpan = last - first;
    const span = Math.min(fullSpan, Math.max(Math.min(group.minimumSpan, fullSpan), range[1] - range[0]));
    const start = Math.max(first, Math.min(last - span, range[0]));
    return [start, start + span];
}

function isZoomed(group) {
    return group.range[1] - group.range[0] < group.bounds[1] - group.bounds[0] - 1;
}

// A chart group shares one date range, including equity and drawdown panels.
function chartGroup(name, dates, pad = 0, minimumSpan = day * 2) {
    const times = dates.map(dateValue).filter(Number.isFinite);
    if (!times.length) return null;
    const first = Math.min(...times);
    const last = Math.max(...times);
    const bounds = [first - pad, last + pad];
    if (first === last && !pad) { bounds[0] -= minimumSpan / 4; bounds[1] += minimumSpan / 4; }
    let group = chartGroups.get(name);
    if (!group) {
        group = {bounds, minimumSpan, range: [...bounds], charts: new Map(), busy: false, pending: false, frame: null};
        chartGroups.set(name, group);
    }
    return group;
}

// Fit the vertical scale to the observed points and visible line segments.
function visibleYRange(traces, range) {
    const values = [];
    for (const trace of traces) {
        const xs = trace.x.map(dateValue);
        const candle = trace.type === "candlestick";
        const ys = candle ? trace.close : trace.y;
        for (let i = 0; i < xs.length; i++) {
            if (xs[i] >= range[0] && xs[i] <= range[1]) {
                if (candle) values.push(trace.low[i], trace.high[i]);
                else if (Number.isFinite(ys[i])) values.push(ys[i]);
            }
            if (!candle && i > 0 && xs[i] > xs[i - 1] && Number.isFinite(ys[i]) && Number.isFinite(ys[i - 1])) {
                for (const edge of range) {
                    if (xs[i - 1] < edge && edge < xs[i]) {
                        const fraction = (edge - xs[i - 1]) / (xs[i] - xs[i - 1]);
                        values.push(ys[i - 1] + fraction * (ys[i] - ys[i - 1]));
                    }
                }
            }
        }
    }
    if (!values.length) return null;
    const low = Math.min(...values);
    const high = Math.max(...values);
    const pad = Math.max((high - low) * 0.07, Math.abs(high) * 0.002, 0.01);
    return [low - pad, high + pad];
}

function updateResetButtons(name, group) {
    document.querySelectorAll(`[data-reset-chart="${name}"]`).forEach(button => { button.hidden = !isZoomed(group); });
}

// Coalesce wheel events and keep all charts in a group synchronized.
function updateViewport(name, range) {
    const group = chartGroups.get(name);
    if (!group) return;
    group.range = boundedRange(group, range);
    updateResetButtons(name, group);
    group.pending = true;
    if (group.busy || group.frame !== null) return;
    group.frame = requestAnimationFrame(() => applyViewport(name, group));
}

async function applyViewport(name, group) {
    group.frame = null;
    if (group.busy || !group.pending) return;
    group.pending = false;
    group.busy = true;
    const range = [...group.range];
    try {
        await Promise.all([...group.charts.entries()].map(([element, traces]) => {
            if (!element.layout) return Promise.resolve();
            const changes = {"xaxis.range": range.map(plotDate), "xaxis.autorange": false, dragmode: isZoomed(group) ? "pan" : false};
            const yRange = visibleYRange(traces, range);
            if (yRange) changes["yaxis.range"] = yRange;
            return Plotly.relayout(element, changes);
        }));
    } catch (error) {
        console.error("Chart viewport update failed", error);
    } finally {
        group.busy = false;
        if (group.pending) updateViewport(name, group.range);
    }
}

// Wheel zoom is centered on the pointer; horizontal wheel pans only when zoomed.
function bindChart(element, name, group) {
    if (element.dataset.viewportBound) return;
    element.dataset.viewportBound = "true";
    element.addEventListener("wheel", event => {
        const plot = element.querySelector(".nsewdrag");
        if (!plot) return;
        const rect = plot.getBoundingClientRect();
        if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) return;
        const horizontal = Math.abs(event.deltaX) > Math.abs(event.deltaY) || event.shiftKey;
        const [start, end] = group.range;
        const span = end - start;
        const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? Math.max(rect.width, 1) : 1;
        if (horizontal && !isZoomed(group)) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (horizontal) {
            const delta = (Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY) * unit;
            const shift = delta / Math.max(rect.width, 1) * span;
            updateViewport(name, [start + shift, end + shift]);
        } else {
            const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(rect.width, 1)));
            const anchor = start + fraction * span;
            const factor = Math.exp(Math.max(-2, Math.min(2, event.deltaY * unit * 0.0025)));
            const newSpan = Math.max(Math.min(group.minimumSpan, group.bounds[1] - group.bounds[0]), Math.min(group.bounds[1] - group.bounds[0], span * factor));
            updateViewport(name, [anchor - fraction * newSpan, anchor + (1 - fraction) * newSpan]);
        }
    }, {passive: false, capture: true});
    element.on("plotly_relayout", changes => {
        if (group.busy) return;
        if (changes["xaxis.autorange"]) {
            updateViewport(name, group.bounds);
            return;
        }
        const range = changes["xaxis.range"] || [changes["xaxis.range[0]"], changes["xaxis.range[1]"]];
        if (range.every(value => value !== undefined)) updateViewport(name, range.map(dateValue));
    });
    element.on("plotly_doubleclick", () => {
        updateViewport(name, group.bounds);
        return false;
    });
}

// Use the same chart palette, margins and controls in both themes.
function chartLayout(height, yTitle, legend = true) {
    const style = getComputedStyle(root);
    const line = style.getPropertyValue("--line").trim();
    return {
        height, margin: {l: 102, r: 30, t: 30, b: legend ? 112 : 76},
        paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        font: {family: "Segoe UI, system-ui, sans-serif", size: 12, color: style.getPropertyValue("--secondary").trim()},
        xaxis: {type: "date", gridcolor: line, rangeslider: {visible: false}, title: {text: "Trading date", standoff: 17}, ticks: "outside", ticklen: 7, tickcolor: "transparent", automargin: true},
        yaxis: {title: {text: yTitle, standoff: 14}, gridcolor: line, zerolinecolor: line, tickformat: ",.2f", automargin: true, fixedrange: true},
        legend: {orientation: "h", y: -0.30, yanchor: "top"}, showlegend: legend, hovermode: "x unified"
    };
}

async function renderChart(id, traces, layout, name, group) {
    const element = document.getElementById(id);
    if (!element || !group) return;
    if (!window.Plotly) {
        element.textContent = "Chart library unavailable. Check your internet connection. The tables remain available.";
        return;
    }
    layout.xaxis.range = group.range.map(plotDate);
    layout.xaxis.autorange = false;
    layout.dragmode = isZoomed(group) ? "pan" : false;
    const yRange = visibleYRange(traces, group.range);
    if (yRange) layout.yaxis.range = yRange;
    await Plotly.react(element, traces, layout, {responsive: true, displaylogo: false, displayModeBar: false, scrollZoom: false, doubleClick: false});
    group.charts.set(element, traces);
    bindChart(element, name, group);
    updateResetButtons(name, group);
}

// Display observed close or OHLC, with the forecast endpoint only when present.
function drawPrice() {
    const forecast = readData("price-data");
    const market = readData("market-price-data");
    const data = forecast || market;
    if (!data) return;
    const dark = root.dataset.bsTheme === "dark";
    const accent = dark ? "#8abbd3" : "#245b78";
    const adjusted = data.adjusted ?? Boolean(forecast || market?.adjusted);
    const currency = data.currency || "USD";
    const interval = data.interval_ms || day;
    const observed = priceChartType === "candle"
        ? {x: data.dates, open: data.open, high: data.high, low: data.low, close: data.close, type: "candlestick", name: adjusted ? "Observed adjusted OHLC" : "Observed OHLC", increasing: {line: {color: "#34845e"}}, decreasing: {line: {color: "#b54e4e"}}}
        : {x: data.dates, y: data.close, type: "scatter", mode: "lines", name: adjusted ? "Actual adjusted close" : "Market close", line: {color: dark ? "#d5dbe0" : "#353e48", width: 2}};
    const traces = [observed];
    if (forecast && data.predicted_price !== null) {
        const guideName = data.excursion ? "Predicted excursion level" : "Predicted endpoint (guide)";
        traces.push({x: [data.origin, data.target], y: [data.excursion ? data.predicted_price : data.origin_price, data.predicted_price], type: "scatter", mode: "lines+markers", name: guideName, line: {color: accent, dash: "dash", width: 2}, marker: {size: 7}, hovertemplate: `%{x}<br>%{y:.2f} ${currency}<extra>${guideName}</extra>`});
    }
    const layout = chartLayout(460, adjusted ? `Adjusted price (${currency})` : `Price (${currency})`);
    if (currency === "USDT") layout.xaxis.title.text = "Time (UTC)";
    const group = chartGroup("price", forecast ? [...data.dates, data.target] : data.dates, interval / 2, interval * 2);
    if (forecast) {
        layout.shapes = [
            {type: "rect", xref: "x", yref: "paper", x0: data.origin, x1: data.target, y0: 0, y1: 1, fillcolor: dark ? "rgba(138,187,211,.09)" : "rgba(36,91,120,.08)", line: {width: 0}, layer: "below"},
            ...[data.origin, data.target].map(date => ({type: "line", xref: "x", yref: "paper", x0: date, x1: date, y0: 0, y1: 1, line: {color: accent, width: 1, dash: "dot"}}))
        ];
        layout.annotations = [
            {x: data.origin, y: 1, yref: "paper", text: "Origin", showarrow: false, yanchor: "bottom"},
            {x: data.target, y: 1, yref: "paper", text: "Target", showarrow: false, yanchor: "bottom"}
        ];
    }
    return renderChart("price-chart", traces, layout, "price", group);
}

// Draw the account and backtest charts, with synchronized date viewports.
function drawCharts() {
    const accent = root.dataset.bsTheme === "dark" ? "#8abbd3" : "#245b78";
    const equity = readData("equity-data");
    const backtest = readData("backtest-data");
    drawPrice();
    const cryptoRun = readData("crypto-run-data");
    if (cryptoRun && cryptoRun.length) {
        const dates = cryptoRun.map(row => row.valued_at);
        const group = chartGroup("crypto-run", dates, 0, 7200000);
        renderChart("crypto-equity-chart", [{x: dates, y: cryptoRun.map(row => row.equity), type: "scatter", mode: "lines+markers", name: "Equity", line: {color: accent, width: 2}}], {...chartLayout(360, "Equity (USDT)"), xaxis: {...chartLayout(360, "Equity (USDT)").xaxis, title: {text: "Time (UTC)", standoff: 17}}}, "crypto-run", group);
        renderChart("crypto-drawdown-chart", [{x: dates, y: cryptoRun.map(row => row.drawdown_pct), type: "scatter", mode: "lines+markers", name: "Drawdown", line: {color: "#b54e4e"}}], {...chartLayout(250, "Drawdown (%)", false), xaxis: {...chartLayout(250, "Drawdown (%)", false).xaxis, title: {text: "Time (UTC)", standoff: 17}}}, "crypto-run", group);
    }
    if (equity && equity.length === 1) {
        const row = equity[0];
        const element = document.getElementById("equity-chart");
        if (element) {
            element.classList.add("chart-single");
            element.textContent = `Recorded equity: ${Number(row.equity).toLocaleString("en-US", {style: "currency", currency: "USD"})} · ${row.valuation_date}. A line will appear after another valuation.`;
        }
        const drawdown = document.getElementById("drawdown-chart");
        if (drawdown) {
            drawdown.classList.add("chart-single");
            drawdown.textContent = `Recorded drawdown: ${Number(row.drawdown_pct).toFixed(2)}%.`;
        }
    } else if (equity && equity.length > 1) {
        const dates = equity.map(row => row.valuation_date);
        const group = chartGroup("equity", dates);
        renderChart("equity-chart", [{x: dates, y: equity.map(row => row.equity), type: "scatter", mode: "lines+markers", name: "Portfolio", line: {color: accent, width: 2}}], chartLayout(360, "Equity (USD)"), "equity", group);
        renderChart("drawdown-chart", [{x: dates, y: equity.map(row => row.drawdown_pct), type: "scatter", mode: "lines", line: {color: "#b54e4e"}}], chartLayout(250, "Drawdown (%)", false), "equity", group);
    }
    if (backtest && backtest.length) {
        const dates = backtest.map(row => row.date);
        const group = chartGroup("backtest", dates);
        const series = [{key: "portfolio", name: "Maximum Sharpe", color: accent, dash: "solid"}, {key: "spy", name: "SPY", color: "#84919b", dash: "dash"}, {key: "equal", name: "Equal weight", color: "#a8a6a0", dash: "dot"}];
        renderChart("backtest-chart", series.map(item => ({x: dates, y: backtest.map(row => row[item.key]), type: "scatter", mode: "lines", name: item.name, line: {color: item.color, dash: item.dash, width: item.key === "portfolio" ? 2.5 : 1.5}})), chartLayout(420, "Equity (USD)"), "backtest", group);
        renderChart("backtest-drawdown", [{x: dates, y: backtest.map(row => row.drawdown), type: "scatter", mode: "lines", name: "Drawdown", line: {color: "#b54e4e"}}], chartLayout(250, "Drawdown (%)", false), "backtest", group);
    }
}

// Crypto backtest, policy detail and forecast charts. Colors are fixed per strategy so pages read consistently.
const STRATEGY_COLORS = {B1: "#84919b", B2: "#a8a6a0", M1: "#245b78", M2: "#34845e", M4: "#b7853a", M5: "#8a5a9e"};
const COIN_COLORS = {cash: "#c9ced3", BTC: "#d08b2c", ETH: "#5a6fb0", ADA: "#3a8f8a"};

function drawCryptoCharts() {
    const backtest = readData("crypto-backtest-data");
    if (backtest) {
        const x = backtest.times;
        renderChart("crypto-equity-chart", backtest.series.map(s => ({x, y: s.equity, type: "scatter", mode: "lines", name: `${s.strategy} ${s.label}`, line: {color: STRATEGY_COLORS[s.strategy], width: s.strategy === "B1" ? 2.5 : 1.8, dash: s.strategy === "B1" ? "dash" : "solid"}})), chartLayout(380, "Mean equity (USDT)"));
        renderChart("crypto-drawdown-chart", backtest.series.map(s => ({x, y: s.drawdown, type: "scatter", mode: "lines", name: s.strategy, showlegend: false, line: {color: STRATEGY_COLORS[s.strategy], width: 1.2}})), chartLayout(200, "Drawdown (%)"));
        if (backtest.prices) renderChart("crypto-price-chart", Object.entries(backtest.prices).map(([coin, y]) => ({x, y, type: "scatter", mode: "lines", name: coin, line: {color: COIN_COLORS[coin], width: 1.5}})), chartLayout(200, "Price index (start = 100)"));
    }

    const detail = readData("crypto-detail-data");
    if (detail) {
        const x = detail.times;
        const equityTraces = [{x, y: detail.net, type: "scatter", mode: "lines", name: "Net of costs", line: {color: "#245b78", width: 2}}];
        if (detail.gross) equityTraces.push({x, y: detail.gross, type: "scatter", mode: "lines", name: "Same actions, no costs", line: {color: "#84919b", width: 1.5, dash: "dot"}});
        renderChart("crypto-detail-equity", equityTraces, chartLayout(220, "Equity (USDT)"));
        const layout = chartLayout(300, "Share of equity (%)");
        layout.yaxis.range = [0, 100];
        renderChart("crypto-detail-weights", Object.entries(detail.weights).map(([name, y]) => ({x, y, type: "scatter", mode: "lines", stackgroup: "weights", name: name === "cash" ? "Cash" : name, line: {width: 0.5, color: COIN_COLORS[name]}})), layout);
    }

    const forecast = readData("crypto-forecast-data");
    if (forecast) {
        const dark = root.dataset.bsTheme === "dark";
        const p = forecast.price;
        const priceTraces = [{x: p.times, y: p.close, type: "scatter", mode: "lines", name: "Close", line: {color: dark ? "#d5dbe0" : "#353e48", width: 1.5}}];
        (p.levels || []).forEach(level => priceTraces.push({x: [p.made_at, p.target_time], y: [p.origin_close, level.value], type: "scatter", mode: "lines+markers", name: level.name, line: {color: "#245b78", width: 2, dash: "dash"}, marker: {size: [0, 8]}}));
        const priceLayout = chartLayout(320, "Price (USDT)");
        priceLayout.shapes = [{type: "rect", xref: "x", yref: "paper", x0: p.made_at, x1: p.target_time, y0: 0, y1: 1, fillcolor: "#245b78", opacity: 0.08, line: {width: 0}}];
        renderChart("crypto-forecast-price", priceTraces, priceLayout);
        const x = forecast.chart.times;
        const traces = forecast.regression
            ? [{x, y: forecast.chart.actual, type: "scatter", mode: "lines", name: "Actual (once the horizon has passed)", line: {color: "#84919b", width: 1.2}},
               {x, y: forecast.chart.predicted, type: "scatter", mode: "lines", name: "Predicted", line: {color: "#245b78", width: 1.8}}]
            : Object.entries(forecast.chart.classes).map(([name, y], i) => ({x, y, type: "scatter", mode: "lines", stackgroup: "p", name, line: {width: 0.5, color: ["#34845e", "#a8a6a0", "#b54e4e"][i % 3]}}));
        const trackLayout = chartLayout(300, forecast.regression ? `Value (${forecast.unit})` : "Probability");
        trackLayout.yaxis.tickformat = forecast.unit === "log units" ? ".4f" : ",.2f";
        renderChart("crypto-forecast-chart", traces, trackLayout);
    }
}

// Keep the theme toggle and chart controls accessible.
function updateThemeLabel() {
    if (!themeToggle) return;
    const label = root.dataset.bsTheme === "dark" ? "Switch to light mode" : "Switch to dark mode";
    themeToggle.setAttribute("aria-label", label);
    themeToggle.title = label;
}
if (themeToggle) themeToggle.addEventListener("click", () => {
    root.dataset.bsTheme = root.dataset.bsTheme === "dark" ? "light" : "dark";
    try { localStorage.setItem("investment-theme", root.dataset.bsTheme); } catch (error) {}
    updateThemeLabel();
    drawCharts();
    drawCryptoCharts();
});

const lineButton = document.getElementById("line-chart-button");
const candleButton = document.getElementById("candle-chart-button");
function selectChart(type) {
    priceChartType = type;
    for (const [button, selected] of [[lineButton, type === "line"], [candleButton, type === "candle"]]) {
        if (button) {
            button.classList.toggle("active", selected);
            button.setAttribute("aria-pressed", String(selected));
        }
    }
    drawPrice();
}
if (lineButton) lineButton.addEventListener("click", () => selectChart("line"));
if (candleButton) candleButton.addEventListener("click", () => selectChart("candle"));
for (const button of document.querySelectorAll("[data-reset-chart]")) {
    button.addEventListener("click", () => {
        const name = button.dataset.resetChart;
        const group = chartGroups.get(name);
        if (group) updateViewport(name, group.bounds);
    });
}
const predictionMode = document.getElementById("prediction-mode");
if (predictionMode) {
    const origin = predictionMode.form.elements.origin;
    const updateOrigin = () => { origin.disabled = predictionMode.value === "current"; };
    predictionMode.addEventListener("change", updateOrigin);
    updateOrigin();
}
const horizon = document.getElementById("forecast-horizon");
if (horizon) {
    const updateWindow = () => { document.getElementById("input-window").textContent = `Input window: ${horizon.selectedOptions[0].dataset.window} trading days`; };
    horizon.addEventListener("change", updateWindow);
    updateWindow();
}
const resetDialog = document.getElementById("reset-simulation");
if (resetDialog) {
    document.getElementById("open-reset-simulation").addEventListener("click", () => resetDialog.showModal());
    document.getElementById("close-reset-simulation").addEventListener("click", () => resetDialog.close());
}
for (const select of document.querySelectorAll("[data-submit-on-change]")) {
    select.addEventListener("change", () => select.form.requestSubmit());
}
updateThemeLabel();
drawCharts();
drawCryptoCharts();
