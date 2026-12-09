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
function chartGroup(name, dates, pad = 0, minimumSpan = day * 2, initialRange = null) {
    const times = dates.map(dateValue).filter(Number.isFinite);
    if (!times.length) return null;
    const first = Math.min(...times);
    const last = Math.max(...times);
    const bounds = [first - pad, last + pad];
    if (first === last && !pad) { bounds[0] -= minimumSpan / 4; bounds[1] += minimumSpan / 4; }
    let group = chartGroups.get(name);
    if (!group) {
        group = {bounds, minimumSpan, range: [...bounds], charts: new Map(), busy: false, pending: false, frame: null};
        if (initialRange) group.range = boundedRange(group, initialRange);
        chartGroups.set(name, group);
    }
    return group;
}

// Fit the vertical scale to the observed points and visible line segments.
function visibleYRange(traces, range) {
    const values = [];
    for (const trace of traces) {
        if (trace.yaxis && trace.yaxis !== "y") continue;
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
        await Promise.all([...group.charts.entries()].map(([element, {traces, fixedYRange}]) => {
            if (!element.layout) return Promise.resolve();
            const changes = {"xaxis.range": range.map(plotDate), "xaxis.autorange": false, dragmode: isZoomed(group) ? "pan" : false};
            const yRange = fixedYRange || visibleYRange(traces, range);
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

function utcChartLayout(height, yTitle, legend = true) {
    const layout = chartLayout(height, yTitle, legend);
    layout.xaxis.title.text = "Time (UTC)";
    return layout;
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
    const fixedYRange = layout.yaxis.range;
    const yRange = fixedYRange || visibleYRange(traces, group.range);
    if (yRange) layout.yaxis.range = yRange;
    await Plotly.react(element, traces, layout, {responsive: true, displaylogo: false, displayModeBar: false, scrollZoom: false, doubleClick: false});
    group.charts.set(element, {traces, fixedYRange});
    bindChart(element, name, group);
    updateResetButtons(name, group);
}

function addPriceForecast(data, traces, layout, accent) {
    const origin = data.dates.at(-1);
    const close = data.close.at(-1);
    const style = getComputedStyle(root);
    const colors = Object.fromEntries(["positive", "negative", "muted"].map(tone => [tone, style.getPropertyValue(`--${tone}`).trim()]));
    const levels = [
        {target: "mfe", name: "MFE", color: colors.positive, fill: "rgba(52,132,94,0.16)"},
        {target: "mae", name: "MAE", color: colors.negative, fill: "rgba(181,78,78,0.16)"}
    ];
    for (const {target, name, color, dash, fill} of levels) {
        const points = data.forecast[target];
        if (!points?.length) continue;
        const x = [origin, ...points.map(point => point.date)];
        if (fill) {
            traces.push({x, y: x.map(() => close), type: "scatter", mode: "lines", line: {width: 0},
                         showlegend: false, hoverinfo: "skip"});
        }
        traces.push({x, y: [close, ...points.map(point => point.price)], type: "scatter", mode: "lines+markers", name,
                     line: {color, dash, width: 2}, marker: {size: [0, ...points.map(() => 6)]},
                     ...(fill && {fill: "tonexty", fillcolor: fill}),
                     customdata: ["Last close", ...points.map(point => `${point.horizon} · ${point.change}`)],
                     hovertemplate: `%{customdata}<br>%{x|%b %d %H:%M} ${data.time_zone}<br>%{y:,.2f} USDT<extra>${name}</extra>`});
    }

    const percent = value => `${(value * 100).toFixed(1)}%`;
    const scenario = data.forecast.scenario;
    if (scenario?.length) {
        // A gap marks incompatible model outputs without hiding either endpoint.
        const path = scenario.flatMap(point => point.break_before ? [{date: point.date, price: null}, point] : [point]);
        const hover = path.map(point => point.price === null ? "" : [
            `${point.horizon} · ${point.phase}`,
            point.event ? `TP/Hold/SL: ${point.event} (${percent(point.event_confidence)})` : "TP/Hold/SL: unavailable at this horizon",
            point.trend && `Trend: ${point.trend} (${percent(point.trend_confidence)})`,
            point.lower != null && `MFE/MAE bounds: ${Number(point.lower).toFixed(2)}–${Number(point.upper).toFixed(2)} USDT`
        ].filter(Boolean).join("<br>"));
        traces.push({
            x: [origin, ...path.map(point => point.date)], y: [close, ...path.map(point => point.price)],
            type: "scatter", mode: "lines+markers", name: "Model-implied scenario",
            line: {color: accent, width: 3}, marker: {size: [0, ...path.map(() => 7)]}, connectgaps: false,
            hovertext: ["Forecast origin", ...hover],
            hovertemplate: `%{hovertext}<br>%{x|%b %d %H:%M} ${data.time_zone}<br>%{y:,.2f} USDT<extra>Scenario</extra>`
        });
    }

    const classifiers = [
        {target: "trend_direction", name: "Trend direction", symbol: "circle", row: 2.4},
        {target: "triple_barrier", name: "TP / Hold / SL", symbol: "diamond", row: 0.5}
    ];
    const abbreviations = {"Take profit": "TP", "Stop loss": "SL"};
    for (const {target, name, symbol, row} of classifiers) {
        const points = data.forecast[target];
        if (!points?.length) continue;
        // Classification points share target times with the price chart and use their own vertical space.
        traces.push({x: points.map(point => point.date), y: points.map((_, i) => row + (i % 2) * 0.5), yaxis: "y2",
                     type: "scatter", mode: "markers+text", name, cliponaxis: false,
                     marker: {color: points.map(point => colors[point.tone || "muted"]), symbol, size: 8},
                     text: points.map(point => `${abbreviations[point.label] || point.label}<br>${percent(point.confidence)}`),
                     textposition: "top center", textfont: {size: 10},
                     hovertext: points.map(point => [`${point.horizon} · ${point.date.replace("T", " ").slice(0, 16)} ${data.time_zone}`,
                         ...point.probabilities.map(([label, value]) => `${label} ${percent(value)}`)].join("<br>")),
                     hovertemplate: `%{hovertext}<extra>${name}</extra>`});
    }
    if (traces.some(trace => trace.yaxis === "y2")) {
        layout.height = 550;
        layout.yaxis.domain = [0, 0.70];
        layout.yaxis2 = {domain: [0.73, 1], range: [0, 4], anchor: "x", visible: false, fixedrange: true};
    }
    layout.hovermode = "closest";
    layout.legend.y = -0.19;
    layout.shapes = [{type: "line", xref: "x", yref: "paper", x0: origin, x1: origin, y0: 0, y1: 1,
                      line: {color: accent, width: 1, dash: "dot"}, layer: "below"}];
}

// Display observed close or OHLC and the applicable forecast overlays.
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
    if (currency === "USDT") layout.xaxis.title.text = `Time (${data.time_zone || "UTC"})`;
    const targetDates = Object.values(data.forecast || {}).flatMap(points => points.map(point => point.date));
    const initialRange = targetDates.length
        ? [dateValue(data.dates.at(-1)) - 10 * interval, Math.max(...targetDates.map(dateValue)) + interval / 2]
        : null;
    const group = chartGroup("price", [...data.dates, ...(forecast ? [data.target] : targetDates)], interval / 2, interval * 2, initialRange);
    if (data.actual?.length) {
        traces.push({x: data.actual.map(point => point.date), y: data.actual.map(point => point.price),
                     type: "scatter", mode: "lines+markers", name: "Actual closes after forecast",
                     line: {color: dark ? "#d5dbe0" : "#353e48", dash: "dash", width: 2}, marker: {size: 4},
                     hovertemplate: `%{x|%b %d %H:%M} ${data.time_zone}<br>%{y:,.2f} ${currency}<extra>Actual close</extra>`});
    }
    if (targetDates.length) addPriceForecast(data, traces, layout, accent);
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
        renderChart("crypto-equity-chart", [{x: dates, y: cryptoRun.map(row => row.equity), type: "scatter", mode: "lines+markers", name: "Equity", line: {color: accent, width: 2}}], utcChartLayout(360, "Equity (USDT)"), "crypto-run", group);
        renderChart("crypto-drawdown-chart", [{x: dates, y: cryptoRun.map(row => row.drawdown_pct), type: "scatter", mode: "lines+markers", name: "Drawdown", line: {color: "#b54e4e"}}], utcChartLayout(250, "Drawdown (%)", false), "crypto-run", group);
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
const STRATEGY_COLORS = {B1: "#84919b", B2: "#6b7680", M1: "#245b78", M2: "#34845e", M3: "#245b78", M4: "#b7853a", M5: "#8a5a9e", M6: "#8a5a9e"};
const COIN_COLORS = {cash: "#c9ced3", BTC: "#d08b2c", ETH: "#5a6fb0", ADA: "#3a8f8a"};

function drawCryptoCharts() {
    const backtest = readData("crypto-backtest-data");
    if (backtest) {
        const x = backtest.times;
        const name = "crypto-performance";
        const group = chartGroup(name, x, 0, 7200000);
        renderChart("crypto-equity-chart", backtest.series.map(s => ({x, y: s.equity, type: "scatter", mode: "lines", name: `${s.strategy} ${s.label}`, line: {color: STRATEGY_COLORS[s.strategy], width: s.strategy === "B1" ? 2.5 : 1.8, dash: {B1: "dash", B2: "dot"}[s.strategy] || "solid"}})), utcChartLayout(380, "Mean equity (USDT)"), name, group);
        renderChart("crypto-drawdown-chart", backtest.series.map(s => ({x, y: s.drawdown, type: "scatter", mode: "lines", name: s.strategy, showlegend: false, line: {color: STRATEGY_COLORS[s.strategy], width: 1.2}})), utcChartLayout(250, "Drawdown (%)", false), name, group);
        if (backtest.prices) renderChart("crypto-price-chart", Object.entries(backtest.prices).map(([coin, y]) => ({x, y, type: "scatter", mode: "lines", name: coin, line: {color: COIN_COLORS[coin], width: 1.5}})), utcChartLayout(250, "Price index (start = 100)"), name, group);
    }

    const detail = readData("crypto-detail-data");
    if (detail) {
        const x = detail.times;
        const name = "crypto-detail";
        const group = chartGroup(name, x, 0, 7200000);
        const equityTraces = [{x, y: detail.net, type: "scatter", mode: "lines", name: "Net of costs", line: {color: "#245b78", width: 2}}];
        if (detail.gross) equityTraces.push({x, y: detail.gross, type: "scatter", mode: "lines", name: "Same actions, no costs", line: {color: "#84919b", width: 1.5, dash: "dot"}});
        renderChart("crypto-detail-equity", equityTraces, utcChartLayout(250, "Equity (USDT)"), name, group);
        const layout = utcChartLayout(300, "Share of equity (%)");
        layout.yaxis.range = [0, 100];
        layout.legend.y = -0.5;  // Below the axis title on this shorter chart.
        renderChart("crypto-detail-weights", Object.entries(detail.weights).map(([asset, y]) => ({x, y, type: "scatter", mode: "lines", stackgroup: "weights", name: asset === "cash" ? "Cash" : asset, line: {width: 0.5, color: COIN_COLORS[asset]}})), layout, name, group);
        if (detail.orders) drawOrders(detail.orders, name, group);
    }

    const forecast = readData("crypto-forecast-data");
    if (forecast) {
        const x = forecast.chart.times;
        const name = "crypto-forecast";
        const group = chartGroup(name, x, 0, forecast.interval_ms * 2);
        const traces = forecast.regression
            ? [{x, y: forecast.chart.actual, type: "scatter", mode: "lines", name: "Actual (once the horizon has passed)", line: {color: "#84919b", width: 1.2}},
               {x, y: forecast.chart.predicted, type: "scatter", mode: "lines", name: "Predicted", line: {color: "#245b78", width: 1.8}}]
            : Object.entries(forecast.chart.classes).map(([name, y], i) => ({x, y, type: "scatter", mode: "lines", stackgroup: "p", name, line: {width: 0.5, color: ["#34845e", "#a8a6a0", "#b54e4e"][i % 3]}}));
        const trackLayout = utcChartLayout(300, forecast.regression ? `Value (${forecast.unit})` : "Probability");
        if (forecast.regression) {
            trackLayout.yaxis.tickformat = forecast.unit === "log units" ? ".4f" : ",.2f";
        } else {
            trackLayout.yaxis.range = [0, 1];
            trackLayout.yaxis.tickformat = ".0%";
        }
        renderChart("crypto-forecast-chart", traces, trackLayout, name, group);
    }
}

// One chart per coin (their prices differ by orders of magnitude): the hourly price with the policy's buys (green, up)
// and sells (red, down). Each point's tooltip gives the fill details.
function signed(value) {
    return `${value >= 0 ? "+" : "-"}${Math.abs(value).toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
}

function drawOrders(orders, name, group) {
    const style = getComputedStyle(root);
    const ring = style.getPropertyValue("--surface").trim();
    const sides = {buy: {label: "Buy", color: style.getPropertyValue("--positive").trim(), symbol: "triangle-up"},
                   sell: {label: "Sell", color: style.getPropertyValue("--negative").trim(), symbol: "triangle-down"}};
    for (const [coin, series] of Object.entries(orders.prices)) {
        const traces = [{x: series.times, y: series.price, type: "scatter", mode: "lines", name: coin, line: {color: COIN_COLORS[coin], width: 2},
                         hovertemplate: `${coin} %{y:,.4f} USDT<br>%{x|%Y-%m-%d %H:%M} UTC<extra></extra>`}];
        for (const [side, look] of Object.entries(sides)) {
            const fills = orders.fills.filter(f => f.coin === coin && f.side === side);
            traces.push({x: fills.map(f => f.filled_at), y: fills.map(f => f.price), type: "scatter", mode: "markers", name: look.label,
                         marker: {color: look.color, symbol: look.symbol, size: 11, line: {color: ring, width: 1.5}},
                         customdata: fills.map(f => [f.quantity, f.notional, f.fee, f.profit == null ? "-" : `${signed(f.profit)} USDT (${signed(f.profit_pct)}%)`]),
                         hovertemplate: `<b>${look.label} ${coin}</b><br>%{x|%Y-%m-%d %H:%M} UTC<br>Quantity %{customdata[0]:.6f}<br>Fill price %{y:,.4f} USDT<br>Value %{customdata[1]:,.2f} USDT<br>Fee %{customdata[2]:.4f} USDT`
                             + (side === "sell" && fills.some(f => f.profit != null) ? "<br>Profit %{customdata[3]}" : "") + "<extra></extra>"});
        }
        const layout = utcChartLayout(230, `${coin} (USDT)`, false);
        layout.hovermode = "closest";
        layout.hoverlabel = {align: "left"};
        layout.margin.b = 56;
        layout.xaxis.title.text = coin === "ADA" ? "Time (UTC)" : "";
        layout.yaxis.tickformat = coin === "ADA" ? ",.4f" : ",.0f";
        renderChart(`crypto-orders-${coin}`, traces, layout, name, group);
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
