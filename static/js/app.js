const root = document.documentElement;
const themeToggle = document.getElementById("theme-toggle");
let priceChartType = "line";

// Read chart data from the server-rendered JSON elements.
function readData(id) {
    const source = document.getElementById(id);
    return source ? JSON.parse(source.textContent) : null;
}

// Use the same chart palette and typography in both themes.
function chartLayout(height, yTitle) {
    const style = getComputedStyle(root);
    const line = style.getPropertyValue("--line").trim();
    return {
        height, margin: {l: 68, r: 20, t: 24, b: 52},
        paper_bgcolor: "transparent", plot_bgcolor: "transparent",
        font: {family: "Segoe UI, system-ui, sans-serif", size: 12, color: style.getPropertyValue("--secondary").trim()},
        xaxis: {type: "date", gridcolor: line, rangeslider: {visible: false}},
        yaxis: {title: {text: yTitle}, gridcolor: line, zerolinecolor: line, tickformat: ",.2f"},
        legend: {orientation: "h", y: -0.18}, hovermode: "x unified"
    };
}

// Render a chart or leave a useful message when the CDN is unavailable.
function renderChart(id, traces, layout) {
    const element = document.getElementById(id);
    if (!element) return;
    if (!window.Plotly) {
        element.textContent = "Chart library unavailable. Check your internet connection. The tables remain available.";
        return;
    }
    Plotly.react(element, traces, layout, {responsive: true, displaylogo: false, displayModeBar: false});
}

// Display observed close or OHLC and the direct forecast endpoint, not invented future candles.
function drawPrice() {
    const data = readData("price-data");
    if (!data) return;
    const dark = root.dataset.bsTheme === "dark";
    const accent = dark ? "#8abbd3" : "#245b78";
    const observed = priceChartType === "candle"
        ? {x: data.dates, open: data.open, high: data.high, low: data.low, close: data.close, type: "candlestick", name: "Actual adjusted OHLC", increasing: {line: {color: "#34845e"}}, decreasing: {line: {color: "#b54e4e"}}}
        : {x: data.dates, y: data.close, type: "scatter", mode: "lines", name: "Actual adjusted close", line: {color: dark ? "#d5dbe0" : "#353e48", width: 2}};
    const traces = [observed];

    if (data.predicted_price !== null) {
        traces.push({x: [data.origin, data.target], y: [data.origin_price, data.predicted_price], type: "scatter", mode: "lines+markers", name: "Predicted endpoint (guide)", line: {color: accent, dash: "dash", width: 2}, marker: {size: 7}, hovertemplate: "%{x}<br>%{y:.2f} USD<extra>Endpoint guide</extra>"});
    }

    const layout = chartLayout(360, "Adjusted price (USD)");
    layout.xaxis.range = [data.dates[0], data.target];
    layout.shapes = [
        {type: "rect", xref: "x", yref: "paper", x0: data.origin, x1: data.target, y0: 0, y1: 1, fillcolor: dark ? "rgba(138,187,211,.09)" : "rgba(36,91,120,.08)", line: {width: 0}, layer: "below"},
        ...[data.origin, data.target].map(date => ({type: "line", xref: "x", yref: "paper", x0: date, x1: date, y0: 0, y1: 1, line: {color: accent, width: 1, dash: "dot"}}))
    ];
    layout.annotations = [
        {x: data.origin, y: 1, yref: "paper", text: "Origin", showarrow: false, yanchor: "bottom"},
        {x: data.target, y: 1, yref: "paper", text: "Target", showarrow: false, yanchor: "bottom"}
    ];
    renderChart("price-chart", traces, layout);
}

// Draw the current account and backtest charts independently.
function drawCharts() {
    const accent = root.dataset.bsTheme === "dark" ? "#8abbd3" : "#245b78";
    const equity = readData("equity-data");
    const backtest = readData("backtest-data");
    drawPrice();

    if (equity) {
        const dates = equity.map(row => row.valuation_date);
        renderChart("equity-chart", [{x: dates, y: equity.map(row => row.equity), type: "scatter", mode: "lines+markers", name: "Portfolio", line: {color: accent, width: 2}}], chartLayout(300, "Equity (USD)"));
        renderChart("drawdown-chart", [{x: dates, y: equity.map(row => row.drawdown_pct), type: "scatter", mode: "lines", line: {color: "#b54e4e"}}], chartLayout(180, "Drawdown (%)"));
    }

    if (backtest) {
        const dates = backtest.map(row => row.date);
        const series = [{key: "portfolio", name: "Maximum Sharpe", color: accent, dash: "solid"}, {key: "spy", name: "SPY", color: "#84919b", dash: "dash"}, {key: "equal", name: "Equal weight", color: "#a8a6a0", dash: "dot"}];
        renderChart("backtest-chart", series.map(item => ({x: dates, y: backtest.map(row => row[item.key]), type: "scatter", mode: "lines", name: item.name, line: {color: item.color, dash: item.dash, width: item.key === "portfolio" ? 2.5 : 1.5}})), chartLayout(360, "Equity (USD)"));
        renderChart("backtest-drawdown", [{x: dates, y: backtest.map(row => row.drawdown), type: "scatter", mode: "lines", name: "Drawdown", line: {color: "#b54e4e"}}], chartLayout(180, "Drawdown (%)"));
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
    if (themeToggle) themeToggle.textContent = root.dataset.bsTheme === "dark" ? "Light mode" : "Dark mode";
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

const predictionMode = document.getElementById("prediction-mode");
if (predictionMode) {
    const origin = predictionMode.form.elements.origin;
    const updateOrigin = () => { origin.disabled = predictionMode.value === "current"; };
    predictionMode.addEventListener("change", updateOrigin);
    updateOrigin();
}
updateThemeLabel();
drawCharts();
drawCryptoCharts();
