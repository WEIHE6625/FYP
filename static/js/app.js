const root = document.documentElement;
const toggle = document.getElementById("theme-toggle");

function drawCharts() {
    const source = document.getElementById("equity-data");
    if (!source) return;
    if (!window.Plotly) {
        document.getElementById("equity-chart").textContent = "Chart library unavailable. Check your internet connection.";
        return;
    }
    const records = JSON.parse(source.textContent);
    const dates = records.map(row => row.valuation_date);
    const dark = root.dataset.bsTheme === "dark";
    const layout = {margin: {l: 60, r: 15, t: 15, b: 40}, height: 280, paper_bgcolor: "transparent", plot_bgcolor: "transparent", font: {color: dark ? "#dce5ee" : "#35414e"}, xaxis: {type: "date"}, yaxis: {title: "Equity (USD)"}};
    Plotly.react("equity-chart", [{x: dates, y: records.map(row => row.equity), type: "scatter", mode: "lines+markers", line: {color: "#279987"}}], layout, {responsive: true, displayModeBar: false});
    Plotly.react("drawdown-chart", [{x: dates, y: records.map(row => row.drawdown_pct), type: "scatter", fill: "tozeroy", line: {color: "#bb6370"}}], {...layout, height: 200, yaxis: {title: "Drawdown (%)"}}, {responsive: true, displayModeBar: false});
}

root.dataset.bsTheme = localStorage.getItem("investment-theme") === "dark" ? "dark" : "light";
if (toggle) toggle.addEventListener("click", () => {
    root.dataset.bsTheme = root.dataset.bsTheme === "dark" ? "light" : "dark";
    localStorage.setItem("investment-theme", root.dataset.bsTheme);
    drawCharts();
});
drawCharts();
