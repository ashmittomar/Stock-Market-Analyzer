
const stockSelect = document.getElementById("stockSelect");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusEl = document.getElementById("status");

const plotConfig = {
  responsive: true,
  displaylogo: false
};

const plotLayout = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#94a3bd", family: "Segoe UI, Arial, sans-serif" },
  margin: { l: 48, r: 20, t: 20, b: 45 },
  xaxis: {
    gridcolor: "#263149",
    linecolor: "#263149",
    rangeslider: { visible: false }
  },
  yaxis: {
    gridcolor: "#263149",
    linecolor: "#263149"
  },
  legend: { orientation: "h", y: 1.12 }
};

function money(value) {
  return Number(value).toLocaleString("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2
  });
}

function number(value, decimals = 2) {
  return Number(value).toFixed(decimals);
}

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
}

function drawChart(elementId, traces, extraLayout = {}) {
  Plotly.react(
    elementId,
    traces,
    { ...plotLayout, ...extraLayout },
    plotConfig
  );
}

function renderCharts(data) {
  const history = data.history;
  const dates = history.map(row => row.date);

  drawChart("priceChart", [
    {
      x: dates,
      y: history.map(row => row.close),
      type: "scatter",
      mode: "lines",
      name: "Adjusted Close",
      line: { color: "#8b9cff", width: 2.5 }
    },
    {
      x: dates,
      y: history.map(row => row.ma20),
      type: "scatter",
      mode: "lines",
      name: "MA20",
      line: { color: "#6de0c0", width: 1.5 }
    },
    {
      x: dates,
      y: history.map(row => row.ma50),
      type: "scatter",
      mode: "lines",
      name: "MA50",
      line: { color: "#ffbe78", width: 1.5 }
    }
  ], {
    height: 420,
    yaxis: { ...plotLayout.yaxis, title: "Price (INR)" }
  });

  drawChart("rsiChart", [
    {
      x: dates,
      y: history.map(row => row.rsi),
      type: "scatter",
      mode: "lines",
      name: "RSI",
      line: { color: "#b69cff", width: 2 }
    }
  ], {
    height: 290,
    yaxis: { ...plotLayout.yaxis, title: "RSI", range: [0, 100] },
    shapes: [
      {
        type: "line",
        xref: "paper",
        x0: 0, x1: 1,
        y0: 70, y1: 70,
        line: { color: "#ff8294", dash: "dash" }
      },
      {
        type: "line",
        xref: "paper",
        x0: 0, x1: 1,
        y0: 30, y1: 30,
        line: { color: "#6de0c0", dash: "dash" }
      }
    ]
  });

  drawChart("macdChart", [
    {
      x: dates,
      y: history.map(row => row.macd),
      type: "scatter",
      mode: "lines",
      name: "MACD",
      line: { color: "#8b9cff", width: 2 }
    },
    {
      x: dates,
      y: history.map(row => row.signal),
      type: "scatter",
      mode: "lines",
      name: "Signal",
      line: { color: "#ffbe78", width: 2 }
    }
  ], {
    height: 290,
    yaxis: { ...plotLayout.yaxis, title: "MACD" }
  });

  const importance = data.importance;

  drawChart("importanceChart", [
    {
      x: importance.map(item => item.importance),
      y: importance.map(item => item.feature),
      type: "bar",
      orientation: "h",
      marker: { color: "#8b9cff" },
      hovertemplate: "%{y}: %{x:.4f}<extra></extra>"
    }
  ], {
    height: Math.max(390, importance.length * 38),
    margin: { l: 125, r: 25, t: 15, b: 45 },
    xaxis: { ...plotLayout.xaxis, title: "Feature importance" },
    yaxis: { ...plotLayout.yaxis, automargin: true }
  });
}

function updateDashboard(data) {
  document.getElementById("price").textContent = money(data.price);

  const returnEl = document.getElementById("dailyReturn");
  returnEl.textContent = `${number(data.daily_return)}%`;
  returnEl.style.color =
    data.daily_return >= 0 ? "var(--green)" : "var(--red)";

  document.getElementById("rsi").textContent = number(data.rsi);
  document.getElementById("volatility").textContent =
    `${number(data.volatility)}%`;

  document.getElementById("asOf").textContent =
    `Market data date: ${data.as_of}`;

  const directionEl = document.getElementById("direction");
  directionEl.textContent = data.prediction;
  directionEl.style.color =
    data.prediction === "UP" ? "var(--green)" : "var(--red)";

  document.getElementById("predictionSymbol").textContent =
    data.prediction === "UP" ? "↗" : "↘";

  document.getElementById("predictionSymbol").classList.toggle(
    "down", data.prediction === "DOWN"
  );

  document.getElementById("probability").textContent =
    `${number(data.probability)}%`;

  document.getElementById("probabilityBar").style.width =
    `${Math.max(0, Math.min(100, data.probability))}%`;

  document.getElementById("accuracy").textContent =
    `${number(data.balanced_accuracy)}%`;

  document.getElementById("testRows").textContent = data.test_rows;

  document.getElementById("predictionDate").textContent =
    `Latest input data: ${data.as_of}. Forecast horizon: next 5 trading sessions.`;

  renderCharts(data);
}

async function analyzeStock() {
  const symbol = stockSelect.value;

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Fetching market data...";
  setStatus("Downloading historical data and training the model. This may take a little while.");

  try {
    const response = await fetch(
      `/api/analyze?symbol=${encodeURIComponent(symbol)}`,
      { cache: "no-store" }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Unable to analyze this stock.");
    }

    updateDashboard(data);

    const fetchedAt = new Date(data.fetched_at_utc).toLocaleTimeString();
    setStatus(
      `${data.name} analyzed successfully. Market data date: ${data.as_of}. ` +
      `Request completed at ${fetchedAt}. The provider may not have real-time prices.`
    );
  } catch (error) {
    console.error(error);
    setStatus(
      `Analysis failed: ${error.message}. Check your internet connection and Flask terminal.`,
      true
    );
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = 'Refresh analysis <span>↗</span>';
  }
}

analyzeBtn.addEventListener("click", analyzeStock);
stockSelect.addEventListener("change", analyzeStock);

// Load the default stock when the website opens.
analyzeStock();
