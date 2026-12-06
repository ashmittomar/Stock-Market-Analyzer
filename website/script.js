
const stockSelect = document.getElementById("stockSelect");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusEl = document.getElementById("status");

const plotConfig = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
    toImageButtonOptions: {
        format: "png",
        filename: "stock-market-chart",
        scale: 2
    }
};

const palette = {
    ink: "#e8f5ee",
    muted: "#91a99b",
    grid: "#20372c",
    green: "#00e676",
    greenLight: "#70f0ad",
    slate: "#8aa397",
    amber: "#d8b56d",
    red: "#ff667a"
};

const plotLayout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: {
        color: palette.muted,
        family: "DM Sans, Segoe UI, Arial, sans-serif",
        size: 11
    },
    margin: { l: 55, r: 20, t: 22, b: 48 },
    hovermode: "x unified",
    hoverlabel: {
        bgcolor: "#102019",
        bordercolor: "#245b3e",
        font: {
            color: "#e8f5ee",
            family: "DM Sans, Segoe UI, Arial, sans-serif"
        }
    },
    xaxis: {
        gridcolor: "rgba(0,0,0,0)",
        linecolor: palette.grid,
        tickfont: { color: palette.muted },
        titlefont: { color: palette.muted },
        rangeslider: { visible: false },
        zerolinecolor: palette.grid
    },
    yaxis: {
        gridcolor: palette.grid,
        zerolinecolor: palette.grid,
        linecolor: "rgba(0,0,0,0)",
        tickfont: { color: palette.muted },
        titlefont: { color: palette.muted }
    },
    legend: {
        orientation: "h",
        y: 1.14,
        x: 0,
        font: {
            size: 10,
            color: palette.muted
        }
    }
};

// Format stock price in Indian Rupees
function money(value) {
    return Number(value).toLocaleString("en-IN", {
        style: "currency",
        currency: "INR",
        maximumFractionDigits: 2
    });
}

// Format numerical values
function number(value, decimals = 2) {
    if (
        value === null ||
        value === undefined ||
        !Number.isFinite(Number(value))
    ) {
        return "—";
    }

    return Number(value).toFixed(decimals);
}

// Format percentages
function percent(value) {
    return value === null || value === undefined
        ? "—"
        : `${number(value)}%`;
}

// Update status message
function setStatus(message, isError = false) {
    statusEl.textContent = message;
    statusEl.classList.toggle("error", isError);
}

// Draw Plotly chart
function drawChart(elementId, traces, extraLayout = {}) {
    const el = document.getElementById(elementId);

    if (!el || !window.Plotly) return;

    Plotly.react(
        el,
        traces,
        { ...plotLayout, ...extraLayout },
        plotConfig
    );
}

// Create reusable line chart trace
function lineTrace(x, y, name, color, width = 2) {
    return {
        x,
        y,
        type: "scatter",
        mode: "lines",
        name,
        line: {
            color,
            width,
            shape: "spline",
            smoothing: 0.35
        },
        connectgaps: false
    };
}

// Render all dashboard charts
function renderCharts(data) {
    const history = Array.isArray(data.history)
        ? data.history
        : [];

    const dates = history.map(row => row.date);

    // Stock price chart
    drawChart("priceChart", [
        {
            ...lineTrace(
                dates,
                history.map(row => row.close),
                "Adjusted close",
                palette.green,
                2.6
            ),
            fill: "tozeroy",
            fillcolor: "rgba(0,230,118,.12)"
        },
        lineTrace(
            dates,
            history.map(row => row.ma20),
            "MA20",
            palette.slate,
            1.6
        ),
        lineTrace(
            dates,
            history.map(row => row.ma50),
            "MA50",
            palette.amber,
            1.6
        )
    ], {
        height: 410,
        yaxis: {
            ...plotLayout.yaxis,
            title: {
                text: "Price (INR)",
                font: { size: 11 }
            }
        }
    });

    // RSI chart
    drawChart("rsiChart", [
        lineTrace(
            dates,
            history.map(row => row.rsi),
            "RSI",
            "#62d6ad",
            2.2
        )
    ], {
        height: 285,
        yaxis: {
            ...plotLayout.yaxis,
            title: "RSI",
            range: [0, 100]
        },
        shapes: [
            {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 70,
                y1: 70,
                line: {
                    color: "#ff7185",
                    dash: "dash",
                    width: 1
                }
            },
            {
                type: "line",
                xref: "paper",
                x0: 0,
                x1: 1,
                y0: 30,
                y1: 30,
                line: {
                    color: "#00c875",
                    dash: "dash",
                    width: 1
                }
            }
        ]
    });

    // MACD chart
    drawChart("macdChart", [
        lineTrace(
            dates,
            history.map(row => row.macd),
            "MACD",
            palette.green,
            2
        ),
        lineTrace(
            dates,
            history.map(row => row.signal),
            "Signal",
            palette.amber,
            1.8
        )
    ], {
        height: 285,
        yaxis: {
            ...plotLayout.yaxis,
            title: "MACD"
        }
    });

    // Feature importance chart
    const importance = Array.isArray(data.importance)
        ? data.importance
        : [];

    drawChart("importanceChart", [
        {
            x: importance.map(item => item.importance),
            y: importance.map(item => item.feature),
            type: "bar",
            orientation: "h",
            marker: {
                color: importance.map((_, i) =>
                    i === 0 ? palette.green : "#287d57"
                ),
                cornerradius: 5
            },
            hovertemplate: "%{y}: %{x:.4f}<extra></extra>"
        }
    ], {
        height: Math.max(360, importance.length * 38),
        margin: {
            l: 130,
            r: 25,
            t: 12,
            b: 45
        },
        xaxis: {
            ...plotLayout.xaxis,
            title: "Feature importance"
        },
        yaxis: {
            ...plotLayout.yaxis,
            automargin: true,
            autorange: "reversed"
        },
        showlegend: false
    });
}

// Render confusion matrix
function renderConfusionMatrix(matrix) {
    const target = document.getElementById("confusionMatrix");

    if (!target) return;

    if (
        !Array.isArray(matrix) ||
        matrix.length !== 2 ||
        matrix.some(row =>
            !Array.isArray(row) || row.length !== 2
        )
    ) {
        target.innerHTML =
            '<p class="metric-caption">Confusion matrix is not available from the API yet.</p>';
        return;
    }

    const [[tn, fp], [fn, tp]] = matrix;

    target.innerHTML = `
        <table aria-label="Confusion matrix">
            <thead>
                <tr>
                    <th></th>
                    <th colspan="2">Predicted class</th>
                </tr>
                <tr>
                    <th>Actual class</th>
                    <th>DOWN (0)</th>
                    <th>UP (1)</th>
                </tr>
            </thead>

            <tbody>
                <tr>
                    <th>DOWN (0)</th>
                    <td class="diagonal">${tn}</td>
                    <td class="off-diagonal">${fp}</td>
                </tr>

                <tr>
                    <th>UP (1)</th>
                    <td class="off-diagonal">${fn}</td>
                    <td class="diagonal">${tp}</td>
                </tr>
            </tbody>
        </table>
    `;
}

// Update dashboard values
function updateDashboard(data) {

    // Stock metrics
    document.getElementById("price").textContent =
        money(data.price);

    const returnEl = document.getElementById("dailyReturn");

    returnEl.textContent = percent(data.daily_return);

    returnEl.style.color =
        Number(data.daily_return) >= 0
            ? "var(--green)"
            : "var(--red)";

    document.getElementById("rsi").textContent =
        number(data.rsi);

    document.getElementById("volatility").textContent =
        percent(data.volatility);

    document.getElementById("asOf").textContent =
        `Market data date: ${data.as_of}`;

    // Prediction
    const directionEl = document.getElementById("direction");

    directionEl.textContent = data.prediction || "—";

    directionEl.style.color =
        data.prediction === "UP"
            ? "var(--green)"
            : "var(--red)";

    document.getElementById("predictionSymbol").textContent =
        data.prediction === "UP" ? "↗" : "↘";

    document.getElementById("predictionSymbol")
        .classList.toggle(
            "down",
            data.prediction === "DOWN"
        );

    // Prediction probability
    document.getElementById("probability").textContent =
        percent(data.probability);

    document.getElementById("probabilityBar").style.width =
        `${Math.max(
            0,
            Math.min(100, Number(data.probability) || 0)
        )}%`;

    // Model evaluation
    document.getElementById("accuracy").textContent =
        percent(data.balanced_accuracy);

    document.getElementById("testRows").textContent =
        data.test_rows ?? "—";

    document.getElementById("rocAuc").textContent =
        percent(data.roc_auc);

    // Additional metrics
    document.getElementById("accuracyScore").textContent =
        percent(data.accuracy);

    document.getElementById("precisionScore").textContent =
        percent(data.precision);

    document.getElementById("recallScore").textContent =
        percent(data.recall);

    document.getElementById("f1Score").textContent =
        percent(data.f1_score);

    // Prediction date and horizon
    document.getElementById("predictionDate").textContent =
        `Latest input data: ${data.as_of}. Forecast horizon: next ${
            data.prediction_horizon_days || 5
        } trading sessions.`;

    // Visualizations
    renderConfusionMatrix(data.confusion_matrix);
    renderCharts(data);
}

// Analyze selected stock
async function analyzeStock() {

    const symbol = stockSelect.value;

    analyzeBtn.disabled = true;

    analyzeBtn.innerHTML =
        '<span class="button-icon">◌</span> Loading analysis...';

    setStatus(
        "Retrieving historical market data and evaluating the selected stock. This may take a moment."
    );

    try {

        const response = await fetch(
            `/api/analyze?symbol=${encodeURIComponent(symbol)}`,
            { cache: "no-store" }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Unable to analyze this stock."
            );
        }

        updateDashboard(data);

        const fetchedAt = data.fetched_at_utc
            ? new Date(data.fetched_at_utc).toLocaleTimeString()
            : "just now";

        setStatus(
            `${data.name} (${data.symbol}) analyzed. Latest market data: ${data.as_of}. Retrieved ${fetchedAt}. Provider data may not be real-time.`
        );

    } catch (error) {

        console.error(error);

        setStatus(
            `Analysis failed: ${error.message}. Check your internet connection and Flask terminal.`,
            true
        );

    } finally {

        analyzeBtn.disabled = false;

        analyzeBtn.innerHTML =
            '<span class="button-icon">↻</span> Refresh analysis';
    }
}

// Event listeners
analyzeBtn.addEventListener("click", analyzeStock);

stockSelect.addEventListener("change", analyzeStock);

// Load initial stock analysis
analyzeStock();
