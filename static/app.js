// static/app.js

async function postTrain(ticker, start, end, seq_len) {
  const resp = await fetch('/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ticker, start_date: start, end_date: end, seq_len })
  });
  if (!resp.ok) {
    const err = await resp.json();
    alert(err.error || 'Server error');
    return null;
  }
  return await resp.json();
}

function clearMetrics() { document.getElementById('metricsCards').innerHTML = ''; }

function metricRow(label, value) {
  const safeVal = (value === null || value === undefined) ? '—' :
    (typeof value === 'number' ? value.toFixed(4) : String(value));
  return `<div class='metric-line'><span>${label}</span><span>${safeVal}</span></div>`;
}

function addMetricCardFlexible(model, metricsObj) {
  const c = document.createElement('div');
  c.className = 'card';
  const lines = Object.keys(metricsObj).map(k => metricRow(k.toUpperCase(), metricsObj[k])).join('');
  c.innerHTML = `
    <div class='metric-title'>${model}</div>
    <div class='metric-block'>
      ${lines}
    </div>
  `;
  document.getElementById('metricsCards').appendChild(c);
}

function showNextPreds(preds, latestErr) {
  const el = document.getElementById('nextPreds');
  el.innerHTML = '';
  const keys = Object.keys(preds);

  keys.forEach(k => {
    const errPct = latestErr && latestErr[k] != null ? `${latestErr[k].toFixed(2)}%` : null;
    const d = document.createElement('div');
    d.className = 'card';
    d.style.marginTop = '8px';
    d.innerHTML = `
      <div class='metric-title'>Next Day (${k.toUpperCase()})</div>
      <div class='metric-value'>${preds[k].toFixed(2)}</div>
      ${errPct ? `<div class='metric-small'>Latest % Error: ${errPct}</div>` : ``}
    `;
    el.appendChild(d);
  });
}

function plotCandle(candle) {
  if (!candle || !candle.dates || candle.dates.length === 0) return;
  const trace = [{
    x: candle.dates,
    open: candle.open,
    high: candle.high,
    low: candle.low,
    close: candle.close,
    type: 'candlestick',
    increasing: { line: { color: '#00cc96' } },
    decreasing: { line: { color: '#ef553b' } }
  }];
  Plotly.newPlot('candle', trace, {
    paper_bgcolor: '#0b1e39',
    plot_bgcolor: '#0b1e39',
    font: { color: '#e6e9ef' },
    margin: { t: 20 },
    title: 'Candlestick Chart'
  });
}

function plotPreds(plot) {
  if (!plot || !plot.dates || plot.dates.length === 0) return;
  const traces = [
    { x: plot.dates, y: plot.true, mode: 'lines', name: 'True', line: { width: 2 } },
    { x: plot.dates, y: plot.rf, mode: 'lines', name: 'RF', line: { dash: 'dot' } },
    { x: plot.dates, y: plot.xgb, mode: 'lines', name: 'XGB', line: { dash: 'dash' } },
    { x: plot.dates, y: plot.lstm, mode: 'lines', name: 'LSTM', line: { dash: 'solid' } },
    { x: plot.dates, y: plot.sarima, mode: 'lines', name: 'SARIMA', line: { dash: 'longdash' } },
  ];
  Plotly.newPlot('preds', traces, {
    paper_bgcolor: '#0b1e39',
    plot_bgcolor: '#0b1e39',
    font: { color: '#e6e9ef' },
    margin: { t: 20 },
    legend: { orientation: 'h', y: -0.2 },
    title: 'Predicted vs True Close Prices'
  });
}

window.addEventListener('DOMContentLoaded', () => {
  const trainBtn = document.getElementById('trainBtn');
  trainBtn.addEventListener('click', async () => {
    const ticker = document.getElementById('ticker').value.trim();
    const start = document.getElementById('start').value;
    const end = document.getElementById('end').value;
    const seq_len = parseInt(document.getElementById('seq_len').value || '60');

    if (!ticker || !start || !end) {
      alert('Please fill all input fields.');
      return;
    }

    trainBtn.disabled = true;
    trainBtn.innerText = 'Training...';

    try {
      const res = await postTrain(ticker, start, end, seq_len);
      trainBtn.disabled = false;
      trainBtn.innerText = 'Train & Predict';
      if (!res) return;

      // Show metrics (dynamic per model)
      clearMetrics();
      const metrics = res.metrics;
      Object.keys(metrics).forEach(modelKey => {
        addMetricCardFlexible(modelKey.toUpperCase(), metrics[modelKey]);
      });

      // Next-day predictions + latest % error (if provided)
      showNextPreds(res.next_day_prediction, res.latest_error_pct);

      // Charts
      plotCandle(res.plot.candle);
      plotPreds(res.plot);

    } catch (err) {
      console.error(err);
      alert('Error during training. Check console for details.');
      trainBtn.disabled = false;
      trainBtn.innerText = 'Train & Predict';
    }
  });
});
