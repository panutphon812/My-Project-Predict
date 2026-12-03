// StockSight — กราฟ (Chart.js) ใช้สีตาม DESIGN_GUIDE: ยอดจริง = ฟ้า, พยากรณ์ = ม่วง
const SS = {
  primary: "#2563EB", secondary: "#7C3AED", success: "#10B981", warning: "#F59E0B",
  danger: "#EF4444", neutral: "#64748B", grid: "#EEF2F7",
  months: ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."],
  shortDate(s) { const d = new Date(s + "T00:00:00"); return `${d.getDate()} ${SS.months[d.getMonth()]}`; },
  fmt(v, digits = 1) { return v == null ? "-" : Number(v).toLocaleString("th-TH", { maximumFractionDigits: digits }); },
};

if (window.Chart) {
  Chart.defaults.font.family = "'Inter', 'Prompt', Tahoma, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.color = SS.neutral;
}

function ssGradient(ctx, color) {
  const g = ctx.createLinearGradient(0, 0, 0, ctx.canvas.clientHeight || 300);
  g.addColorStop(0, color + "33");
  g.addColorStop(1, color + "00");
  return g;
}

// กราฟยอดขายจริงเทียบพยากรณ์ {labels, actual, backtest, forecast, today}
function salesChart(canvasId, data, unit = "หน่วย") {
  const el = document.getElementById(canvasId);
  if (!el || !window.Chart) return;
  const ctx = el.getContext("2d");
  const todayIdx = data.labels.indexOf(data.today);
  const todayLine = {
    id: "todayLine",
    afterDraw(chart) {
      if (todayIdx < 0) return;
      const x = chart.scales.x.getPixelForValue(todayIdx);
      const { top, bottom } = chart.chartArea;
      const c = chart.ctx;
      c.save();
      c.strokeStyle = "#CBD5E1"; c.setLineDash([4, 4]); c.beginPath(); c.moveTo(x, top); c.lineTo(x, bottom); c.stroke();
      c.setLineDash([]); c.fillStyle = SS.neutral; c.font = "11px Prompt, Tahoma"; c.textAlign = "center";
      c.fillText("วันล่าสุด", x, top - 4);
      c.restore();
    },
  };
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: data.labels.map(SS.shortDate),
      datasets: [
        { label: "ยอดขายจริง", data: data.actual, borderColor: SS.primary, backgroundColor: ssGradient(ctx, SS.primary),
          fill: true, tension: .3, borderWidth: 2.4, pointRadius: 0, pointHoverRadius: 4, spanGaps: false },
        { label: "พยากรณ์ย้อนหลัง (ตรวจความแม่น)", data: data.backtest, borderColor: SS.secondary, borderDash: [5, 4],
          fill: false, tension: .3, borderWidth: 1.8, pointRadius: 0, pointHoverRadius: 4 },
        { label: "พยากรณ์ 14 วันข้างหน้า", data: data.forecast, borderColor: SS.secondary,
          backgroundColor: ssGradient(ctx, SS.secondary), fill: true, tension: .3, borderWidth: 2.4,
          pointRadius: 0, pointHoverRadius: 4 },
      ],
    },
    options: {
      maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      layout: { padding: { top: 16 } },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (c) => c.raw == null ? null : `${c.dataset.label}: ${SS.fmt(c.raw)} ${unit}` } },
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 10 } },
        y: { beginAtZero: true, grid: { color: SS.grid }, title: { display: true, text: unit } },
      },
    },
    plugins: [todayLine],
  });
}

// กราฟแท่ง/เส้นทั่วไป
function simpleChart(canvasId, type, labels, datasets, opts = {}) {
  const el = document.getElementById(canvasId);
  if (!el || !window.Chart) return;
  return new Chart(el.getContext("2d"), {
    type, data: { labels, datasets },
    options: Object.assign({
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, usePointStyle: true } } },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { color: SS.grid } } },
    }, opts),
  });
}

// ปุ่มที่ใช้เวลานาน: แสดงสถานะกำลังทำงาน
document.addEventListener("submit", (e) => {
  const btn = e.target.querySelector("button[data-busy]");
  if (btn) { btn.disabled = true; btn.dataset.label = btn.innerHTML; btn.innerHTML = btn.dataset.busy; }
});
document.addEventListener("change", (e) => {
  if (e.target.matches("select[data-autosubmit]")) e.target.form.submit();
});
