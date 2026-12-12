// A decorative wireframe, sampled from a height field. No animation loop.
(function () {
  "use strict";
  const canvas = document.querySelector(".mo-plot canvas");
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const W = 660, H = 410;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = W * scale;
  canvas.height = H * scale;
  ctx.scale(scale, scale);

  function line(x, y, u, v, color, width = 1) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function glow(x, y, radius, color) {
    const fill = ctx.createRadialGradient(x, y, 0, x, y, radius);
    fill.addColorStop(0, color);
    fill.addColorStop(1, "transparent");
    ctx.fillStyle = fill;
    ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }
  function cross(x, y, color) {
    line(x - 4, y, x + 4, y, color);
    line(x, y - 4, x, y + 4, color);
  }
  const amber = "#ffbb62", pale = "#ffe2a9";
  for (let i = 0; i < 13; i++) {
    for (let j = 0; j < 9; j++) {
      const x = 30 + i * 50, y = 5 + j * 50;
      ctx.fillStyle = "rgba(151,181,219,.35)";
      ctx.fillRect(x, y, 1.5, 1.5);
      if (i % 4 === 0 && j % 3 === 1) cross(x, y, "#536273");
    }
  }
  glow(360, 160, 190, "rgba(255,149,47,.12)");
  glow(375, 290, 290, "rgba(54,120,204,.14)");

  function hill(x, z, a, b, w, d) {
    return Math.exp(-(((x - a) / w) ** 2 + ((z - b) / d) ** 2));
  }
  function vertex(i, j) {
    const x = i / 50 - 1, z = j / 39 - 1;
    const u = x + 0.12 * Math.sin(4 * z + 3 * x);
    const h = 1.06 * hill(u, z, .13, -.24, .32, .45)
      + .6 * hill(u, z, -.5, .05, .25, .51)
      + .45 * hill(u, z, .59, .14, .24, .46)
      + .22 * hill(x, z, -.11, .57, .37, .25)
      + .065 * Math.sin(8 * x + 2 * z) * Math.cos(6 * z - x)
      + .04 * Math.cos(11 * z + 12 * x);
    const opacity = Math.min(1, (1 - Math.abs(x)) * 5, (1 - Math.abs(z)) * 5);
    return {
      x: 330 + 280 * x + 70 * z,
      y: 273 + 98 * z - 28 * x - h * 193,
      h, opacity
    };
  }
  // Paint the farthest row first, hiding mesh lines behind each ridge.
  const colors = [[85,132,182], [135,181,221], [224,185,154], [255,157,53], [255,210,127]];
  function wire(a, b, alpha) {
    const v = Math.max(0, Math.min(3.99, (a.h + b.h) * 2.1));
    const k = Math.floor(v);
    const rgb = colors[k].map((c, n) => Math.round(c + (colors[k + 1][n] - c) * (v - k)));
    line(a.x, a.y, b.x, b.y, "rgba(" + rgb.join(",") + "," + alpha * a.opacity + ")", .85);
  }
  let last;
  const lights = [];
  for (let j = 0; j <= 78; j++) {
    const row = Array.from({ length: 101 }, (_, i) => vertex(i, j));
    ctx.beginPath();
    row.forEach(p => ctx.lineTo(p.x, p.y));
    ctx.lineTo(row[100].x, H);
    ctx.lineTo(row[0].x, H);
    ctx.fillStyle = "#0e1521";
    ctx.fill();
    for (let i = 1; i < row.length; i++) {
      const p = row[i];
      wire(p, row[i - 1], j % 5 === 0 ? .95 : .64);
      if (last) wire(p, last[i], i % 5 === 0 ? .78 : .43);
      if (p.opacity > .6 && (i * 73 + j * 37 + i * j) % 149 === 0) lights.push(p);
    }
    last = row;
  }

  ctx.globalCompositeOperation = "lighter";
  lights.forEach(p => {
    if (p.y < 110 || p.h < .12) return;
    glow(p.x, p.y, 6, "rgba(255,175,70,.35)");
    ctx.fillStyle = p.h > .32 ? pale : "#adccee";
    ctx.fillRect(p.x - 1, p.y - 1, 2, 2);
  });
  for (const [i, j] of [[16, 41], [60, 28], [80, 48], [46, 62]]) {
    const p = vertex(i, j);
    const y = Math.max(24, p.y - (i === 60 ? 48 : 66));
    ctx.setLineDash([2, 4]);
    line(p.x, p.y, p.x, y, "#b98245");
    ctx.setLineDash([]);
    cross(p.x, y, "#b58347");
    glow(p.x, p.y, 23, "rgba(255,135,30,.6)");
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, 2 * Math.PI);
    ctx.fillStyle = amber;
    ctx.fill();
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI);
    ctx.strokeStyle = "rgba(255,173,73,.55)";
    ctx.stroke();
  }
}());
