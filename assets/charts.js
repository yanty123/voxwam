/* Cross-method LIBERO & LIBERO-Plus comparisons + Policy Scale Pareto plot.
 * Validated 3-series all-pairs CVD-safe palette (Slots 1-3: Blue, Orange, Aqua).
 */
(function () {
  'use strict';
  const q = sel => document.querySelector(sel);
  const qa = sel => Array.from(document.querySelectorAll(sel));

  const BENCHMARKS = [
    { name: 'VoxWAM (Ours)', family: 'ours', slot: '--series-1', paramsB: 0.8, ditM: 213.7, ext: 'No web-video backbone or large external robot corpus', libero: 98.35, plusCam: 92.62, plusRob: 73.03, plusLang: 85.82, plusLight: 95.53, plusBg: 86.06, plusNoise: 95.07, plusLay: 84.52, plusOverall: 87.34 },
    { name: 'UNITAS*', family: '3d', slot: '--series-2', paramsB: 1.7, ditM: 1082.3, ext: '9-source (~100k+ robot ep.)', libero: 99.80, plusCam: 82.10, plusRob: 94.20, plusLang: 85.00, plusLight: 98.10, plusBg: 96.30, plusNoise: 84.50, plusLay: 87.70, plusOverall: 89.10 },
    { name: 'Flex-pi*', family: '3d', slot: '--series-2', paramsB: 6.0, ditM: 6000, ext: '500 hrs + web video', libero: 98.50, plusCam: 73.70, plusRob: 53.10, plusLang: 84.30, plusLight: 91.90, plusBg: 93.80, plusNoise: 93.40, plusLay: 82.90, plusOverall: 80.90 },
    { name: 'PrismWAM', family: '3d', slot: '--series-2', paramsB: 6.0, ditM: 6000, ext: '2.3k hrs + web video', libero: 99.35, plusCam: 60.60, plusRob: 67.61, plusLang: 92.13, plusLight: 99.65, plusBg: 99.54, plusNoise: 67.46, plusLay: 81.70, plusOverall: 79.44 },
    { name: '4D-WAM', family: '3d', slot: '--series-2', paramsB: 6.0, ditM: 6000, ext: '1B+ web videos', libero: 98.60, plusCam: 45.15, plusRob: 64.26, plusLang: 90.63, plusLight: 94.29, plusBg: 57.71, plusNoise: 69.08, plusLay: 79.21, plusOverall: 71.01 },
    { name: 'Cosmos Policy', family: 'video', slot: '--series-3', paramsB: 2.0, ditM: 2000, ext: '1M+ web videos', libero: 98.50, plusCam: 75.80, plusRob: 63.30, plusLang: 81.70, plusLight: 96.50, plusBg: 88.90, plusNoise: 92.70, plusLay: 82.20, plusOverall: 82.20 },
    { name: 'Faster-WAM', family: 'video', slot: '--series-3', paramsB: 6.0, ditM: 6000, ext: '1B+ web videos', libero: 99.00, plusCam: 53.80, plusRob: 71.60, plusLang: 94.70, plusLight: 96.30, plusBg: 61.30, plusNoise: 63.60, plusLay: 79.10, plusOverall: 73.60 },
    { name: 'LingBot-VA', family: 'video', slot: '--series-3', paramsB: 5.3, ditM: 5300, ext: '16k hrs + web video', libero: 98.50, plusCam: 40.90, plusRob: 83.00, plusLang: 86.40, plusLight: 82.30, plusBg: 53.10, plusNoise: 64.40, plusLay: 76.20, plusOverall: 69.50 },
    { name: 'Fast-WAM', family: 'video', slot: '--series-3', paramsB: 6.0, ditM: 6000, ext: '1B+ web videos', libero: 97.60, plusCam: 16.40, plusRob: 44.50, plusLang: 68.90, plusLight: 78.20, plusBg: 53.70, plusNoise: 37.70, plusLay: 60.70, plusOverall: 51.50 },
    { name: 'OpenVLA-OFT', family: 'video', slot: '--series-3', paramsB: 7.5, ditM: 7500, ext: '970k robot episodes', libero: 97.10, plusCam: 56.40, plusRob: 31.90, plusLang: 79.50, plusLight: 88.70, plusBg: 93.30, plusNoise: 75.80, plusLay: 74.20, plusOverall: 69.60 },
    { name: 'pi_0.5', family: 'video', slot: '--series-3', paramsB: 3.0, ditM: 3000, ext: '>10k robot hrs', libero: 96.90, plusCam: 75.40, plusRob: 77.50, plusLang: 85.60, plusLight: 96.90, plusBg: 94.60, plusNoise: 89.70, plusLay: 85.70, plusOverall: 85.70 }
  ];

  function bindTooltip(el, htmlFn) {
    const tip = q('#viz-tooltip');
    const show = e => {
      tip.innerHTML = htmlFn();
      tip.classList.add('visible');
      const x = (e.clientX || 240) + 14, y = (e.clientY || 240) + 14;
      tip.style.left = Math.min(x, window.innerWidth - 280) + 'px';
      tip.style.top = Math.min(y, window.innerHeight - 120) + 'px';
    };
    const hide = () => tip.classList.remove('visible');
    el.addEventListener('mousemove', show);
    el.addEventListener('focus', show);
    el.addEventListener('mouseleave', hide);
    el.addEventListener('blur', hide);
  }

  function renderBenchmarkChart(metricKey) {
    const host = q('#benchmark-svg-wrap');
    const rows = [...BENCHMARKS].filter(d => d[metricKey] != null).sort((a, b) => b[metricKey] - a[metricKey]);
    const W = 560, rowH = 32, topPad = 8, bottomPad = 28, leftPad = 136, rightPad = 56;
    const H = topPad + rows.length * rowH + bottomPad;
    const plotW = W - leftPad - rightPad;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cross-method LIBERO and LIBERO-Plus success comparison">`;
    [0, 25, 50, 75, 100].forEach(t => {
      const x = leftPad + (t / 100) * plotW;
      svg += `<line x1="${x}" y1="${topPad}" x2="${x}" y2="${H - bottomPad}" stroke="var(--grid-hairline)" stroke-width="1"/>`;
      svg += `<text x="${x}" y="${H - 8}" text-anchor="middle" fill="var(--text-muted)" font-size="11" style="font-variant-numeric:tabular-nums">${t}%</text>`;
    });

    rows.forEach((r, i) => {
      const y = topPad + i * rowH;
      const barH = 17, by = y + (rowH - barH) / 2;
      const bw = Math.max(2, (r[metricKey] / 100) * plotW);
      const isOurs = r.family === 'ours';
      const rr = Math.min(4, bw / 2);
      const path = `M${leftPad},${by} H${leftPad + bw - rr} Q${leftPad + bw},${by} ${leftPad + bw},${by + rr} V${by + barH - rr} Q${leftPad + bw},${by + barH} ${leftPad + bw - rr},${by + barH} H${leftPad} Z`;
      const showLbl = isOurs || i === 0 || i === rows.length - 1;
      svg += `<g class="bar-hit" data-idx="${i}" tabindex="0" style="cursor:pointer;outline:none">
        <rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>
        <text x="${leftPad - 10}" y="${y + rowH / 2 + 4}" text-anchor="end" fill="${isOurs ? 'var(--text-primary)' : 'var(--text-secondary)'}" font-size="12" font-weight="${isOurs ? 700 : 500}">${r.name}</text>
        <path d="${path}" fill="var(${r.slot})" opacity="${isOurs ? 1 : 0.86}"/>
        ${showLbl ? `<text x="${leftPad + bw + 7}" y="${y + rowH / 2 + 4}" fill="var(--text-primary)" font-size="11.5" font-weight="${isOurs ? 700 : 500}" style="font-variant-numeric:tabular-nums">${r[metricKey].toFixed(1)}%</text>` : ''}
      </g>`;
    });
    svg += `</svg>`;
    host.innerHTML = svg;

    host.querySelectorAll('.bar-hit').forEach(g => {
      const r = rows[Number(g.dataset.idx)];
      bindTooltip(g, () => `<strong>${r.name}</strong><br>Success: <b>${r[metricKey].toFixed(2)}%</b><br>Policy Scale: ${r.paramsB.toFixed(1)}B<br>External Data: ${r.ext}`);
    });
  }

  function renderScaleScatter(yMetric) {
    const host = q('#pareto-svg-wrap');
    const W = 500, H = 352, leftPad = 48, rightPad = 26, topPad = 18, bottomPad = 42;
    const plotW = W - leftPad - rightPad, plotH = H - topPad - bottomPad;
    const logMax = Math.log10(9.0), logMin = Math.log10(0.55);
    const xOf = b => leftPad + ((logMax - Math.log10(b)) / (logMax - logMin)) * plotW;
    const yMin = yMetric === 'plusCam' ? 10 : yMetric === 'plusNoise' ? 30 : 45;
    const yOf = v => topPad + ((100 - v) / (100 - yMin)) * plotH;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Policy parameter scale versus LIBERO-Plus accuracy across methods">`;
    const yTicks = yMin === 10 ? [20, 40, 60, 80, 100] : yMin === 30 ? [40, 60, 80, 100] : [50, 65, 80, 95];
    yTicks.forEach(t => {
      const y = yOf(t);
      svg += `<line x1="${leftPad}" y1="${y}" x2="${W - rightPad}" y2="${y}" stroke="var(--grid-hairline)" stroke-width="1"/>`;
      svg += `<text x="${leftPad - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="11" style="font-variant-numeric:tabular-nums">${t}%</text>`;
    });

    [8.0, 6.0, 3.0, 1.7, 0.8].forEach(b => {
      const x = xOf(b);
      svg += `<line x1="${x}" y1="${topPad}" x2="${x}" y2="${H - bottomPad}" stroke="var(--grid-hairline)" stroke-width="1"/>`;
      svg += `<text x="${x}" y="${H - bottomPad + 16}" text-anchor="middle" fill="var(--text-muted)" font-size="11" style="font-variant-numeric:tabular-nums">${b}B</text>`;
    });
    svg += `<text x="${leftPad + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="var(--text-secondary)" font-size="11.5" font-weight="600">Policy Parameters (log scale · Smaller &amp; Faster →)</text>`;

    const directNames = new Set(['VoxWAM (Ours)', 'UNITAS*', 'Faster-WAM', 'Fast-WAM', 'Cosmos Policy']);
    const pts = BENCHMARKS.filter(d => d[yMetric] != null);

    pts.forEach((d, idx) => {
      const cx = xOf(d.paramsB), cy = yOf(d[yMetric]);
      const isOurs = d.family === 'ours';
      const r = isOurs ? 8.5 : 6.2;
      let lx = cx - 10, ly = cy + 4, anchor = 'end';
      if (d.paramsB >= 5.5) { lx = cx + 10; anchor = 'start'; }
      if (d.name === 'UNITAS*') { ly = cy - 11; lx = cx; anchor = 'middle'; }
      if (d.name === 'VoxWAM (Ours)') { ly = cy - 13; lx = cx - 4; anchor = 'end'; }

      svg += `<g class="pt-hit" data-idx="${idx}" tabindex="0" style="cursor:pointer;outline:none">
        <circle cx="${cx}" cy="${cy}" r="14" fill="transparent"/>
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="var(${d.slot})" stroke="var(--surface-1)" stroke-width="2"/>
        ${directNames.has(d.name) ? `<text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="${isOurs ? 'var(--text-primary)' : 'var(--text-secondary)'}" font-size="${isOurs ? 12 : 11}" font-weight="${isOurs ? 700 : 500}">${d.name}${isOurs ? ` (${d[yMetric].toFixed(1)}%)` : ''}</text>` : ''}
      </g>`;
    });
    svg += `</svg>`;
    host.innerHTML = svg;

    host.querySelectorAll('.pt-hit').forEach(g => {
      const d = pts[Number(g.dataset.idx)];
      bindTooltip(g, () => `<strong>${d.name}</strong><br>Accuracy: <b>${d[yMetric].toFixed(2)}%</b><br>Policy Params: <b>${d.paramsB.toFixed(1)}B</b><br>External Corpus: ${d.ext}`);
    });
  }

  function initVideos(videos) {
    const grid = q('#video-grid');
    function render(filter) {
      const items = filter === 'all' ? videos : videos.filter(v => v.category === filter);
      grid.innerHTML = items.map(v => `
        <article class="video-card">
          <video src="${v.url}" autoplay loop muted playsinline preload="metadata"></video>
          <div class="video-body">
            <div class="video-suite"><span>${v.suite}</span><span class="status-pill"><span class="status-dot"></span>${v.badge}</span></div>
            <h3 class="video-title">${v.task}</h3>
            <p class="video-instr">"${v.instruction}"</p>
          </div>
        </article>`).join('');
    }
    qa('[data-vid-filter]').forEach(btn => btn.addEventListener('click', () => {
      qa('[data-vid-filter]').forEach(b => b.classList.toggle('active', b === btn));
      render(btn.dataset.vidFilter);
    }));
    render('all');
  }

  function initChrome() {
    q('#benchmark-tbody').innerHTML = BENCHMARKS.map(r => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td class="num">${r.paramsB.toFixed(1)}B</td>
        <td class="num">${r.libero.toFixed(2)}%</td>
        <td class="num"><strong>${r.plusCam.toFixed(2)}%</strong></td>
        <td class="num">${r.plusRob.toFixed(1)}%</td>
        <td class="num">${r.plusLang.toFixed(1)}%</td>
        <td class="num">${r.plusLight.toFixed(1)}%</td>
        <td class="num">${r.plusBg.toFixed(1)}%</td>
        <td class="num">${r.plusNoise.toFixed(1)}%</td>
        <td class="num">${r.plusLay.toFixed(1)}%</td>
        <td class="num"><strong>${r.plusOverall.toFixed(2)}%</strong></td>
      </tr>`).join('');

    qa('[data-metric-btn]').forEach(btn => btn.addEventListener('click', () => {
      qa('[data-metric-btn]').forEach(b => b.classList.toggle('active', b === btn));
      const key = btn.dataset.metricBtn;
      renderBenchmarkChart(key);
      if (key !== 'libero') renderScaleScatter(key);
    }));

    q('#toggle-table-btn').addEventListener('click', () => {
      const wrap = q('#table-twin-wrap');
      const open = wrap.hidden;
      wrap.hidden = !open;
      q('#toggle-table-btn').textContent = open ? 'Hide Full Table' : 'View Full LIBERO-Plus Table';
    });

    q('#theme-toggle').addEventListener('click', () => {
      const root = document.documentElement;
      const isDark = root.getAttribute('data-theme') === 'dark' ||
        (!root.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
      root.setAttribute('data-theme', isDark ? 'light' : 'dark');
    });

    q('#copy-bib-btn').addEventListener('click', async () => {
      await navigator.clipboard.writeText(q('#bibtex-code').textContent.trim());
      q('#copy-bib-btn').textContent = 'Copied!';
      setTimeout(() => { q('#copy-bib-btn').textContent = 'Copy BibTeX'; }, 1600);
    });

    renderBenchmarkChart('plusCam');
    renderScaleScatter('plusCam');
  }

  document.addEventListener('DOMContentLoaded', async () => {
    initChrome();
    try {
      const catalog = window.VOXWAM_OFFLINE_BUNDLE
        ? window.VOXWAM_OFFLINE_BUNDLE.catalog
        : await (await fetch('assets/data/catalog.json')).json();
      initVideos(catalog.videos);
      await window.VoxWAMInitStages(catalog);
    } catch (err) {
      console.error(err);
    }
  });
})();
