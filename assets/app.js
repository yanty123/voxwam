/* Controllers for the two hero-grade interactive 3D occupancy stages:
 * 1) Calibrated RGB -> 3D Semantic Occupancy (all 19 classes, zero input 3D fields)
 * 2) VoxWAM-WM 4D Occupancy Future Trajectory Generation (t0 -> F1..F8 interactive rollout)
 */
(function () {
  'use strict';
  const { TAXONOMY, classColor, createStageRenderer, bindOrbitControls } = window.VoxWAMViewerCore;
  const q = sel => document.querySelector(sel);

  async function inflateBase64(b64) {
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  async function loadCaseData(url, id) {
    if (window.VOXWAM_OFFLINE_BUNDLE && window.VOXWAM_OFFLINE_BUNDLE.cases[id]) {
      return window.VOXWAM_OFFLINE_BUNDLE.cases[id];
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}`);
    return res.json();
  }

  function tuplesToGeometry(tupleBytes, grid, visibleMask) {
    const lo = grid.minimum_xyz;
    const nTuples = tupleBytes.length >> 2;
    const xyz = [], col = [];
    let sx = 0, sy = 0, sz = 0, focusN = 0;

    for (let i = 0; i < nTuples; i++) {
      const ch = tupleBytes[i * 4 + 3];
      if (!visibleMask[ch]) continue;
      const wx = lo[0] + (tupleBytes[i * 4] + 0.5) * 0.02;
      const wy = lo[1] + (tupleBytes[i * 4 + 1] + 0.5) * 0.02;
      const wz = lo[2] + (tupleBytes[i * 4 + 2] + 0.5) * 0.02;
      const c = classColor(ch);
      xyz.push(wx, wy, wz);
      col.push(c[0], c[1], c[2]);
      if (ch >= 3 || ch === 0) {
        sx += wx; sy += wy; sz += wz; focusN++;
      }
    }
    const center = focusN > 20
      ? [sx / focusN, sy / focusN, Math.max(-0.05, sz / focusN - 0.06)]
      : [0.34, 0.0, 0.02];
    return { xyz: new Float32Array(xyz), col: new Float32Array(col), center, count: xyz.length / 3 };
  }

  function renderTaxonomyPills(container, visibleMask, countsMap, onToggle) {
    container.innerHTML = TAXONOMY.map(t => {
      const cnt = Number(countsMap?.[String(t.id)] || 0);
      const rgb = t.rgb.map(v => Math.round(v * 255)).join(',');
      const on = visibleMask[t.id];
      const present = cnt > 0;
      return `<button type="button" class="tax-pill ${on ? 'on' : 'off'} ${present ? 'present' : 'absent'}" data-ch="${t.id}" title="${t.label}: ${cnt.toLocaleString()} voxels in current scene">
        <span class="tax-dot" style="background:rgb(${rgb})"></span>
        <span>${t.label}</span>
        ${present ? `<span class="tax-cnt">${cnt >= 1000 ? (cnt / 1000).toFixed(1) + 'k' : cnt}</span>` : ''}
      </button>`;
    }).join('');
    container.querySelectorAll('.tax-pill').forEach(btn => {
      btn.addEventListener('click', () => {
        const ch = Number(btn.dataset.ch);
        visibleMask[ch] = !visibleMask[ch];
        onToggle();
      });
    });
  }

  async function initPerceptionStage(cases) {
    const canvas = q('#perc-canvas');
    const renderer = createStageRenderer(canvas);
    const cam = { yaw: -2.28, pitch: 0.52, zoom: 0.92 };
    // Enable all 19 semantic channels by default; users can toggle any class pill interactively.
    const visible = Array(19).fill(true);
    let showGT = false, activeIdx = 0, reqId = 0;
    const cache = new Map();

    const pillsHost = q('#perc-pills');
    cases.forEach((c, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'scene-chip' + (idx === 0 ? ' active' : '');
      btn.textContent = c.title;
      btn.addEventListener('click', () => {
        activeIdx = idx;
        pillsHost.querySelectorAll('.scene-chip').forEach((b, j) => b.classList.toggle('active', j === idx));
        updateScene();
      });
      pillsHost.appendChild(btn);
    });

    bindOrbitControls(canvas, cam, preset => {
      if (preset === 'custom') q('#perc-cam-preset').value = 'custom';
      if (renderer) renderer.draw(cam);
    });

    q('#perc-cam-preset').addEventListener('change', e => {
      const p = { iso: [-2.28, 0.52], front: [-Math.PI / 2, 0.22], side: [-0.25, 0.24], top: [-Math.PI / 2, 1.42] }[e.target.value];
      if (!p) return;
      [cam.yaw, cam.pitch] = p; cam.zoom = 0.92;
      if (renderer) renderer.draw(cam);
    });
    q('#perc-reset').addEventListener('click', () => {
      cam.yaw = -2.28; cam.pitch = 0.52; cam.zoom = 0.92; q('#perc-cam-preset').value = 'iso';
      if (renderer) renderer.draw(cam);
    });
    q('#perc-gt-toggle').addEventListener('click', () => {
      showGT = !showGT;
      q('#perc-gt-toggle').classList.toggle('active', showGT);
      q('#perc-gt-toggle').textContent = showGT ? 'Showing: Ground-Truth Ref' : 'Compare GT Ref';
      updateScene();
    });
    q('#perc-all-btn').addEventListener('click', () => { visible.fill(true); updateScene(); });
    q('#perc-obj-btn').addEventListener('click', () => {
      for (let i = 0; i < 19; i++) visible[i] = (i === 0 || i >= 3);
      updateScene();
    });

    async function updateScene() {
      const token = ++reqId;
      const meta = cases[activeIdx];
      if (!cache.has(meta.id)) {
        const raw = await loadCaseData(meta.data_url, meta.id);
        raw._predBytes = await inflateBase64(raw.pred_surface);
        raw._gtBytes = await inflateBase64(raw.gt_surface);
        cache.set(meta.id, raw);
      }
      if (token !== reqId) return;
      const item = cache.get(meta.id);

      q('#perc-rgb-views').innerHTML = item.views.map(v => `
        <figure class="stage-rgb-card">
          <img src="${v.url}" alt="${v.camera}">
          <figcaption>${v.camera}</figcaption>
        </figure>`).join('');

      const bytes = showGT ? item._gtBytes : item._predBytes;
      const counts = showGT ? item.gt_class_counts : item.pred_class_counts;
      const geom = tuplesToGeometry(bytes, item.grid, visible);

      q('#perc-caption').textContent = `"${item.instruction}"`;
      q('#perc-badge').textContent = showGT
        ? `${item.domain} · Ground-Truth 2 cm Reference (${geom.count.toLocaleString()} surface voxels)`
        : `${item.domain} · Predicted 2 cm Semantic Occupancy${item.iou_pct ? ` · ${item.iou_pct}% Object Sem. IoU` : ''} (${geom.count.toLocaleString()} surface voxels)`;

      renderTaxonomyPills(q('#perc-taxonomy'), visible, counts, updateScene);
      if (renderer) {
        renderer.setWorkspace(item.grid, geom.center);
        renderer.setGeometry(geom);
        renderer.draw(cam);
      }
    }

    window.addEventListener('resize', () => renderer && renderer.draw(cam));
    await updateScene();
  }

  async function initWorldStage(cases) {
    const canvas = q('#wm-canvas');
    const renderer = createStageRenderer(canvas);
    const cam = { yaw: -2.30, pitch: 0.50, zoom: 0.94 };
    const visible = Array(19).fill(true);
    let activeIdx = 0, frameIdx = 0, playing = true, showGT = false, reqId = 0, timer = null;
    const cache = new Map();

    const pillsHost = q('#wm-pills');
    cases.forEach((c, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'scene-chip' + (idx === 0 ? ' active' : '');
      btn.textContent = c.title;
      btn.addEventListener('click', () => {
        activeIdx = idx; frameIdx = 0;
        pillsHost.querySelectorAll('.scene-chip').forEach((b, j) => b.classList.toggle('active', j === idx));
        renderFrame();
      });
      pillsHost.appendChild(btn);
    });

    bindOrbitControls(canvas, cam, preset => {
      if (preset === 'custom') q('#wm-cam-preset').value = 'custom';
      if (renderer) renderer.draw(cam);
    });

    q('#wm-cam-preset').addEventListener('change', e => {
      const p = { iso: [-2.30, 0.50], front: [-Math.PI / 2, 0.22], side: [-0.25, 0.24], top: [-Math.PI / 2, 1.42] }[e.target.value];
      if (!p) return;
      [cam.yaw, cam.pitch] = p; cam.zoom = 0.94;
      if (renderer) renderer.draw(cam);
    });
    q('#wm-reset').addEventListener('click', () => {
      cam.yaw = -2.30; cam.pitch = 0.50; cam.zoom = 0.94; q('#wm-cam-preset').value = 'iso';
      if (renderer) renderer.draw(cam);
    });
    q('#wm-gt-toggle').addEventListener('click', () => {
      showGT = !showGT;
      q('#wm-gt-toggle').classList.toggle('active', showGT);
      q('#wm-gt-toggle').textContent = showGT ? 'Showing: Ground-Truth Future' : 'Compare GT Future';
      renderFrame();
    });
    q('#wm-all-btn').addEventListener('click', () => { visible.fill(true); renderFrame(); });
    q('#wm-obj-btn').addEventListener('click', () => {
      for (let i = 0; i < 19; i++) visible[i] = (i === 0 || i >= 3);
      renderFrame();
    });

    const slider = q('#wm-slider');
    const playBtn = q('#wm-play');
    function setPlaying(val) {
      playing = val;
      playBtn.textContent = playing ? 'Pause Rollout' : 'Play Rollout';
      playBtn.classList.toggle('active', playing);
      clearInterval(timer);
      if (playing) {
        timer = setInterval(() => {
          frameIdx = (frameIdx + 1) % 9;
          slider.value = String(frameIdx);
          renderFrame();
        }, 460);
      }
    }
    playBtn.addEventListener('click', () => setPlaying(!playing));
    slider.addEventListener('input', e => {
      setPlaying(false);
      frameIdx = Number(e.target.value);
      renderFrame();
    });

    async function renderFrame() {
      const token = ++reqId;
      const meta = cases[activeIdx];
      if (!cache.has(meta.id)) {
        const raw = await loadCaseData(meta.data_url, meta.id);
        raw._pred = await Promise.all(raw.pred_frames.map(inflateBase64));
        raw._gt = await Promise.all(raw.gt_frames.map(inflateBase64));
        // Compute stable focus center from t0 so camera never jumps across F1..F8
        raw._center = tuplesToGeometry(raw._pred[0], raw.grid, Array(19).fill(true)).center;
        cache.set(meta.id, raw);
      }
      if (token !== reqId) return;
      const item = cache.get(meta.id);

      const rf = item.rgb_frames[frameIdx] || item.rgb_frames[0];
      const fTag = frameIdx === 0 ? 't0 (0.00s)' : `F${frameIdx} (+${Number(rf.dt_sec).toFixed(2)}s)`;
      q('#wm-horizon-readout').textContent = fTag;
      slider.value = String(frameIdx);

      const t0Views = item.rgb_frames[0]?.views || [];
      q('#wm-rgb-views').innerHTML = t0Views.map(v => `
        <figure class="stage-rgb-card">
          <img src="${v.url}" alt="${v.camera}">
          <figcaption>t0 · ${v.camera}</figcaption>
        </figure>`).join('');

      const seq = showGT ? item._gt : item._pred;
      const geom = tuplesToGeometry(seq[frameIdx], item.grid, visible);
      const counts = item.frame_class_counts[frameIdx];

      q('#wm-caption').textContent = `"${item.instruction}"`;
      q('#wm-badge').textContent = `${item.embodiment} · ${showGT ? 'Ground-Truth 4D Sequence' : 'VoxWAM-WM Predicted 4D Rollout'} · ${fTag}`;

      renderTaxonomyPills(q('#wm-taxonomy'), visible, counts, renderFrame);
      if (renderer) {
        renderer.setWorkspace(item.grid, item._center);
        renderer.setGeometry(geom);
        renderer.draw(cam);
      }
    }

    window.addEventListener('resize', () => renderer && renderer.draw(cam));
    await renderFrame();
    setPlaying(true);
  }

  window.VoxWAMInitStages = async function (catalog) {
    await Promise.all([
      initPerceptionStage(catalog.perception_cases),
      initWorldStage(catalog.world_cases)
    ]);
  };
})();
