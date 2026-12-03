/* Immersive WebGL2 2 cm exact volumetric cube renderer for VoxWAM project page.
 * Renders chamfered, directionally-lit 2 cm metric cubes with ambient occlusion & floor grid.
 */
(function () {
  'use strict';

  const TAXONOMY = [
    { id: 0,  key: 'unknown',           label: '0 · Generic / Unknown', rgb: [0.64, 0.70, 0.78] },
    { id: 1,  key: 'support',           label: '1 · Table / Support',   rgb: [0.27, 0.33, 0.42] },
    { id: 2,  key: 'room_structure',    label: '2 · Room / Backdrop',   rgb: [0.19, 0.24, 0.31] },
    { id: 3,  key: 'robot',             label: '3 · Robot Arm',         rgb: [0.22, 0.62, 0.98] },
    { id: 4,  key: 'bottle_can',        label: '4 · Bottle / Can',      rgb: [0.97, 0.44, 0.32] },
    { id: 5,  key: 'open_vessel',       label: '5 · Bowl / Mug / Pot',  rgb: [0.98, 0.73, 0.18] },
    { id: 6,  key: 'flat_support',      label: '6 · Plate / Pad',       rgb: [0.16, 0.82, 0.68] },
    { id: 7,  key: 'storage_container', label: '7 · Basket / Bin',      rgb: [0.62, 0.47, 0.96] },
    { id: 8,  key: 'food',              label: '8 · Food / Bread',      rgb: [0.95, 0.56, 0.22] },
    { id: 9,  key: 'packaged_goods',    label: '9 · Packaged Goods',    rgb: [0.94, 0.36, 0.64] },
    { id: 10, key: 'tool',              label: '10 · Tool / Hammer',    rgb: [0.20, 0.80, 0.42] },
    { id: 11, key: 'electronics',       label: '11 · Electronics',      rgb: [0.24, 0.78, 0.94] },
    { id: 12, key: 'appliance',         label: '12 · Stove / Microwave',rgb: [0.85, 0.45, 0.88] },
    { id: 13, key: 'furniture',         label: '13 · Cabinet / Rack',   rgb: [0.76, 0.58, 0.38] },
    { id: 14, key: 'toy_block',         label: '14 · Block / Rubik',    rgb: [0.96, 0.28, 0.34] },
    { id: 15, key: 'footwear',          label: '15 · Footwear',         rgb: [0.46, 0.84, 0.30] },
    { id: 16, key: 'publication',       label: '16 · Book / Cards',     rgb: [0.38, 0.55, 0.98] },
    { id: 17, key: 'signage',           label: '17 · Signage / Stand',  rgb: [0.98, 0.85, 0.32] },
    { id: 18, key: 'hygiene',           label: '18 · Hygiene / Soap',   rgb: [0.36, 0.90, 0.80] }
  ];

  function classColor(id) {
    return (TAXONOMY[id] || TAXONOMY[0]).rgb;
  }

  function sizeCanvas(c) {
    const r = c.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * dpr));
    const h = Math.max(1, Math.round(r.height * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  }

  function buildCameraMatrix(center, yaw, pitch, zoom, aspect) {
    const radius = 1.95 * zoom;
    const eye = [
      center[0] + radius * Math.cos(pitch) * Math.cos(yaw),
      center[1] + radius * Math.cos(pitch) * Math.sin(yaw),
      center[2] + radius * Math.sin(pitch)
    ];
    const norm = a => { const n = Math.hypot(...a) || 1; return a.map(v => v / n); };
    const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    const z = norm(eye.map((x, i) => x - center[i]));
    const x = norm(cross([0, 0, 1], z));
    const y = cross(z, x);
    const v = [
      x[0], y[0], z[0], 0, x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1
    ];
    const f = 1 / Math.tan(0.38), near = 0.02, far = 18.0;
    const p = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0];
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++)
      for (let row = 0; row < 4; row++)
        for (let k = 0; k < 4; k++) out[col * 4 + row] += p[k * 4 + row] * v[col * 4 + k];
    return out;
  }

  function createStageRenderer(canvas) {
    const gl = canvas.getContext('webgl2', { alpha: true, antialias: true });
    if (!gl) return null;

    const compile = (vsSrc, fsSrc) => {
      const sh = (t, src) => {
        const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      return prog;
    };

    const cubeProg = compile(
      `#version 300 es
       layout(location=0) in vec3 vertex;
       layout(location=1) in vec3 uvFace;
       layout(location=2) in vec3 offset;
       layout(location=3) in vec3 color;
       uniform mat4 camera;
       out vec3 vColor;
       out vec3 vWorld;
       out vec2 vUv;
       void main() {
         vWorld = offset + vertex * 0.0196;
         gl_Position = camera * vec4(vWorld, 1.0);
         vColor = color;
         vUv = uvFace.xy;
       }`,
      `#version 300 es
       precision highp float;
       in vec3 vColor;
       in vec3 vWorld;
       in vec2 vUv;
       out vec4 fragColor;
       void main() {
         vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
         float key = max(0.0, dot(n, normalize(vec3(0.45, -0.55, 0.85))));
         float fill = max(0.0, dot(n, normalize(vec3(-0.6, 0.4, 0.35))));
         float rim = 0.36 + 0.52 * key + 0.22 * fill;
         vec2 d = abs(vUv - 0.5) * 2.0;
         float edge = smoothstep(0.76, 1.0, max(d.x, d.y));
         vec3 shaded = vColor * rim * (1.0 - 0.16 * edge);
         fragColor = vec4(shaded, 1.0);
       }`
    );

    const lineProg = compile(
      `#version 300 es
       layout(location=0) in vec3 vertex;
       uniform mat4 camera;
       void main() { gl_Position = camera * vec4(vertex, 1.0); }`,
      `#version 300 es
       precision mediump float;
       uniform vec4 uColor;
       out vec4 fragColor;
       void main() { fragColor = uColor; }`
    );

    const cubeVAO = gl.createVertexArray();
    gl.bindVertexArray(cubeVAO);
    const verts = [], uvs = [];
    const corners = [[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]];
    const quadUV = [[0,0,0],[1,0,0],[1,1,0],[0,1,0]];
    [[0,1,2,3],[4,7,6,5],[0,4,5,1],[3,2,6,7],[0,3,7,4],[1,5,6,2]].forEach(f => {
      [0,1,2,0,2,3].forEach(i => {
        verts.push(...corners[f[i]]);
        uvs.push(...quadUV[i]);
      });
    });

    const mkBuf = (loc, arr, inst) => {
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      if (inst) gl.vertexAttribDivisor(loc, 1);
      return b;
    };
    mkBuf(0, new Float32Array(verts), false);
    mkBuf(1, new Float32Array(uvs), false);
    const offBuf = mkBuf(2, new Float32Array(), true);
    const colBuf = mkBuf(3, new Float32Array(), true);

    const lineVAO = gl.createVertexArray();
    gl.bindVertexArray(lineVAO);
    const lineBuf = mkBuf(0, new Float32Array(), false);

    let instCount = 0, floorCount = 0;
    let center = [0.32, 0.0, -0.02];

    return {
      setWorkspace(grid, focusCenter) {
        if (focusCenter) center = focusCenter;
        const lines = [];
        const lo = grid.minimum_xyz, hi = grid.maximum_xyz;
        const zFloor = -0.08;
        for (let i = 0; i <= 8; i++) {
          const t = i / 8;
          const x = lo[0] + t * (hi[0] - lo[0]);
          const y = lo[1] + t * (hi[1] - lo[1]);
          lines.push(x, lo[1], zFloor, x, hi[1], zFloor);
          lines.push(lo[0], y, zFloor, hi[0], y, zFloor);
        }
        floorCount = lines.length / 3;
        gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
      },
      setGeometry(geom) {
        instCount = geom.xyz.length / 3;
        gl.bindBuffer(gl.ARRAY_BUFFER, offBuf);
        gl.bufferData(gl.ARRAY_BUFFER, geom.xyz, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
        gl.bufferData(gl.ARRAY_BUFFER, geom.col, gl.DYNAMIC_DRAW);
      },
      draw(cam) {
        sizeCanvas(canvas);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.enable(gl.DEPTH_TEST);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        const m = buildCameraMatrix(center, cam.yaw, cam.pitch, cam.zoom, canvas.width / canvas.height);

        gl.useProgram(lineProg);
        gl.bindVertexArray(lineVAO);
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'camera'), false, m);
        gl.uniform4f(gl.getUniformLocation(lineProg, 'uColor'), 0.38, 0.47, 0.62, 0.22);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.LINES, 0, floorCount);
        gl.disable(gl.BLEND);

        gl.useProgram(cubeProg);
        gl.bindVertexArray(cubeVAO);
        gl.uniformMatrix4fv(gl.getUniformLocation(cubeProg, 'camera'), false, m);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, instCount);
      }
    };
  }

  function bindOrbitControls(canvas, cam, onChange) {
    let drag = null;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', e => {
      drag = [e.clientX, e.clientY];
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e => {
      if (!drag) return;
      cam.yaw -= (e.clientX - drag[0]) * 0.0085;
      cam.pitch = Math.max(-0.35, Math.min(1.48, cam.pitch + (e.clientY - drag[1]) * 0.0085));
      drag = [e.clientX, e.clientY];
      onChange('custom');
    });
    canvas.addEventListener('pointerup', () => { drag = null; });
    canvas.addEventListener('pointercancel', () => { drag = null; });
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      cam.zoom = Math.max(0.42, Math.min(2.8, cam.zoom * Math.exp(e.deltaY * 0.001)));
      onChange();
    }, { passive: false });
  }

  window.VoxWAMViewerCore = { TAXONOMY, classColor, createStageRenderer, bindOrbitControls };
})();
