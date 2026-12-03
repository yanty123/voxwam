"""Export any predicted [19, T, 88, 72, 64] (or [19, 88, 72, 64]) occupancy grid to a single interactive WebGL2 HTML file."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import zlib

import numpy as np

from voxwam.taxonomy import STRICT19_NAMES, STRICT19_RGB, WorkspaceGrid


def _extract_surface_tuples(occ_frame: np.ndarray) -> bytes:
    """Extract exposed surface voxels (x, y, z, ch) across all 19 semantic classes."""
    c, z_dim, y_dim, x_dim = occ_frame.shape
    out = bytearray()
    for ch in range(min(c, 19)):
        g = occ_frame[ch].astype(bool)
        if not g.any():
            continue
        padded = np.pad(g, 1, mode="constant", constant_values=False)
        interior = (
            padded[:-2, 1:-1, 1:-1]
            & padded[2:, 1:-1, 1:-1]
            & padded[1:-1, :-2, 1:-1]
            & padded[1:-1, 2:, 1:-1]
            & padded[1:-1, 1:-1, :-2]
            & padded[1:-1, 1:-1, 2:]
        )
        surface = g & ~interior
        zs, ys, xs = np.nonzero(surface)
        for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
            out.extend((x, y, z, ch))
    return bytes(out)


def export_voxel_html(
    occupancy: np.ndarray,
    output_path: str | Path,
    *,
    title: str = "VoxWAM 3D/4D Semantic Occupancy",
    grid: WorkspaceGrid | None = None,
) -> Path:
    """Write a self-contained offline interactive WebGL2 viewer for [19, Z, Y, X] or [19, T, Z, Y, X] bool arrays."""
    arr = np.asarray(occupancy)
    if arr.ndim == 4:
        arr = arr[:, None]
    if arr.ndim != 5 or arr.shape[0] != 19:
        raise ValueError(f"Expected occupancy shape [19, T, Z, Y, X] or [19, Z, Y, X], got {arr.shape}")
    grid = grid or WorkspaceGrid()
    frames_b64 = [
        base64.b64encode(zlib.compress(_extract_surface_tuples(arr[:, t]), 9)).decode("ascii")
        for t in range(arr.shape[1])
    ]
    payload = {
        "title": title,
        "grid": grid.to_dict(),
        "names": list(STRICT19_NAMES),
        "colors": [list(c) for c in STRICT19_RGB],
        "frames": frames_b64,
    }
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{margin:0;background:#0b101b;color:#edf2f9;font-family:system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;height:100vh}}
header{{padding:10px 16px;background:#11192b;border-bottom:1px solid #24324a;display:flex;gap:14px;align-items:center;flex-wrap:wrap}}
canvas{{flex:1;width:100%;display:block;cursor:grab}}
button,input{{font:inherit}}
.btn{{background:#1c2940;color:#fff;border:1px solid #324669;border-radius:6px;padding:4px 10px;cursor:pointer}}
</style></head><body>
<header>
  <strong>{title}</strong>
  <span id="info" style="font-size:13px;color:#9fb2cc">Drag to orbit · Scroll to zoom</span>
  <label id="tl" style="display:flex;align-items:center;gap:8px;font-size:13px">Frame <input id="slider" type="range" min="0" max="{len(frames_b64)-1}" value="0"><span id="flbl">0</span></label>
  <button id="play" class="btn" type="button">Play</button>
  <button id="reset" class="btn" type="button">Reset Camera</button>
</header>
<canvas id="c"></canvas>
<script>
const DATA={json.dumps(payload, separators=(",", ":"))};
const canvas=document.getElementById('c'),gl=canvas.getContext('webgl2',{{alpha:true,antialias:true}});
let yaw=-2.28,pitch=0.52,zoom=0.95,frame=0,playing=DATA.frames.length>1,decoded=[];
if(DATA.frames.length<=1){{document.getElementById('tl').style.display='none';document.getElementById('play').style.display='none';}}
function sh(t,s){{const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);return x;}}
const prog=gl.createProgram();
gl.attachShader(prog,sh(gl.VERTEX_SHADER,`#version 300 es
layout(location=0)in vec3 v;layout(location=1)in vec3 o;layout(location=2)in vec3 c;uniform mat4 m;out vec3 vc;out vec3 vw;
void main(){{vw=o+v*0.0196;gl_Position=m*vec4(vw,1.);vc=c;}}`));
gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec3 vc;in vec3 vw;out vec4 p;
void main(){{vec3 n=normalize(cross(dFdx(vw),dFdy(vw)));float l=0.42+0.58*abs(dot(n,normalize(vec3(.45,-.55,.85))));p=vec4(vc*l,1.);}}`));
gl.linkProgram(prog);
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
const corners=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]],verts=[];
[[0,1,2,3],[4,7,6,5],[0,4,5,1],[3,2,6,7],[0,3,7,4],[1,5,6,2]].forEach(f=>[0,1,2,0,2,3].forEach(i=>verts.push(...corners[f[i]])));
function buf(loc,arr,inst){{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);if(inst)gl.vertexAttribDivisor(loc,1);return b;}}
buf(0,new Float32Array(verts),false);const offB=buf(1,new Float32Array(),true),colB=buf(2,new Float32Array(),true);
let count=0,center=[0.32,0,0];
async function inflate(b64){{const bs=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));return new Uint8Array(await new Response(new Blob([bs]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());}}
function camMat(asp){{const r=2.0*zoom,eye=[center[0]+r*Math.cos(pitch)*Math.cos(yaw),center[1]+r*Math.cos(pitch)*Math.sin(yaw),center[2]+r*Math.sin(pitch)];
const norm=a=>{{const n=Math.hypot(...a)||1;return a.map(v=>v/n)}},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const z=norm(eye.map((x,i)=>x-center[i])),x=norm(cross([0,0,1],z)),y=cross(z,x);
const v=[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1],f=1/Math.tan(.38),near=.02,far=18;
const p=[f/asp,0,0,0,0,f,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0],out=new Float32Array(16);
for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=p[k*4+r]*v[c*4+k];return out;}}
function upload(f){{const t=decoded[f],n=t.length>>2,xyz=new Float32Array(n*3),col=new Float32Array(n*3),lo=DATA.grid.minimum_xyz;
for(let i=0;i<n;i++){{xyz[i*3]=lo[0]+(t[i*4]+.5)*.02;xyz[i*3+1]=lo[1]+(t[i*4+1]+.5)*.02;xyz[i*3+2]=lo[2]+(t[i*4+2]+.5)*.02;const rgb=DATA.colors[t[i*4+3]];col[i*3]=rgb[0];col[i*3+1]=rgb[1];col[i*3+2]=rgb[2];}}
count=n;gl.bindBuffer(gl.ARRAY_BUFFER,offB);gl.bufferData(gl.ARRAY_BUFFER,xyz,gl.DYNAMIC_DRAW);gl.bindBuffer(gl.ARRAY_BUFFER,colB);gl.bufferData(gl.ARRAY_BUFFER,col,gl.DYNAMIC_DRAW);
document.getElementById('flbl').textContent=f===0?'t0':'F'+f;draw();}}
function draw(){{const r=canvas.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2);canvas.width=Math.max(1,r.width*d);canvas.height=Math.max(1,r.height*d);
gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(0,0,0,0);gl.enable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
gl.useProgram(prog);gl.bindVertexArray(vao);gl.uniformMatrix4fv(gl.getUniformLocation(prog,'m'),false,camMat(canvas.width/canvas.height));gl.drawArraysInstanced(gl.TRIANGLES,0,36,count);}}
let drag=null;canvas.onpointerdown=e=>{{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)}};
canvas.onpointermove=e=>{{if(!drag)return;yaw-=(e.clientX-drag[0])*.0085;pitch=Math.max(-.35,Math.min(1.48,pitch+(e.clientY-drag[1])*.0085));drag=[e.clientX,e.clientY];draw()}};
canvas.onpointerup=()=>drag=null;canvas.addEventListener('wheel',e=>{{e.preventDefault();zoom=Math.max(.4,Math.min(3,zoom*Math.exp(e.deltaY*.001)));draw()}},{{passive:false}});
document.getElementById('reset').onclick=()=>{{yaw=-2.28;pitch=.52;zoom=.95;draw()}};
document.getElementById('slider').oninput=e=>{{playing=false;frame=+e.target.value;upload(frame)}};
document.getElementById('play').onclick=()=>{{playing=!playing}};
Promise.all(DATA.frames.map(inflate)).then(res=>{{decoded=res;upload(0);if(DATA.frames.length>1)setInterval(()=>{{if(!playing)return;frame=(frame+1)%DATA.frames.length;document.getElementById('slider').value=frame;upload(frame)}},450);}});
window.onresize=draw;
</script></body></html>"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
