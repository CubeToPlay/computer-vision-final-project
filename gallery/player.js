"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
$("data").remove();
// Older exports stored each motion inline.
if (data.motions) {
    for (const scene of data.scenes) scene.people = scene.people.map(key=>data.motions[key]);
}
const types = {f: Float32Array, b: Int8Array, B: Uint8Array, H: Uint16Array, h: Int16Array};
const loaded = new Map();
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Decode one comparison at a time. Cache immutable arrays when switching views.
async function unpack(pair) {
    if (loaded.has(pair)) return loaded.get(pair);
    const [type, encoded] = pair;
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const result = new types[type](await new Response(stream).arrayBuffer());
    loaded.set(pair, result);
    return result;
}

async function decode(obj) {
    const result = {...obj};
    for (const [key, value] of Object.entries(obj)) {
        if (Array.isArray(value) && typeof value[0] === "string" && types[value[0]])
            result[key] = await unpack(value);
    }
    return result;
}

// Reconstruct the corrections for one frame without loading a pose model.
function corrections(track, frame, mesh) {
    const n = track.rest.length;
    const out = track.work ??= new Float32Array(n);
    if (mesh) out.set(track.rest);
    else out.fill(0);
    const rank = track.delta.length / n;
    for (let k = 0; k < rank; k++) {
        const w = track.coeff[frame * rank + k];
        for (let i = 0, j = k * n; i < n; i++, j++) out[i] += w * track.delta[j];
    }
    return out;
}

// Each instance has a center, three oriented axes, and RGBA.
function deform(out, offset, track, a, frame, errors, eye) {
    const residual = corrections(track, frame, false);
    const m = new Float32Array(12);
    const t = track.transforms;
    for (let i = 0; i < track.rest.length / 3; i++) {
        const b = offset + i * 16, p = i * 3, q = i * 4, r = i * 9;
        let orange = 0, red = 0;
        m.fill(0);
        const sum = a.weights[q] + a.weights[q+1] + a.weights[q+2] + a.weights[q+3];
        for (let j = q; j < q+4; j++) {
            const w = a.weights[j] / sum;
            if (!w) continue;
            const start = (frame * 55 + a.ids[j]) * 12;
            for (let k = 0; k < 12; k++) m[k] += w * t[start+k];
            if (errors && errors[a.ids[j]] === 1) orange += w * .7;
            if (errors && errors[a.ids[j]] === 2) red += w * .7;
        }
        for (let k = 0; k < 3; k++) {
            const x = m[k*4], y = m[k*4+1], z = m[k*4+2];
            out[b+k] = residual[p+k] + m[k*4+3] + x*track.rest[p] + y*track.rest[p+1] + z*track.rest[p+2];
            for (let j = 0; j < 3; j++)
                out[b+3+j*3+k] = x*a.axes[r+j] + y*a.axes[r+3+j] + z*a.axes[r+6+j];
        }
        const dx = out[b]-eye[0], dy = out[b+1]-eye[1], dz = out[b+2]-eye[2];
        const scale = .488603 / Math.max(.001, Math.sqrt(dx*dx + dy*dy + dz*dz));
        for (let k = 0; k < 3; k++) {
            const color = a.color[q+k] + scale*(-dy*a.sh[r+k] + dz*a.sh[r+k+3] - dx*a.sh[r+k+6]);
            out[b+12+k] = Math.max(0,color)*(1-orange-red) + (k===0 ? orange+red : k===1 ? .71*orange+.27*red : 0);
        }
        out[b+15] = a.color[q+3];
    }
}

// Sort the two dancers together so an orbit can bring either one in front.
function sortSplats(source, result, forward) {
    const counts = new Uint32Array(8192), bins = new Uint16Array(source.length/16);
    for (let i = 0; i < source.length; i += 16) {
        const z = source[i]*forward[0] + source[i+1]*forward[1] + source[i+2]*forward[2];
        const bin = clamp(Math.floor(4096-z*1400), 0, 8191);
        bins[i/16] = bin;
        counts[bin]++;
    }
    let total = 0;
    for (let i = 0; i < counts.length; i++) {
        const n = counts[i];
        counts[i] = total;
        total += n;
    }
    for (let i = 0; i < bins.length; i++) {
        const dest = counts[bins[i]]++ * 16;
        for (let j = 0; j < 16; j++) result[dest+j] = source[i*16+j];
    }
}

const vertex = `#version 300 es
layout(location=0) in vec3 position;
uniform vec3 eye, rightDir, upDir, forward;
uniform float focal;
uniform vec2 size;
#ifdef MESH
out vec3 point;
#else
layout(location=1) in vec3 axisA;
layout(location=2) in vec3 axisB;
layout(location=3) in vec3 axisC;
layout(location=4) in vec4 color;
out vec4 rgba;
out vec2 uv;
#endif
void main(){
    vec3 v = position-eye;
    float d = dot(v,forward);
    vec2 p = focal*vec2(dot(v,rightDir),dot(v,upDir));
#ifdef MESH
    point = v;
    gl_Position = vec4(2.*p/size, d-.1, d);
#else
    p /= d;
    mat3 axes = mat3(axisA,axisB,axisC);
    vec3 x = ((focal*rightDir-p.x*forward)/d)*axes;
    vec3 y = ((focal*upDir-p.y*forward)/d)*axes;
    float a = sqrt(dot(x,x)+.3);
    float b = dot(x,y)/a;
    float c = sqrt(max(.01,dot(y,y)+.3-b*b));
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1)*6.-3.;
    vec2 pixel = p + mat2(a,b,0.,c)*uv;
    gl_Position = d>.05 ? vec4(2.*pixel/size,0.,1.) : vec4(2.,2.,2.,1.);
    rgba = color;
#endif
}`;
const fragment = `#version 300 es
precision highp float;
out vec4 result;
#ifdef MESH
in vec3 point;
uniform vec3 baseColor;
void main(){
    vec3 normal = normalize(cross(dFdx(point),dFdy(point)));
    float lum = .36+.64*max(0.,dot(normal,normalize(vec3(-.4,.8,.6))));
    result = vec4(baseColor*lum,1.);
}
#else
in vec4 rgba;
in vec2 uv;
void main(){
    float alpha = rgba.a*exp(-.5*dot(uv,uv));
    if(alpha<.0039) discard;
    result = vec4(rgba.rgb,alpha);
}
#endif`;

function program(gl, mesh) {
    const prog = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER,vertex], [gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, mesh ? source.replace("300 es","300 es\n#define MESH") : source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(prog,shader);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(prog));
    return prog;
}

let gl, programs, buffer, elements, state, generation = 0, frame = 0, running = false;
let yaw = 0, pitch = .06, zoom = 1, panX = 0, panY = 0, camera;
function makeCamera(w,h) {
    const [a,b] = state.people;
    const height = Math.max(a.hi[1],b.hi[1]);
    const focal = h*1.55;
    const distance = focal*Math.max((height+.38)/h, (b.hi[0]-a.lo[0]+.24)/w)+Math.max(a.hi[2],b.hi[2]);
    const rightDir = [Math.cos(yaw),0,-Math.sin(yaw)];
    const forward = [-Math.sin(yaw)*Math.cos(pitch),-Math.sin(pitch),-Math.cos(yaw)*Math.cos(pitch)];
    const upDir = [-Math.sin(yaw)*Math.sin(pitch),Math.cos(pitch),-Math.cos(yaw)*Math.sin(pitch)];
    const eye = [(a.lo[0]+b.hi[0])/2,height/2+.08,0].map((v,i) =>
        v + rightDir[i]*panX + upDir[i]*panY - forward[i]*distance);
    function project(point) {
        const dot = dir => dir.reduce((sum,v,i)=>sum+(point[i]-eye[i])*v,0);
        const ratio = focal*zoom/dot(forward);
        return [w/2+dot(rightDir)*ratio,h/2-dot(upDir)*ratio];
    }
    return {eye,forward,rightDir,upDir,focal:focal*zoom,project,distance};
}

function render3D(w,h,indices,errors) {
    const {mesh,people,source,sorted,faces} = state;
    const prog = programs[+mesh];
    gl.viewport(0,0,w,h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(prog);
    const uniform = key => gl.getUniformLocation(prog,key);
    for (const key of ["eye","rightDir","upDir","forward"]) gl.uniform3fv(uniform(key),camera[key]);
    gl.uniform1f(uniform("focal"),camera.focal);
    gl.uniform2f(uniform("size"),w,h);
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    for (let i = 0; i < 5; i++) {
        if (mesh && i) {gl.disableVertexAttribArray(i); continue;}
        gl.enableVertexAttribArray(i);
        gl.vertexAttribPointer(i,i===4?4:3,gl.FLOAT,false,mesh?12:64,i*12);
        gl.vertexAttribDivisor(i,mesh?0:1);
    }
    if (mesh) {
        gl.enable(gl.DEPTH_TEST);
        gl.disable(gl.BLEND);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elements);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,faces,gl.STATIC_DRAW);
        people.forEach((p,i)=>{
            gl.uniform3fv(uniform("baseColor"),i?[.56,.67,.94]:[.29,.8,.71]);
            gl.bufferData(gl.ARRAY_BUFFER,corrections(p.track,indices[i],true),gl.DYNAMIC_DRAW);
            gl.drawElements(gl.TRIANGLES,faces.length,gl.UNSIGNED_SHORT,0);
        });
    } else {
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
        let offset = 0;
        people.forEach((p,i)=>{
            deform(source,offset,p.track,p.asset,indices[i],i?errors:null,camera.eye);
            offset += p.asset.color.length*4;
        });
        sortSplats(source,sorted,camera.forward);
        gl.bufferData(gl.ARRAY_BUFFER,sorted,gl.DYNAMIC_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,sorted.length/16);
    }
}

function fit(canvas, scale) {
    const w = Math.round(canvas.clientWidth*scale), h = Math.round(canvas.clientHeight*scale);
    if (canvas.width !== w || canvas.height !== h) {canvas.width=w; canvas.height=h;}
    return [w,h];
}

function draw() {
    if (!state) return;
    const scale = Math.min(2,devicePixelRatio);
    const [w,h] = fit($("hud"),scale);
    if (!w || !h) return;
    const ctx = $("hud").getContext("2d");
    ctx.clearRect(0,0,w,h);
    const {grade,people,video,mesh} = state;
    const indices = grade.frames[frame];
    const errors = $("errors").checked ? grade.errors.subarray(frame*55,frame*55+55) : null;
    $("legend").hidden = !errors;
    camera = makeCamera(w,h);
    if (!video) {
        fit($("gl"),scale);
        render3D(w,h,indices,errors);
    }
    people.forEach((p,i)=>{
        const f = indices[i];
        const film = $("films").children[i];
        if (video && film.readyState && !film.seeking && Math.abs(film.currentTime-(f+.2)/30)>.01)
            film.currentTime = (f+.2)/30;
        if (i && errors && (mesh || video)) {
            const parent = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19];
            function point(j) {
                const k = f*22+j;
                if (mesh) return camera.project(p.joints.subarray(k*3,k*3+3));
                const s = Math.min(w/2/film.videoWidth,h/film.videoHeight);
                return [.75*w+(p.xy[2*k]-film.videoWidth/2)*s,h/2+(p.xy[2*k+1]-film.videoHeight/2)*s];
            }
            for (let j = 1; j < 22; j++) {
                const angle = grade.bones[frame*21+j-1];
                if (angle<=10) continue;
                ctx.strokeStyle = angle>20?"#ff4500":"#ffb500";
                ctx.lineWidth = 4*scale;
                ctx.lineCap = "round";
                ctx.beginPath();
                ctx.moveTo(...point(parent[j]));
                ctx.lineTo(...point(j));
                ctx.stroke();
            }
        }
        let [x,y] = video ? [w*(.25+i*.5),22*scale] : camera.project(p.labels.subarray(f*3,f*3+3));
        x = clamp(x,46*scale,w-46*scale);
        y = clamp(y,17*scale,h-17*scale);
        if (i && Math.abs(x-state.label[0])<88*scale && Math.abs(y-state.label[1])<30*scale)
            y += (y>h/2?-31:31)*scale;
        state.label = [x,y];
        ctx.fillStyle = i?"#384e8d":"#07695f";
        ctx.beginPath();
        ctx.roundRect(x-40*scale,y-13*scale,80*scale,26*scale,13*scale);
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.textAlign = "center";
        ctx.font = "600 "+12*scale+"px system-ui";
        ctx.fillText(i?"Student":"Teacher",x,y+4*scale);
    });
    $("frame").textContent = "Frame "+(frame+1)+" / "+grade.frames.length;
    $("score").textContent = grade.scores[frame].toFixed(1);
    $("seek").value = frame;
    const plot = $("plot").getContext("2d");
    const [pw,ph] = fit($("plot"),scale);
    plot.clearRect(0,0,pw,ph);
    const x = i=>8*scale+(pw-16*scale)*i/Math.max(1,grade.frames.length-1);
    plot.beginPath();
    grade.scores.forEach((s,i)=>plot.lineTo(x(i),ph*.95-ph*.9*s/100));
    plot.strokeStyle="#078377";
    plot.lineWidth=2*scale;
    plot.stroke();
    plot.fillStyle="#223745";
    plot.fillRect(x(frame),0,2*scale,ph);
}

function options(id,values) {
    const previous = $(id).value;
    $(id).replaceChildren(...values.map(v=>new Option(v,v)));
    if (values.includes(previous)) $(id).value=previous;
    $(id).disabled=values.length===1;
}

function reset() {
    yaw=panX=panY=0;
    pitch=.06;
    zoom=1;
    draw();
}

function fail(error) {
    play(false);
    $("status").textContent = "Gallery unavailable. "+error.message;
    $("status").hidden=false;
}

async function select(resetScene) {
    const request = ++generation;
    play(false);
    state=null;
    $("status").hidden=false;
    const list = data.scenes.filter(s=>s.name===$("preset").value);
    options("motion",list.map(s=>s.model));
    const scene = list.find(s=>s.model===$("motion").value);
    options("mode",Object.keys(scene.modes));
    options("training",Object.keys(scene.people[0].tracks));
    const training = $("training").value;
    const mesh = $("view").value==="SMPL-X", video = $("view").value==="Video";
    $("training").disabled ||= mesh || video;
    $("reset").disabled=video;
    const grade = await decode(scene.modes[$("mode").value]);
    const people = [];
    let count = 0;
    for (const raw of scene.people) {
        const p = await decode(raw);
        if (!video) {
            p.track = await decode(mesh ? p.mesh : p.tracks[training]);
            if (!mesh) {
                p.asset = await decode(data.assets[p.track.key]);
                count += p.asset.color.length*4;
            }
        }
        people.push(p);
    }
    const faces = mesh ? await unpack(data.faces) : null;
    if (generation!==request) return;
    $("films").hidden=!video;
    $("gl").hidden=video;
    if (video) people.forEach((p,i)=>{
        const film=$("films").children[i];
        if (film.dataset.key===p.video) return;
        film.dataset.key=p.video;
        film.onloadeddata=film.onseeked=draw;
        film.src="data:video/mp4;base64,"+data.videos[p.video];
    });
    state = {grade,mesh,video,people,faces,source:new Float32Array(count),sorted:new Float32Array(count)};
    frame = resetScene ? 0 : Math.min(frame,grade.frames.length-1);
    $("seek").max=grade.frames.length-1;
    $("total").textContent=grade.total.toFixed(1);
    $("status").hidden=true;
    if (resetScene) reset();
    else draw();
}

let handle, last, fraction;
function play(active) {
    cancelAnimationFrame(handle);
    running=!!state && active;
    $("play").textContent=running?"Pause":"Play";
    last=performance.now();
    fraction=0;
    if (running) handle=requestAnimationFrame(tick);
}

function tick(now) {
    fraction += (now-last)*.03*Number($("speed").value);
    last=now;
    if (fraction>=1) {
        frame=(frame+Math.floor(fraction))%state.grade.frames.length;
        fraction%=1;
        draw();
    }
    handle=requestAnimationFrame(tick);
}

function go(index) {
    if (!state) return;
    play(false);
    frame=clamp(index,0,state.grade.frames.length-1);
    draw();
}

function start() {
    gl=$("gl").getContext("webgl2",{alpha:true});
    if (!gl) throw Error("Enable WebGL 2 or try a browser with hardware acceleration.");
    if (!window.DecompressionStream) throw Error("Open this file in a current browser with gzip support.");
    programs=[program(gl,false),program(gl,true)];
    buffer=gl.createBuffer();
    elements=gl.createBuffer();
    options("preset",[...new Set(data.scenes.map(s=>s.name))]);
    if (Object.keys(data.videos).length) $("view").add(new Option("Video","Video"));
    for (const id of ["preset","motion","mode","view","training"])
        $(id).onchange=()=>select(id==="preset").catch(fail);
    $("reset").onclick=reset;
    $("errors").onchange=draw;
    $("seek").oninput=e=>go(+e.target.value);
    $("prev").onclick=()=>go(frame-1);
    $("next").onclick=()=>go(frame+1);
    $("play").onclick=()=>play(!running);
    window.onkeydown=e=>{
        if (e.target.matches("select,input") || e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.code==="Space") play(!running);
        else if (e.code==="ArrowLeft") go(frame-1);
        else if (e.code==="ArrowRight") go(frame+1);
        else return;
        e.preventDefault();
    };
    let drag;
    const stage=$("stage");
    stage.onpointerdown=e=>{
        stage.setPointerCapture(e.pointerId);
        drag=e;
    };
    stage.onlostpointercapture=()=>drag=null;
    stage.onpointermove=e=>{
        if (!drag || !camera) return;
        const x=e.clientX-drag.clientX, y=e.clientY-drag.clientY;
        if (e.shiftKey) {
            const s=camera.distance/(stage.clientHeight*1.55*zoom);
            panX-=x*s;
            panY+=y*s;
        } else {
            yaw-=x*.008;
            pitch=clamp(pitch+y*.008,-1.5,1.5);
        }
        drag=e;
        draw();
    };
    stage.onwheel=e=>{
        if (state?.video) return;
        e.preventDefault();
        zoom=clamp(zoom*Math.exp(-e.deltaY*.0015),.45,8);
        draw();
    };
    new ResizeObserver(draw).observe(stage);
    select(true).catch(fail);
}
try {start();} catch(error) {fail(error);}
