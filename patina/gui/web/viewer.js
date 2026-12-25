// The picture of the material in the page. The light model is in view.glsl, which Patina itself uses too for the pictures an agent gets.
// x right, y down, z towards the viewer; row 0 of a texture is its top. A place is given in fractions of the tile.

const VERT = `#version 300 es
void main() { gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }`;
const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#define PIXEL vec2(gl_FragCoord.x, uCanvas.y - gl_FragCoord.y)
out vec4 outColor;
`;
const MODES = { flat: 0, ball: 1, plain: 2, floor: 3 };

export const MAPS = { lit: -1, colour: 0, normal: 1, roughness: 2, metal: 3, height: 4, shading: 5, glow: 6, opacity: 7 };

export class Viewer {
    constructor(canvas, light) {
        this.canvas = canvas;
        const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: "high-performance", preserveDrawingBuffer: false });
        if (!gl) throw new Error("This browser cannot show 3D graphics (WebGL 2).");
        this.gl = gl;
        gl.getExtension("EXT_color_buffer_float"); gl.getExtension("EXT_color_buffer_half_float");
        this.aniso = gl.getExtension("EXT_texture_filter_anisotropic");
        const shader = (type, src) => {
            const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
            if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
            return s;
        };
        const p = this.prog = gl.createProgram();
        gl.attachShader(p, shader(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, HEAD + light)); gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
        gl.useProgram(p); gl.bindVertexArray(gl.createVertexArray());
        this.u = {};
        for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; this.u[n] = gl.getUniformLocation(p, n); }
        ["tA", "tB", "tC", "tD", "tEnv", "tLut"].forEach((n, i) => gl.uniform1i(this.u[n], i));
        this.smaller = {};                                                                              // which kinds of texture this browser can make smaller copies of
        this.black = this.texture(1, 1, "u8", new Uint8Array([0, 0, 0, 255]), false);
        this.sets = { now: null, other: null };
        this.mode = "flat"; this.map = "lit"; this.wipe = 0.5; this.light = [-0.50, -0.60]; this.bright = 0; this.shadows = true;
        this.at = [0.5, 0.5]; this.zoom = 0;                                                            // zoom 0: the whole tile fits
        this.ball = { zoom: 1, turn: [0, 0] }; this.floor = { zoom: 1, turn: [0.35, 0.62], at: [0.5, 0.5] };
        this.moving = 0; this.used = 0; this.onDraw = null;                                             // used: when somebody last moved the picture
        new ResizeObserver(() => this.draw()).observe(canvas);
        canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); this.lost = true; this.onLost?.(); });
    }

    texture(w, h, kind, data, mips = true, clamp = false) {
        const gl = this.gl, t = gl.createTexture();
        gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t);
        const [inner, type] = kind === "f16" ? [gl.RGBA16F, gl.HALF_FLOAT] : [kind === "srgb" ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.UNSIGNED_BYTE];
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        if (data instanceof ImageBitmap) gl.texImage2D(gl.TEXTURE_2D, 0, inner, gl.RGBA, type, data);
        else gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, gl.RGBA, type, data);
        if (mips && this.smaller[kind] === undefined) {      // asked once: the answer waits for everything the graphics card still has to do
            while (gl.getError() !== gl.NO_ERROR && !gl.isContextLost()) { /* older errors do not count */ }
            gl.generateMipmap(gl.TEXTURE_2D);
            this.smaller[kind] = gl.getError() === gl.NO_ERROR;
        } else if (mips && this.smaller[kind]) gl.generateMipmap(gl.TEXTURE_2D);
        mips &&= this.smaller[kind];
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, clamp === true ? gl.CLAMP_TO_EDGE : gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, clamp ? gl.CLAMP_TO_EDGE : gl.REPEAT);
        return t;
    }

    setLight(buf) {
        const env = 384 * 128 * 4;
        this.env = this.texture(128, 384, "f16", new Uint16Array(buf, 0, env), false, "down");
        this.lut = this.texture(64, 64, "f16", new Uint16Array(buf, env * 2, 64 * 64 * 4), false, true);
        this.draw();
    }

    free(slot) { for (const t of this.sets[slot]?.tex || []) if (t !== this.black) this.gl.deleteTexture(t); this.sets[slot] = null; }

    setFrame(slot, buf) {
        const len = new DataView(buf).getUint32(0, true), info = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len))), n = info.size, k = n * n * 4;
        let o = 4 + len;
        const tex = [this.texture(n, n, "srgb", new Uint8Array(buf, o, k))]; o += k;
        tex.push(this.texture(n, n, "f16", new Uint16Array(buf, o, k))); o += 2 * k;
        tex.push(this.texture(n, n, "u8", new Uint8Array(buf, o, k))); o += k;
        tex.push(info.glow ? this.texture(n, n, "f16", new Uint16Array(buf, o, k)) : this.black);
        this.free(slot); this.sets[slot] = { info, tex }; this.draw();
        return info;
    }

    setPicture(slot, bitmap) {
        this.free(slot);
        if (bitmap) this.sets[slot] = { info: { size: Math.max(bitmap.width, bitmap.height), plain: true, depth: 0 }, tex: [this.texture(0, 0, "u8", bitmap), this.black, this.black, this.black] };
        this.draw();
    }

    // One picture after the other. next() gives what is to be handed over now (a function that fetches it and calls setFrame), or null. It is
    // asked again only when the picture before has really been drawn: a browser that draws more slowly than Patina renders leaves pictures out,
    // where it would otherwise pile them up until the page stands still. There is no await between "nothing to do" and the end, so that a
    // picture that is announced at that moment is not lost.
    async feed(next) {
        if (this.feeding || this.lost) return;
        this.feeding = true;
        try { for (let job; !this.lost && (job = next());) { await job(); await this.drawn(); } } finally { this.feeding = false; }
    }

    // When everything handed over so far has been drawn. A hidden page draws nothing: there it is the moment when it is shown again.
    drawn() {
        return new Promise(ok => requestAnimationFrame(() => {                                          // after the paint() that setFrame asked for
            const gl = this.gl, t = performance.now(), s = this.lost ? null : gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
            if (!s) return ok();
            gl.flush();
            const look = () => {
                if (!this.lost && !gl.isContextLost() && gl.getSyncParameter(s, gl.SYNC_STATUS) !== gl.SIGNALED) return setTimeout(look, 4);
                gl.deleteSync(s); this.slow = performance.now() - t > 80; ok();
            };
            setTimeout(look, 0);
        }));
    }

    // ------------------------------------------------------------ looking around

    get dpr() { return Math.min(window.devicePixelRatio || 1, 2); }
    fit() { const c = this.canvas; return Math.max(Math.min(c.clientWidth, c.clientHeight) - 24, 32); }                 // page pixels per tile
    get whole() { return this.mode === "flat" && !this.zoom && this.at[0] === 0.5 && this.at[1] === 0.5; }
    get scale() { return this.mode === "ball" ? this.ball.zoom * this.fit() * 0.5 : this.mode === "floor" ? this.floor.zoom * this.fit() * 0.8 : this.zoom || this.fit(); }

    move(dx, dy, slide = false) {                       // slide: the floor moves along instead of turning
        const k = 1 / (this.scale || 1), f = this.floor;
        if (this.mode === "ball") {
            const t = this.ball.turn;
            t[0] -= dx * k; t[1] = Math.max(-1.45, Math.min(1.45, t[1] + dy * k));
        } else if (this.mode === "floor" && !slide) { f.turn[0] += dx * 0.006; f.turn[1] = Math.max(0.16, Math.min(1.5, f.turn[1] + dy * 0.005)); }
        else if (this.mode === "floor") {
            const c = Math.cos(f.turn[0]), n = Math.sin(f.turn[0]), y = dy / Math.sin(f.turn[1]);
            f.at[0] -= (c * dx - n * y) * k; f.at[1] -= (n * dx + c * y) * k;
        } else { this.at[0] -= dx * k; this.at[1] -= dy * k; }
        this.touch();
    }

    zoomBy(f, x, y) {                                   // the place under the pointer stays where it is
        if (this.mode !== "flat") this[this.mode].zoom = Math.max(0.4, Math.min(12, this[this.mode].zoom * f));
        else {
            const c = this.canvas, a = this.scale, b = Math.max(24, Math.min(a * f, 24 * (this.sets.now?.info.size || 1024) / this.dpr));
            const px = (x ?? c.clientWidth / 2) - c.clientWidth / 2, py = (y ?? c.clientHeight / 2) - c.clientHeight / 2;
            this.at[0] += px / a - px / b; this.at[1] += py / a - py / b; this.zoom = b;
        }
        this.touch();
    }

    look(how) {
        if (this.mode === "ball") this.ball = { zoom: 1, turn: [0, 0] };
        else if (this.mode === "floor") this.floor = { zoom: 1, turn: [0.35, 0.62], at: [0.5, 0.5] };
        else if (how === "repeat") { this.zoom = this.fit() / 3; this.at = [0.5, 0.5]; }
        else if (how === "full") this.zoom = (this.full || this.sets.now?.info.size || 1024) / this.dpr;
        else { this.zoom = 0; this.at = [0.5, 0.5]; }
        this.used = Date.now(); this.draw();
    }

    // What is seen, in the words of patina/gui/picture.py; and the page turned to such a view.
    view() {
        const m = this.mode, c = this.canvas, o = m === "ball" ? this.ball : m === "floor" ? this.floor : null;
        return { shape: m, map: this.map, at: m === "ball" ? [0.5, 0.5] : m === "floor" ? o.at : this.at, scale: this.scale * this.dpr, whole: this.whole,
            canvas: [Math.round(c.clientWidth * this.dpr), Math.round(c.clientHeight * this.dpr)], light: this.light, bright: this.bright, turn: o ? o.turn : [0, 0] };
    }
    turnTo(v) {
        if (!v.stay) {
            this.mode = v.shape || "flat"; this.map = v.map || "lit";
            if (v.scale) {                              // back to a view that view() gave
                if (this.mode === "flat") { this.at = [...v.at]; this.zoom = v.whole ? 0 : v.scale / this.dpr; }
                else { const o = this[this.mode]; o.turn = [...v.turn]; o.zoom *= v.scale / this.dpr / this.scale; if (this.mode === "floor") o.at = [...v.at]; }
            } else {
                this.look(v.look || "fit");
                if (this.mode === "flat" && v.zoom) this.zoom = v.zoom * (this.full || 1024) / this.dpr;
                else if (this.mode === "flat" && v.at) this.zoom = this.fit();
                if (this.mode === "flat" && v.at) this.at = [...v.at];
                if (this.mode === "floor") { if (v.at) this.floor.at = [...v.at]; if (v.zoom) this.floor.zoom = Math.max(0.4, Math.min(12, v.zoom)); }
            }
        }
        if (v.light) this.light = [...v.light];
        if (v.bright != null) this.bright = v.bright;
        this.draw();
    }

    // The place of the tile under a pixel of the page, or null; and back. The relief is left out: it is small beside a finger.
    placeAt(x, y) {
        const c = this.canvas, k = this.scale, px = x - c.clientWidth / 2, py = y - c.clientHeight / 2, wrap = p => p.map(v => ((v % 1) + 1) % 1), i = this.sets.now?.info || {};
        const inside = p => (i.strip || i.atlas) && (p[1] < 0 || p[1] > 1) || i.atlas && (p[0] < 0 || p[0] > 1) ? null : wrap(p);
        if (this.mode === "ball") {
            const r = this.radius(), p = [px / k / r, py / k / r], z = 1 - p[0] * p[0] - p[1] * p[1];
            if (z < 0) return null;
            const [a, b] = this.ball.turn, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), w = Math.sqrt(z);
            const o = [ca * p[0] + sa * sb * p[1] + sa * cb * w, cb * p[1] - sb * w, -sa * p[0] + ca * sb * p[1] + ca * cb * w];
            return inside([Math.atan2(o[0], o[2]) / Math.PI + 0.5, Math.acos(Math.max(-1, Math.min(1, -o[1]))) / Math.PI]);
        }
        if (this.mode === "floor") {
            const { turn: [a, e], at } = this.floor, f = 1.35 * Math.min(c.clientWidth, c.clientHeight), far = f / k, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
            const down = f * se + py * ce;
            if (down <= 0.05 * f) return null;
            const t = far * se / down, side = px * t, near = (py * se - f * ce) * t + far * ce;
            return inside([at[0] + ca * side - sa * near, at[1] + sa * side + ca * near]);
        }
        return inside([this.at[0] + px / k, this.at[1] + py / k]);
    }
    pixelOf(p) {
        const c = this.canvas, k = this.scale, w = c.clientWidth / 2, h = c.clientHeight / 2, close = (v, m) => v - Math.round(v - m);     // the repeat that is closest to the middle
        if (this.mode === "ball") {
            const r = this.radius(), [a, b] = this.ball.turn, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
            for (const u of [p[0], p[0] + 1]) {
                const phi = (u - 0.5) * Math.PI, th = p[1] * Math.PI, o = [Math.sin(th) * Math.sin(phi), -Math.cos(th), Math.sin(th) * Math.cos(phi)];
                const q = [ca * o[0] - sa * o[2], sa * sb * o[0] + cb * o[1] + ca * sb * o[2], sa * cb * o[0] - sb * o[1] + ca * cb * o[2]];
                if (q[2] > 0.1) return [w + q[0] * r * k, h + q[1] * r * k];
            }
            return null;
        }
        if (this.mode === "floor") {
            const { turn: [a, e], at } = this.floor, f = 1.35 * Math.min(c.clientWidth, c.clientHeight), far = f / k, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
            const x = close(p[0], at[0]) - at[0], y = close(p[1], at[1]) - at[1], side = ca * x + sa * y, near = -sa * x + ca * y, deep = far - near * ce;
            return deep > 0.05 * far ? [w + f * side / deep, h + f * near * se / deep] : null;
        }
        return [w + (close(p[0], this.at[0]) - this.at[0]) * k, h + (close(p[1], this.at[1]) - this.at[1]) * k];
    }
    radius() { const d = Math.max(this.sets.now?.info.depth || 0, 0) * Math.PI, r = Math.min(0.92, 0.98 / (1 + d)); return r * (1 + d / 2); }

    touch() {                                           // coarser while something moves, fine as soon as it rests
        this.used = Date.now(); this.moving = 1; clearTimeout(this.rest);
        this.rest = setTimeout(() => { this.moving = 0; this.draw(); }, 140);
        this.draw();
    }

    draw() { if (!this.queued) { this.queued = true; requestAnimationFrame(() => { this.queued = false; this.paint(); }); } }

    paint() {
        const gl = this.gl, c = this.canvas, u = this.u, w = Math.round(c.clientWidth * this.dpr), h = Math.round(c.clientHeight * this.dpr);
        if (this.lost || !w || !h) return;
        if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
        gl.viewport(0, 0, w, h); gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
        const { now, other } = this.sets;
        if (!now || !this.env) return;
        const ball = this.mode === "ball", turn = ball ? this.ball.turn : this.mode === "floor" ? this.floor.turn : [0, 0];
        gl.uniform2f(u.uCanvas, w, h); gl.uniform1i(u.uSS, this.moving || this.slow && now.info.draft ? 1 : 2); gl.uniform1i(u.uChan, MAPS[this.map]);
        gl.uniform2f(u.uPad, ...this.light); gl.uniform2f(u.uTurn, ...turn); gl.uniform1f(u.uBright, this.bright); gl.uniform1f(u.uShadows, this.shadows ? 1 : 0);
        gl.uniform2f(u.uAt, ...(ball ? [0, 0] : this.mode === "floor" ? this.floor.at : this.at)); gl.uniform1f(u.uZoom, this.scale * this.dpr);
        [this.env, this.lut].forEach((t, i) => { gl.activeTexture(gl.TEXTURE4 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
        const paint = (set, x0, x1) => {
            if (x1 <= x0) return;
            const { info, tex } = set;
            tex.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
            gl.uniform1i(u.uMode, info.plain ? MODES.plain : MODES[this.mode]); gl.uniform1f(u.uDepth, info.depth || 0); gl.uniform1f(u.uSize, info.size);
            gl.uniform1f(u.uEnds, info.atlas ? 2 : info.strip ? 1 : 0); gl.uniform1f(u.uOpacity, info.holes ? 2 : info.opacity ? 1 : 0);
            gl.enable(gl.SCISSOR_TEST); gl.scissor(x0, 0, x1 - x0, h); gl.drawArrays(gl.TRIANGLES, 0, 3);
        };
        const cut = other && !(this.mode !== "flat" && other.info.plain) ? Math.round(this.wipe * w) : 0;
        if (cut) paint(other, 0, cut);
        paint(now, cut, w);
        this.onDraw?.();
    }
}
