// The picture of a material: Patina's own light model (patina/preview/sheet.wgsl and openpbr.wgsl), with a light that can be moved.
// One text for two users: the browser compiles it as WebGL 2 (viewer.js), Patina itself as Vulkan GLSL (patina/gui/picture.py), so that
// the pictures an agent gets are the ones the page shows. Each puts its own first lines in front; the uniforms are read from here.
// x right, y down, z towards the viewer; row 0 of a texture is its top.

uniform sampler2D tA, tB, tC, tD, tEnv, tLut;       // colour + roughness, normal + height, metal + shading + opacity, glow, surroundings, reflection table
uniform vec2 uCanvas, uAt, uPad, uTurn;             // pixels; the place of the texture in the middle; the light on its pad; how far ball or floor are turned
uniform float uZoom, uBright, uShadows;             // pixels per tile (ball: per radius); brightness in steps of two; 0 or 1
uniform float uDepth, uSize, uEnds, uOpacity;       // of the material: depth of its relief, texels, 1 a strip 2 an atlas, 0 solid 1 lets light through 2 has holes
uniform int uMode, uChan, uSS;                      // 0 flat, 1 ball, 2 the original as it is, 3 floor; -1 lit or one map; samples per pixel across

const float PI = 3.14159265;
vec3 gLight;                     // towards the light
vec3 gPower;                     // the light, the surroundings, the brightness
mat3 gSky;                       // from the surface to the surroundings
mat3 gTurn;                      // ball: back to the place before it was turned

struct Surf { vec3 albedo; float rough; vec3 n; float h; float metal; float ao; float opacity; vec3 emit; };

vec2 ends(vec2 uv) {             // a strip does not repeat down, an atlas not at all
    float e = 0.5 / uSize;
    if (uEnds > 0.5) uv.y = clamp(uv.y, e, 1.0 - e);
    if (uEnds > 1.5) uv.x = clamp(uv.x, e, 1.0 - e);
    return uv;
}
float high(vec2 uv, float lod) { return textureLod(tB, ends(uv), lod).w; }
// The same for a surface with holes: nothing is there where it is open. From far off, where a pixel holds more than one hole, it lies there as a veil.
float solid(vec2 uv, float lod) {
    vec2 at = ends(uv);
    float h = textureLod(tB, at, lod).w;
    return uOpacity > 1.5 && textureLod(tC, at, lod).z < mix(0.5, 0.02, smoothstep(1.0, 3.0, lod)) ? -9.0 : h;
}

Surf surf(vec2 uv, float lod) {
    uv = ends(uv);
    vec4 a = textureLod(tA, uv, lod), b = textureLod(tB, uv, lod), c = textureLod(tC, uv, lod);
    Surf s;
    s.albedo = a.rgb; s.rough = clamp(a.a, 0.02, 1.0);
    float nl = length(b.xyz);
    s.n = nl > 1e-6 ? b.xyz / nl : vec3(0.0, 0.0, 1.0);
    s.h = b.w; s.metal = c.x; s.ao = c.y; s.opacity = c.z;
    s.emit = textureLod(tD, uv, lod).rgb;
    return s;
}

// ---------------------------------------------------------------- OpenPBR: see patina/preview/openpbr.wgsl
const float IOR = 1.5, F0 = 0.04, FON_1 = 0.28779341, FON_2 = 0.07248821;
float fresnel(float mu) {
    float t = sqrt(max(1.0 - (1.0 - mu * mu) / (IOR * IOR), 0.0));
    float s = (mu - IOR * t) / (mu + IOR * t), p = (IOR * mu - t) / (IOR * mu + t);
    return 0.5 * (s * s + p * p);
}
float fonAlbedo(float mu, float r) {
    float c = 1.0 - mu;
    return (1.0 + r * c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)))) / (1.0 + FON_1 * r);
}
vec3 eonMs(vec3 rho, float r) {
    float avg = (1.0 + FON_2 * r) / (1.0 + FON_1 * r);
    return rho * rho * avg / (vec3(1.0) - rho * (1.0 - avg));
}
vec3 eon(vec3 rho, float r, float ndl, float ndv, float ldv) {
    float s = ldv - ndl * ndv;
    float st = s > 0.0 ? s / max(max(ndl, ndv), 1e-6) : s;
    float avg = (1.0 + FON_2 * r) / (1.0 + FON_1 * r);
    vec3 one = rho * (1.0 + r * st) / (1.0 + FON_1 * r);
    vec3 many = eonMs(rho, r) * max(1.0 - fonAlbedo(ndv, r), 1e-7) * max(1.0 - fonAlbedo(ndl, r), 1e-7) / max(1.0 - avg, 1e-7);
    return (one + many) / PI;
}
vec3 eonAlbedo(vec3 rho, float r, float ndv) { float e = fonAlbedo(ndv, r); return rho * e + eonMs(rho, r) * (1.0 - e); }
float lost(vec3 lut) { float e = clamp(lut.x + lut.y, 1e-3, 1.0); return (1.0 - e) / e; }
vec3 lutAt(float ndv, float rough) { return textureLod(tLut, (vec2(clamp(ndv, 0.0, 1.0), clamp(rough, 0.0, 1.0)) * 63.0 + 0.5) / 64.0, 0.0).rgb; }

vec3 direct(Surf s, vec3 lut, vec3 n, vec3 v, vec3 l) {
    float ndl = dot(n, l);
    if (ndl <= 0.0) return vec3(0.0);
    float ndv = max(dot(n, v), 1e-4);
    vec3 h = normalize(v + l);
    float ndh = max(dot(n, h), 0.0), vdh = clamp(dot(v, h), 0.0, 1.0), a = max(s.rough * s.rough, 4e-4), a2 = a * a;
    float dd = ndh * ndh * (a2 - 1.0) + 1.0;
    float dg = a2 / (PI * dd * dd) * 0.5 / max(ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2), 1e-6);
    float ls = lost(lut), fd = 1.0 + F0 * ls;
    vec3 fm = s.albedo + (vec3(1.0) - s.albedo) * pow(1.0 - vdh, 5.0);
    vec3 mt = dg * fm * (vec3(1.0) + s.albedo * ls);
    vec3 di = vec3(dg * fresnel(vdh) * fd) + max(1.0 - lut.z * fd, 0.0) * eon(s.albedo, s.rough, ndl, ndv, dot(l, v));
    return mix(di, mt, s.metal) * ndl;
}
vec3 envLevel(vec3 d, float level) {
    d = normalize(gSky * d);
    float x = atan(d.x, d.z) / (2.0 * PI) + 0.5, y = clamp(acos(clamp(-d.y, -1.0, 1.0)) / PI * 64.0, 0.5, 63.5);
    return textureLod(tEnv, vec2(x, (level * 64.0 + y) / 384.0), 0.0).rgb;
}
vec3 envSpec(vec3 d, float rough) {
    float lv = clamp(rough * 4.0, 0.0, 4.0), i = floor(lv);
    return mix(envLevel(d, i), envLevel(d, min(i + 1.0, 4.0)), lv - i);
}
vec3 bounces(float ao, vec3 c) {
    vec3 a = 2.0404 * c - 0.3324, b = -4.7951 * c + 0.6417, d = 2.7552 * c + 0.6903;
    return clamp(max(vec3(ao), ((ao * a + b) * ao + d) * ao), 0.0, 1.0);
}
vec3 around(Surf s, vec3 lut, vec3 n, vec3 v) {
    float ndv = max(dot(n, v), 1e-4), ls = lost(lut);
    float so = clamp(pow(ndv + s.ao, exp2(-16.0 * s.rough - 1.0)) - 1.0 + s.ao, 0.0, 1.0);
    vec3 es = envSpec(reflect(-v, n), s.rough), ed = envLevel(n, 5.0), once = s.albedo * lut.x + vec3(lut.y);
    vec3 mt = (once * es + once * s.albedo * ls * ed) * so;
    vec3 di = lut.z * (es + F0 * ls * ed) * so + max(1.0 - lut.z * (1.0 + F0 * ls), 0.0) * eonAlbedo(s.albedo, s.rough, ndv) * ed * bounces(s.ao, s.albedo);
    return mix(di, mt, s.metal);
}
vec3 lit(Surf s, vec3 n, vec3 v, float shadow) {
    vec3 lut = lutAt(max(dot(n, v), 1e-4), s.rough);
    return (direct(s, lut, n, v, gLight) * vec3(1.0, 0.98, 0.95) * gPower.x * shadow + around(s, lut, n, v) * gPower.y + s.emit) * gPower.z;
}
vec3 aces(vec3 c) {
    const mat3 m1 = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    const mat3 m2 = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    vec3 a = m1 * max(c, vec3(0.0));
    return clamp(m2 * ((a * (a + 0.0245786) - 0.000090537) / (a * (0.983729 * a + 0.4329510) + 0.238081)), 0.0, 1.0);
}
vec3 srgb(vec3 x) { vec3 c = clamp(x, 0.0, 1.0); return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, vec3(lessThanEqual(c, vec3(0.0031308)))); }
vec3 checker(vec2 p) { ivec2 q = ivec2(floor(p / 12.0)); return vec3(((q.x + q.y) & 1) != 0 ? 0.22 : 0.14); }

// ---------------------------------------------------------------- flat
float flatShadow(vec2 uv, float h0, float lod) {
    if (uShadows < 0.5 || uDepth <= 0.0) return 1.0;
    float lxy = length(gLight.xy);
    if (lxy < 1e-4) return 1.0;
    vec2 dir = gLight.xy / lxy;
    float rise = gLight.z / lxy, maxd = min((1.0 - h0) * uDepth / max(rise, 1e-4), 2.0);
    if (maxd <= 0.0) return 1.0;
    float steps = clamp(ceil(128.0 * maxd), 32.0, 192.0), soft = max(max(rise, 0.12) * 0.9 * exp2(lod) / uSize, uDepth * 0.015), vis = 1.0;
    for (float i = 1.0; i <= steps; i += 1.0) {
        float u = i / steps, t = maxd * u * u;
        vis = min(vis, clamp(1.0 - (high(uv + dir * t, lod) * uDepth - h0 * uDepth - rise * t) / soft, 0.0, 1.0));
        if (vis <= 0.01) break;
    }
    return vis;
}
vec3 mapOf(vec2 uv, float lod) {
    uv = ends(uv);
    if (uChan == 0) return srgb(textureLod(tA, uv, lod).rgb);
    if (uChan == 1) return normalize(textureLod(tB, uv, lod).xyz) * 0.5 + 0.5;
    if (uChan == 2) return vec3(textureLod(tA, uv, lod).a);
    if (uChan == 3) return vec3(textureLod(tC, uv, lod).x);
    if (uChan == 4) return vec3(textureLod(tB, uv, lod).w);
    if (uChan == 5) return vec3(textureLod(tC, uv, lod).y);
    if (uChan == 6) return srgb(textureLod(tD, uv, lod).rgb);
    return vec3(textureLod(tC, uv, lod).z);
}
vec4 flatAt(vec2 px) {
    vec2 uv = (px - 0.5 * uCanvas) / uZoom + uAt;
    if ((uEnds > 0.5 && (uv.y < 0.0 || uv.y > 1.0)) || (uEnds > 1.5 && (uv.x < 0.0 || uv.x > 1.0))) return vec4(0.0);
    float lod = max(log2(uSize / uZoom), 0.0);
    if (uMode == 2) return vec4(textureLod(tA, ends(uv), lod).rgb, 1.0);
    if (uChan >= 0) return vec4(mapOf(uv, lod), 1.0);
    Surf s = surf(uv, lod);
    vec3 c = lit(s, s.n, vec3(0.0, 0.0, 1.0), flatShadow(uv, s.h, lod));
    if (uOpacity > 0.5) c = mix(checker(px), c, s.opacity);
    return vec4(srgb(aces(c)), 1.0);
}

// ---------------------------------------------------------------- with real relief: ball and floor
// A steep side is one or two pixels of the texture. Pulled down along the side they would make streaks, so the texture is folded over the
// edge above instead. lie: how high the place is that the eye has met, 0 to 1.
Surf skin(vec2 uv, float lod, float lie) {
    Surf s = surf(uv, lod);
    if (uDepth <= 0.0) return s;
    float e = exp2(lod) / uSize;
    vec2 g = vec2(high(uv + vec2(e, 0.0), lod) - high(uv - vec2(e, 0.0), lod), high(uv + vec2(0.0, e), lod) - high(uv - vec2(0.0, e), lod)) * uDepth / (2.0 * e);
    float steep = length(g), w = smoothstep(1.2, 2.4, steep);
    if (w <= 0.0) return s;
    vec2 into = g / steep, edge = uv;
    float top = lie;
    for (float k = 1.0; k <= 8.0; k += 1.0) {
        float h = high(uv + into * e * k, lod);
        if (h < top + 0.5 * e / uDepth) break;
        top = h; edge = uv + into * e * k;
    }
    Surf t = surf(edge + into * (e + 0.7 * max(top - lie, 0.0) * uDepth), lod);
    s.albedo = mix(s.albedo, t.albedo, w); s.rough = mix(s.rough, t.rough, w); s.metal = mix(s.metal, t.metal, w); s.emit = mix(s.emit, t.emit, w);
    s.n = normalize(mix(s.n, normalize(vec3(-g, 1.0)) + 0.7 * vec3(t.n.xy, 0.0), w));
    return s;
}
vec4 there(vec3 c, Surf s, vec2 px, float lod) {         // what a place in space looks like: open, half open, solid
    if (uOpacity > 1.5) return vec4(srgb(aces(c)), mix(1.0, s.opacity, smoothstep(1.0, 3.0, lod)));
    if (uOpacity > 0.5) c = mix(checker(px), c, s.opacity);
    return vec4(srgb(aces(c)), 1.0);
}

// The floor from a camera that looks at the place uAt. uTurn: the direction it looks in, and how steeply down.
vec4 floorAt(vec2 px) {
    vec2 q = px - 0.5 * uCanvas;
    float ca = cos(uTurn.x), sa = sin(uTurn.x), ce = cos(uTurn.y), se = sin(uTurn.y), f = 1.35 * min(uCanvas.x, uCanvas.y), far = f / uZoom;
    vec3 right = vec3(ca, sa, 0.0), near = vec3(-sa, ca, 0.0), up = vec3(0.0, 0.0, 1.0);
    vec3 eye = vec3(uAt, 0.0) + far * (ce * near + se * up), d = normalize(-f * (ce * near + se * up) + q.x * right + q.y * (se * near - ce * up));
    if (d.z > -0.02) return vec4(0.0);
    float t0 = -eye.z / d.z, dist = t0, lie = 1.0, wide = t0 / f, lod = max(log2(uSize * wide) + 0.5 * log2(1.0 / max(-d.z, 0.06)), 0.0);
    if (uDepth > 0.0) {
        float len = uDepth / -d.z, steps = clamp(ceil(len * length(d.xy) * uSize * exp2(-lod)), 24.0, 128.0), last = t0, t = t0;
        bool hit = false;
        for (float i = 0.0; i <= steps; i += 1.0) {
            t = t0 + len * i / steps;
            vec3 at = eye + d * t;
            if (at.z / uDepth + 1.0 <= solid(at.xy, lod) + 1e-4) { hit = true; break; }
            last = t;
        }
        if (!hit) { if (uOpacity > 1.5) return vec4(0.0); t = t0 + len; }
        else for (int k = 0; k < 6; k++) {
            float m = 0.5 * (last + t); vec3 at = eye + d * m;
            if (at.z / uDepth + 1.0 <= solid(at.xy, lod) + 1e-4) t = m; else last = m;
        }
        dist = t; lie = clamp((eye.z + d.z * t) / uDepth + 1.0, 0.0, 1.0);
    }
    vec2 uv = eye.xy + d.xy * dist;
    if ((uEnds > 0.5 && (uv.y < 0.0 || uv.y > 1.0)) || (uEnds > 1.5 && (uv.x < 0.0 || uv.x > 1.0))) return vec4(0.0);
    if (uOpacity > 1.5 && uDepth <= 0.0 && solid(uv, lod) < 0.0) return vec4(0.0);
    float fade = smoothstep(0.02, 0.12, -d.z);                                   // towards the horizon
    if (uChan >= 0) return vec4(mapOf(uv, lod), fade);
    Surf s = skin(uv, lod, lie);
    vec3 c = lit(s, s.n, -d, flatShadow(uv, lie, lod));
    vec4 o = there(c, s, px, lod);
    return vec4(o.rgb, o.a * fade);
}

// The ball: its outline shows the relief.
vec2 ballUv(vec3 n) { return vec2(atan(n.x, n.z) / PI + 0.5, acos(clamp(-n.y, -1.0, 1.0)) / PI); }
float ballShadow(vec3 at, vec3 N, float rIn, float disp, float lod) {
    float ndl = dot(N, gLight);
    if (uShadows < 0.5 || disp <= 1e-4) return 1.0;
    if (ndl <= 0.01) return 0.0;
    float r = length(at), rOut = rIn + disp, maxT = sqrt(max(r * r * (ndl * ndl - 1.0) + rOut * rOut, 0.0)) - r * ndl;
    float steps = clamp(ceil(96.0 * maxT), 32.0, 128.0), vis = 1.0;
    vec3 from = at + N * max(disp * 0.04, 0.0008);
    for (float i = 1.0; i <= steps; i += 1.0) {
        float u = i / steps, t = maxT * u * u;
        vec3 pos = from + gLight * t;
        float rad = length(pos);
        if (rad > rOut + 0.002) break;
        vis = min(vis, clamp(10.0 * (rad - rIn - high(ballUv(gTurn * pos / rad), lod) * disp) / max(t, 1e-4) + 0.5, 0.0, 1.0));
        if (vis <= 0.01) break;
    }
    return vis;
}
vec4 ballAt(vec2 px) {
    vec2 p = (px - 0.5 * uCanvas - uAt) / uZoom;
    float relief = max(uDepth, 0.0) * PI, rIn = min(0.92, 0.98 / (1.0 + relief)), disp = relief * rIn, rOut = rIn + disp, r2 = dot(p, p);
    if (r2 > rOut * rOut) return vec4(0.0);
    float lod = max(log2(uSize / (PI * rIn * uZoom)), 0.0), z;
    bool core = r2 < rIn * rIn;
    if (disp <= 1e-4) {
        if (!core) return vec4(0.0);
        z = sqrt(rIn * rIn - r2);
    } else {
        float a = sqrt(max(rOut * rOut - r2, 0.0)), b = core ? sqrt(rIn * rIn - r2) : -a, steps = clamp(ceil(340.0 * disp), 48.0, 160.0), last = a;
        bool hit = false;
        for (float i = 1.0; i <= steps; i += 1.0) {
            z = mix(a, b, i / steps);
            vec3 q = vec3(p, z); float rad = length(q);
            if (rad <= rIn + solid(ballUv(gTurn * q / rad), lod) * disp + 1e-5) { hit = true; break; }
            last = z;
        }
        if (!hit) { if (!core || uOpacity > 1.5) return vec4(0.0); z = b; }
        else for (int k = 0; k < 6; k++) {
            float m = 0.5 * (last + z); vec3 q = vec3(p, m); float rad = length(q);
            if (rad <= rIn + solid(ballUv(gTurn * q / rad), lod) * disp + 1e-5) z = m; else last = m;
        }
    }
    vec3 at = vec3(p, z), N = normalize(at), O = gTurn * N;                   // O: the same place on the ball before it was turned
    float phi = atan(O.x, O.z), st = max(length(O.xz), 1e-5);
    lod += 0.5 * log2(1.0 / max(N.z, 0.12));
    vec2 uv = ballUv(O);
    if (uOpacity > 1.5 && disp <= 1e-4 && solid(uv, lod) < 0.0) return vec4(0.0);
    if (uChan >= 0) return vec4(mapOf(uv, lod), 1.0);
    vec3 T = vec3(cos(phi), 0.0, -sin(phi)), B = vec3(sin(phi) * -O.y, st, cos(phi) * -O.y);
    Surf s = skin(uv, lod, clamp((length(at) - rIn) / max(disp, 1e-4), 0.0, 1.0));
    vec3 n = transpose(gTurn) * normalize(T * s.n.x + B * s.n.y + O * s.n.z);
    vec3 c = lit(s, n, vec3(0.0, 0.0, 1.0), ballShadow(at, N, rIn, disp, lod) * smoothstep(0.0, 0.16, dot(N, gLight)));
    return there(c, s, px, lod);
}

void main() {
    float lz = sqrt(max(1.0 - dot(uPad, uPad), 0.01));                          // the light: low at the rim of its pad and strong, straight from the front and soft in the middle
    gLight = normalize(vec3(uPad, lz));
    float k = clamp((gLight.z - 0.36) / 0.26, 0.0, 1.0), ca = cos(uTurn.x), sa = sin(uTurn.x), cb = cos(uTurn.y), sb = sin(uTurn.y);
    gPower = vec3(mix(4.5, 1.5, k), mix(0.14, 0.85, k), exp2(uBright));
    gSky = mat3(1.0); gTurn = mat3(1.0);
    if (uMode == 1) gTurn = mat3(ca, 0.0, -sa, sa * sb, cb, ca * sb, sa * cb, -sb, ca * cb);
    if (uMode == 3) {                                                            // it lies under the same surroundings: up is up
        gLight = vec3(ca * gLight.x - sa * gLight.y, sa * gLight.x + ca * gLight.y, gLight.z);
        gSky = mat3(ca, 0.0, -sa, sa, 0.0, ca, 0.0, -1.0, 0.0);
    }
    vec4 sum = vec4(0.0);
    for (int j = 0; j < uSS; j++) for (int i = 0; i < uSS; i++) {
        vec2 q = PIXEL - 0.5 + (vec2(float(i), float(j)) + 0.5) / float(uSS);
        vec4 c = uMode == 1 ? ballAt(q) : uMode == 3 ? floorAt(q) : flatAt(q);
        sum += vec4(c.rgb * c.a, c.a);
    }
    outColor = sum / float(uSS * uSS);
}
