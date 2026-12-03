"""GLSL 3.30 shader sources."""

# ------------------------------------------------------------- shared particle path
PATH = """
uniform float u_time;
uniform float u_swirl;
in vec3 in_target;
in vec3 in_start;
in vec3 in_color;
in vec4 in_params;   // delay, fall, seed, brightness

// Analytic particle trajectory: gravity-like acceleration, spiral inward, soft landing.
vec3 particle_pos(float t, out float u, out float sy) {
    float delay = in_params.x, fall = in_params.y, seed = in_params.z;
    u  = clamp((t - delay) / fall, 0.0, 1.0);
    sy = mix(u * u, 1.0 - pow(1.0 - u, 3.0), u);          // accelerate, then ease out
    float ex = smoothstep(0.0, 1.0, u);                     // lateral convergence
    vec2 xz = mix(in_start.xz, in_target.xz, ex);
    float ang = u_swirl * (1.0 - sy) * (1.0 - sy) * (0.4 + seed);
    float c = cos(ang), s = sin(ang);
    xz = vec2(c * xz.x - s * xz.y, s * xz.x + c * xz.y);
    xz += vec2(sin(t * 2.3 + seed * 40.0), cos(t * 1.9 + seed * 27.0)) * 0.05 * (1.0 - sy);
    return vec3(xz.x, mix(in_start.y, in_target.y, sy), xz.y);
}
"""

# ------------------------------------------------------------------------ cubes
CUBE_VS = "#version 330\n" + PATH + """
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_voxel;
uniform float u_spark;
uniform float u_selfglow;
uniform float u_wave_y;
uniform float u_wave_w;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
out vec3 v_col;
out vec3 v_emit;
out vec3 v_nview;
out vec3 v_pview;
out vec2 v_uv;
out float v_settle;

void main() {
    float u, sy;
    vec3 pc = particle_pos(u_time, u, sy);
    if (u <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_col = vec3(0.0); v_emit = vec3(0.0); v_nview = vec3(0.0, 0.0, 1.0);
        v_pview = vec3(0.0); v_uv = vec2(0.0); v_settle = 0.0;
        return;
    }
    float delay = in_params.x, fall = in_params.y, seed = in_params.z, bright = in_params.w;
    float appear = smoothstep(0.0, 0.05, u);
    float land   = smoothstep(0.80, 1.0, u);
    float spark  = u_spark * (0.6 + 0.8 * fract(seed * 17.31));
    float size   = mix(spark, u_voxel, land) * appear;

    float a = (1.0 - sy) * (seed * 9.0 + 3.0);               // tumble while falling, settle flat
    float b = a * 0.7;
    mat3 ry = mat3(cos(a), 0.0, -sin(a), 0.0, 1.0, 0.0, sin(a), 0.0, cos(a));
    mat3 rx = mat3(1.0, 0.0, 0.0, 0.0, cos(b), sin(b), 0.0, -sin(b), cos(b));
    mat3 R = ry * rx;

    vec3 world = pc + R * in_pos * size;
    vec4 pv = u_view * vec4(world, 1.0);
    gl_Position = u_proj * pv;
    v_pview = pv.xyz;
    v_nview = mat3(u_view) * (R * in_normal);
    v_uv = in_uv;
    v_settle = land;

    float tl = u_time - (delay + fall);
    float flash = tl > 0.0 ? exp(-tl * 2.2) : 0.0;           // landing flash
    vec3 sparkc = mix(vec3(0.75, 0.9, 1.0), in_color, 0.45) * bright * 0.75;
    float w = exp(-pow((pc.y - u_wave_y) / u_wave_w, 2.0)) * step(0.999, u);

    v_col  = in_color * mix(0.3, 1.0, land);
    v_emit = in_color * u_selfglow
           + (in_color * 1.4 + 0.25) * flash * bright * 0.7
           + (in_color * 0.7 + 0.04) * w
           + sparkc * (1.0 - land);
}
"""

CUBE_FS = """#version 330
uniform float u_edge;
in vec3 v_col;
in vec3 v_emit;
in vec3 v_nview;
in vec3 v_pview;
in vec2 v_uv;
in float v_settle;
out vec4 f_color;

void main() {
    vec3 n = normalize(v_nview);
    vec3 V = normalize(-v_pview);
    vec3 L1 = normalize(vec3(-0.45, 0.65, 0.75));
    vec3 L2 = normalize(vec3(0.70, -0.25, 0.35));
    float d1 = max(dot(n, L1), 0.0);
    float d2 = max(dot(n, L2), 0.0);
    vec3 light = vec3(0.30, 0.33, 0.40)
               + vec3(1.00, 0.95, 0.88) * 0.95 * d1
               + vec3(0.35, 0.50, 0.95) * 0.40 * d2;
    float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    float d = min(min(v_uv.x, 1.0 - v_uv.x), min(v_uv.y, 1.0 - v_uv.y));
    float edge = 1.0 - smoothstep(0.0, 0.16, d);

    vec3 col = v_col * light
             + v_emit
             + rim * v_col * 0.35 * v_settle
             + edge * (v_col * 0.75 + 0.025) * u_edge * v_settle;
    f_color = vec4(col, 1.0);
}
"""

# ----------------------------------------------------------------------- trails
TRAIL_VS = "#version 330\n" + PATH + """
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_trail;
uniform float u_gain;
out vec4 v_color;

void main() {
    bool head = gl_VertexID == 0;
    float seed = in_params.z;
    float u0, sy0;
    vec3 ph = particle_pos(u_time, u0, sy0);
    float tt = u_time - (head ? 0.0 : u_trail * (0.7 + 0.6 * fract(seed * 7.13)));
    float u, sy;
    vec3 p = particle_pos(tt, u, sy);
    if (u0 <= 0.02 || u0 >= 0.97) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        return;
    }
    gl_Position = u_proj * u_view * vec4(p, 1.0);
    float fade = smoothstep(0.02, 0.15, u0) * (1.0 - smoothstep(0.78, 0.97, u0));
    vec3 c = mix(vec3(0.8, 0.92, 1.0), in_color, 0.55) * in_params.w * u_gain;
    v_color = vec4(c, (head ? 1.0 : 0.0) * fade);
}
"""

TRAIL_FS = """#version 330
in vec4 v_color;
out vec4 f_color;
void main() { f_color = v_color; }
"""

# ------------------------------------------------------------------------ stars
STAR_VS = """#version 330
uniform mat4 u_viewrot;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_px;
uniform float u_fade;
in vec3 in_dir;
in vec4 in_attr;     // size, brightness, phase, temperature
out vec3 v_color;
void main() {
    gl_Position = u_proj * u_viewrot * vec4(in_dir * 100.0, 1.0);
    float tw = 0.72 + 0.28 * sin(u_time * (1.0 + in_attr.z * 3.0) + in_attr.z * 50.0);
    gl_PointSize = max(in_attr.x * u_px * (0.9 + 0.2 * tw), 1.0);
    vec3 col = mix(vec3(0.62, 0.76, 1.0), vec3(1.0, 0.86, 0.66), in_attr.w);
    v_color = col * in_attr.y * tw * u_fade;
}
"""

STAR_FS = """#version 330
in vec3 v_color;
out vec4 f_color;
void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float a = pow(clamp(1.0 - r, 0.0, 1.0), 2.0);
    f_color = vec4(v_color * a, a);
}
"""

# ------------------------------------------------------------------------- dust
DUST_VS = """#version 330
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_px;
uniform float u_fade;
uniform float u_focus;
uniform vec3 u_box;
in vec3 in_base;     // -1..1
in vec4 in_attr;     // size, brightness, phase, speed
out float v_alpha;
out vec3 v_tint;
void main() {
    vec3 p = in_base * u_box;
    p.y = mod(p.y - u_time * in_attr.w + u_box.y, 2.0 * u_box.y) - u_box.y;
    p.x += sin(u_time * 0.30 + in_attr.z * 6.28) * 0.45;
    p.z += cos(u_time * 0.27 + in_attr.z * 9.00) * 0.45;
    vec4 pv = u_view * vec4(p, 1.0);
    float d = max(-pv.z, 0.01);
    gl_Position = u_proj * pv;
    float coc = abs(d - u_focus) / u_focus;                     // depth-of-field blur amount
    gl_PointSize = clamp(in_attr.x * u_px * (14.0 / d) * (1.0 + coc * 3.5), 1.0, 56.0);
    float yy = (p.y + u_box.y) / (2.0 * u_box.y);
    float edge = smoothstep(0.0, 0.15, yy) * (1.0 - smoothstep(0.85, 1.0, yy));
    float flick = 0.75 + 0.25 * sin(u_time * 1.3 + in_attr.z * 30.0);
    v_alpha = in_attr.y * edge * flick * u_fade * smoothstep(1.0, 4.0, d) / (1.0 + coc * coc * 6.0);
    v_tint = mix(vec3(0.55, 0.75, 1.0), vec3(1.0, 0.8, 0.6), fract(in_attr.z * 13.7));
}
"""

DUST_FS = """#version 330
in float v_alpha;
in vec3 v_tint;
out vec4 f_color;
void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float a = smoothstep(1.0, 0.2, r);
    f_color = vec4(v_tint * a * v_alpha, a);
}
"""

# ---------------------------------------------------------------- fullscreen pass
FS_VS = """#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

BG_FS = """#version 330
uniform mat3 u_cam;
uniform vec2 u_res;
uniform float u_tan;
uniform float u_time;
uniform float u_fade;
in vec2 v_uv;
out vec4 f_color;

float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 5; i++) { s += a * noise(p); p *= 2.03; a *= 0.5; } return s; }

void main() {
    vec2 uv = v_uv * 2.0 - 1.0;
    vec3 ray = normalize(u_cam * vec3(uv.x * (u_res.x / u_res.y) * u_tan, uv.y * u_tan, -1.0));
    float n1 = fbm(ray * 2.2 + vec3(0.0, 0.0, u_time * 0.01));
    float n2 = fbm(ray * 3.5 + 7.3);
    vec3 neb = mix(vec3(0.010, 0.030, 0.070), vec3(0.060, 0.020, 0.070), n2) * smoothstep(0.38, 0.95, n1);
    vec3 col = vec3(0.0008, 0.0012, 0.0030) + neb * 0.28;
    col += vec3(0.0008, 0.002, 0.004) * smoothstep(0.2, -0.8, ray.y);          // faint horizon haze
    float vig = 1.0 - 0.55 * dot(uv * 0.7, uv * 0.7);
    f_color = vec4(col * vig * u_fade, 1.0);
}
"""

# --------------------------------------------------------------------------- bloom
DOWN_FS = """#version 330
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_threshold;
uniform float u_prefilter;
in vec2 v_uv;
out vec4 f_color;
vec3 prefilter(vec3 c) {
    if (u_prefilter < 0.5) return c;
    float br = max(c.r, max(c.g, c.b));
    float knee = 0.5 * u_threshold + 1e-4;
    float soft = clamp(br - u_threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float w = max(soft, br - u_threshold) / max(br, 1e-4);
    return min(c * w, vec3(30.0));
}
void main() {
    vec3 c = prefilter(texture(u_src, v_uv + vec2(-1.0, -1.0) * u_texel).rgb)
           + prefilter(texture(u_src, v_uv + vec2( 1.0, -1.0) * u_texel).rgb)
           + prefilter(texture(u_src, v_uv + vec2(-1.0,  1.0) * u_texel).rgb)
           + prefilter(texture(u_src, v_uv + vec2( 1.0,  1.0) * u_texel).rgb);
    f_color = vec4(c * 0.25, 1.0);
}
"""

UP_FS = """#version 330
uniform sampler2D u_src;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 c = vec3(0.0);
    c += texture(u_src, v_uv + vec2(-1.0, -1.0) * u_texel).rgb * 1.0;
    c += texture(u_src, v_uv + vec2( 0.0, -1.0) * u_texel).rgb * 2.0;
    c += texture(u_src, v_uv + vec2( 1.0, -1.0) * u_texel).rgb * 1.0;
    c += texture(u_src, v_uv + vec2(-1.0,  0.0) * u_texel).rgb * 2.0;
    c += texture(u_src, v_uv).rgb * 4.0;
    c += texture(u_src, v_uv + vec2( 1.0,  0.0) * u_texel).rgb * 2.0;
    c += texture(u_src, v_uv + vec2(-1.0,  1.0) * u_texel).rgb * 1.0;
    c += texture(u_src, v_uv + vec2( 0.0,  1.0) * u_texel).rgb * 2.0;
    c += texture(u_src, v_uv + vec2( 1.0,  1.0) * u_texel).rgb * 1.0;
    f_color = vec4(c / 16.0, 1.0);
}
"""

COMPOSITE_FS = """#version 330
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform vec2 u_res;
uniform float u_bloom_strength;
uniform float u_aberration;
uniform float u_grain;
uniform float u_time;
uniform float u_fade;
in vec2 v_uv;
out vec4 f_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 shoulder(vec3 x) {                       // keeps colours faithful, rolls off only highlights
    vec3 over = max(x - 0.8, 0.0);
    return min(x, vec3(0.8)) + 0.2 * tanh(over / 0.2);
}
void main() {
    vec2 uv = v_uv;
    vec2 d = uv - 0.5;
    float ca = u_aberration * dot(d, d);
    vec3 c = vec3(texture(u_scene, uv + d * ca).r, texture(u_scene, uv).g, texture(u_scene, uv - d * ca).b);
    c += texture(u_bloom, uv).rgb * u_bloom_strength;
    c = shoulder(c);
    c = pow(c, vec3(1.0 / 2.2));
    c *= 1.0 - 0.55 * dot(d, d) * 1.6;
    c += (hash(uv * u_res + fract(u_time) * 100.0) - 0.5) * u_grain;
    f_color = vec4(max(c, 0.0) * u_fade, 1.0);
}
"""
