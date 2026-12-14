"""Render an illustrative camera cut from a read-only window. No policy or simulator imports."""

import argparse
import hashlib
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path

import cairo
import moderngl as gl
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NORMAL = (0.86, 0.88, 0.9)
METAL = (0.49, 0.54, 0.6)
CARBON = (0.105, 0.125, 0.15)
FOIL = (0.86, 0.55, 0.19)
SUN = np.array([0.61, -0.51, 0.66])
SUN /= np.linalg.norm(SUN)


def texture(ctx, folder, asset, checksum):
    path = folder / asset
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = "https://www.solarsystemscope.com/textures/"
        request = urllib.request.Request(
            url + "download/" + asset, headers={"Referer": url}
        )
        with urllib.request.urlopen(request, timeout=30) as data:
            raw = data.read()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Unexpected texture data at " + request.full_url)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Texture hash mismatch for " + str(path))
    with Image.open(path) as im:
        tex = ctx.texture(im.size, 3, im.tobytes(), alignment=1)
    tex.build_mipmaps()
    return tex


def unit(v):
    return v / np.linalg.norm(v)


def spacecraft():
    """Original box, foil blanket, cell wings, radiator fins, truss and optical heads."""
    vertices = []

    def box(p, size, color, rotation=None):
        if rotation is None:
            rotation = np.eye(3)
        for i in range(3):
            n, x, y = np.roll(np.eye(3), -i, axis=0)
            for s in [-1, 1]:
                for a, b in [(0, 0), (1, 0), (1, 1), (1, 1), (0, 1), (0, 0)]:
                    offset = (s * n + (2 * a - 1) * x + (2 * b - 1) * y) * size / 2
                    vertices.append(
                        [*(p + rotation @ offset), *(rotation @ (s * n)), *color, a, b]
                    )

    def bar(start, end, width, color):
        delta = np.subtract(end, start)
        u = unit(delta)
        v = unit(np.cross(u, [0, 0, 1] if abs(u[2]) < 0.95 else [1, 0, 0]))
        box(
            np.add(start, end) / 2,
            (np.linalg.norm(delta), width, width),
            color,
            np.column_stack((u, v, np.cross(u, v))),
        )

    def ring(x, y, z, radius, height, color):
        for j in range(24):
            a = math.tau * j / 24
            c, s = math.cos(a), math.sin(a)
            box(
                (x + c * radius, y + s * radius, z),
                (0.036, 0.27 * radius, height),
                color,
                np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
            )

    box((0, 0, 0), (3.6, 2.9, 2.1), CARBON)
    for side in [-1, 1]:
        for j in range(8):
            x = (j - 3.5) * 0.44
            box((x, side * 1.46, 0), (0.395, 0.06, 1.92), NORMAL if j % 3 else METAL)
            for z in [-0.76, 0.76]:
                box((x, side * 1.502, z), (0.21, 0.034, 0.065), CARBON)
        for z in [-1, 1]:
            box((0, side * 1.495, z), (3.65, 0.095, 0.095), FOIL)
        for j in range(3):
            box((side * 1.816, (j - 1) * 0.94, 0), (0.075, 0.89, 1.97), FOIL)
        box((side * 2.5, 0, 0), (1.35, 0.41, 0.42), METAL)
        for x in (1.92, 2.38, 2.65):
            box((side * x, 0, 0), (0.19, 0.52, 0.52), CARBON)
        for j in range(4):
            x = side * (4.36 + 2.9 * j)
            box((x, 0, 0), (2.83, 5.65, 0.084), METAL)
            for y in [-1.39, 1.39]:
                box((x, y, 0.055), (2.73, 2.69, 0.04), (-1, 0, 0))
                box((x, y, -0.065), (2.72, 2.7, 0.045), CARBON)
            for y in [-2.81, 0, 2.81]:
                box((x, y, 0.08), (2.87, 0.045, 0.06), NORMAL)
            for y in [-2.0, 2.0]:
                bar((x - 1.38, 0, -0.23), (x + 1.38, y, -0.11), 0.052, METAL)
        box((side * 8.51, 0, -0.19), (11.5, 0.17, 0.19), METAL)
        for y in [-1.0, 1.0]:
            bar((side * 1.74, y, -0.7), (side * 3.28, 0, -0.2), 0.083, NORMAL)
    for j in range(9):
        box(((j - 4) * 0.38, 0, 1.08), (0.33, 2.86, 0.072), NORMAL)
    for x, y in [(-1, -0.6), (0.91, 0.54)]:
        box((x, y, 1.22), (0.89, 0.89, 0.23), CARBON)
        ring(x, y, 1.44, 0.35, 0.3, METAL)
        box((x, y, 1.58), (0.48, 0.48, 0.19), FOIL)
        ring(x, y, 1.76, 0.27, 0.38, NORMAL)
        ring(x, y, 1.93, 0.23, 0.06, CARBON)
        ring(x, y, 1.91, 0.18, 0.06, (0.09, 0.34, 0.52))
    for s in [-1, 1]:
        box((0, s * 1.92, 0), (3.2, 0.82, 0.19), METAL)
        for j in range(19):
            box(((j - 9) * 0.167, s * 2.04, 0.07), (0.107, 1.05, 0.39), NORMAL)
        box((s * 1.55, 0.82, 1.78), (0.049, 0.049, 1.4), NORMAL)
        box((s * 1.55, 0.82, 2.49), (0.082, 0.082, 0.10), FOIL)
    return np.array(vertices, dtype="f4")


FULL = """
#version 330
out vec2 ndc;
void main(){
    ndc=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;
    gl_Position=vec4(ndc,1.,1.);
}
"""
HULL = """
#version 330
in vec3 pos, norm, paint;
in vec2 coord;
out vec3 point,normal,tint;
out vec2 uv;
uniform vec3 cam, forward, right, up;
uniform float tanHalf, aspect;
void main(){
    vec3 r=pos-cam;
    float w=dot(r,forward);
    gl_Position=vec4(dot(r,right)/(tanHalf*aspect),dot(r,up)/tanHalf,w*1.001-1.,w);
    point=pos; normal=norm; tint=paint; uv=coord;
}
"""


def pose(trace, t):
    # Segments in a frame co-rotating with E. Near-shot camera offsets are in metres.
    r = trace["radius_km"]
    bodies = {
        key: r * np.array([math.sin(d / r), 0, math.cos(d / r)])
        for key, d in trace["along_track_km"].items()
    }
    i = max(i for i, row in enumerate(trace["shots"]) if row[0] <= t)
    start, kind, target, a, b, fov = trace["shots"][i]
    stop = trace["shots"][i + 1][0] if i + 1 < len(trace["shots"]) else 60
    u = (t - start) / (stop - start)
    v = 0.25 * u + 0.75 * u * u * (3 - 2 * u)
    cam = np.array(a) * (1 - v) + np.array(b) * v
    cam[1] *= 1 + 0.12 * math.sin(u * math.pi)
    forward = unit(-cam)
    right = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(right, forward)
    aim = 0 if kind == "wide" else (0.055 if kind == "detail" else 0.035)
    forward = unit(forward - aim * up)
    up = np.cross(right, forward)
    eye = bodies[target] + cam * (1 if kind == "wide" else 0.001)
    # Read the common phase, orientation and rotation for texture coordinates only.
    lat = math.radians(trace["latitude_at_apex_deg"])
    lon = math.radians(trace["initial_longitude_deg"]) - t * 7.292115e-5
    phase = math.tau * t / trace["period_s"]
    apex = np.array(
        [math.cos(lon) * math.cos(lat), math.sin(lon) * math.cos(lat), math.sin(lat)]
    )
    east = np.array([-math.sin(lon), math.cos(lon), 0])
    world = np.column_stack(
        (
            east * math.cos(phase) - apex * math.sin(phase),
            np.cross(apex, east),
            apex * math.cos(phase) + east * math.sin(phase),
        )
    )
    values = {
        "eye": eye,
        "cam": cam,
        "forward": forward,
        "right": right,
        "up": up,
        "sun": SUN,
        "tanHalf": math.tan(math.radians(fov) * 0.5),
        "world": world,
    }
    return kind, bodies, values


def scene(ctx, folder):
    earth = ctx.program(
        vertex_shader=FULL, fragment_shader=(HERE / "earth.frag").read_text()
    )
    ship = ctx.program(
        vertex_shader=HULL, fragment_shader=(HERE / "ship.frag").read_text()
    )
    sky = ctx.vertex_array(earth, [])
    body = ctx.vertex_array(
        ship,
        [(ctx.buffer(spacecraft()), "3f 3f 3f 2f", "pos", "norm", "paint", "coord")],
    )
    land = texture(
        ctx,
        folder,
        "8k_earth_daymap.jpg",
        "88ab060b6e7d241cfc590c69f528fab2b3247b738d40124cb590999a6fe44abc",
    )
    clouds = texture(
        ctx,
        folder,
        "8k_earth_clouds.jpg",
        "c792eca228989d36ebb45d3ea6ff1198be5e21a25d70d2fbcb2124ffd14ba7f5",
    )
    earth["land"] = 0
    earth["clouds"] = 1

    def draw(kind, values):
        for p in [earth, ship]:
            for k, v in values.items():
                if k in p:
                    p[k].value = (
                        tuple(v.T.flatten()) if isinstance(v, np.ndarray) else v
                    )
        land.use(0)
        clouds.use(1)
        ctx.disable(gl.DEPTH_TEST)
        sky.render(vertices=3)
        if kind != "wide":
            ctx.enable(gl.DEPTH_TEST)
            body.render()

    return draw


GOLD = (1, 0.75, 0.39)
MINT = (0.39, 0.96, 0.86)
WHITE = (0.96, 0.98, 1)
RED = (1, 0.42, 0.28)


def annotate(rgba, size, trace, t, kind, bodies, v):
    w, h = size
    # Cairo's native BGRA channel order is swapped in the ink function.
    surface = cairo.ImageSurface.create_for_data(rgba, cairo.FORMAT_RGB24, w, h)
    c = cairo.Context(surface)
    c.translate(0, h)
    c.scale(w / 1600, -h / 800)

    def ink(color, alpha=1):
        c.set_source_rgba(*color[::-1], alpha)

    def label(x, y, string, font_size, color=WHITE, bold=False, mono=False):
        c.select_font_face(
            "monospace" if mono else "Liberation Sans", 0, 1 if bold else 0
        )
        c.set_font_size(font_size)
        ink(color)
        c.move_to(x, y)
        c.show_text(string)

    def line(a, b, color, width=2, opacity=1):
        c.new_path()
        ink(color, opacity)
        c.set_line_width(width)
        c.move_to(*a)
        c.line_to(*b)
        c.stroke()

    dark = cairo.LinearGradient(0, 0, 0, 800)
    for y, opacity in [(0, 0.75), (0.19, 0), (0.51, 0), (0.77, 0.75), (1, 0.97)]:
        dark.add_color_stop_rgba(y, 0.055, 0.024, 0.012, opacity)
    c.set_source(dark)
    c.paint()
    if kind == "wide":

        def screen(p):
            d = p - v["eye"]
            factor = 400 / (np.dot(d, v["forward"]) * v["tanHalf"])
            return np.array(
                [
                    800 + factor * np.dot(d, v["right"]),
                    400 - factor * np.dot(d, v["up"]),
                ]
            )

        xy = {name: screen(pos) for name, pos in bodies.items()}
        for start, end, src, dst, mode in trace["links"]:
            if not start <= t < end:
                continue
            u = (t - start) / (end - start)
            a, b = xy[src], xy[dst]
            col = {"lost": RED, "confirm": MINT, "offer": MINT}.get(mode, GOLD)
            point = a + (b - a) * (u if mode != "lost" else min(0.53, u))
            shadow = (0.01, 0.02, 0.04)
            line(a, b, shadow, 8, 0.7)
            if mode == "lost":
                c.set_dash([7, 8])
            line(a, b, col, 3, 0.58)
            c.set_dash([])
            line(a, point, col, 4.2)
            if mode == "lost" and u > 0.53:
                for j in [-1, 1]:
                    line(point - [10, 10 * j], point + [10, 10 * j], shadow, 7)
                    line(point - [10, 10 * j], point + [10, 10 * j], col, 4)
            else:
                for radius, alpha in [(23, 0.16), (13, 0.42), (6, 1)]:
                    ink(col, alpha)
                    c.arc(*point, radius, 0, math.tau)
                    c.fill()
            # A message badge identifies the direction even in a still.
            tag = {
                "send": "INPUT",
                "lost": "RECEIPT",
                "offer": "OFFER",
                "query": "QUERY",
                "confirm": "STATUS",
            }[mode]
            x, y = (a + b) / 2
            ink(shadow, 0.87)
            c.rectangle(x - 91, y - 78, 182, 37)
            c.fill()
            label(x - 76, y - 53, f"{src} > {dst}   {tag}", 17, col, mono=True)
        for name, (x, y) in xy.items():
            c.new_path()
            ink((0.02, 0.046, 0.08), 0.91)
            c.arc(x, y, 18, 0, math.tau)
            c.fill_preserve()
            c.set_line_width(1.6)
            ink(WHITE)
            c.stroke()
            label(x - 6, y + 7, name, 20, WHITE, True)
        label(70, 92, "LINK SYMBOLS   /   TIMING SCHEMATIC", 14, MINT, mono=True)
    label(
        70,
        57,
        "42    /    ORBITAL COMPUTE     +     ILLUSTRATIVE REPLAY",
        17,
        WHITE,
        mono=True,
    )
    label(1372, 57, f"T+00:{int(t):02}.{int(t * 10) % 10}", 20, WHITE, mono=True)
    start, chapter, title, sub = next(
        row for row in reversed(trace["cues"]) if row[0] <= t
    )
    col = RED if start == 19 else MINT if start >= 40 else GOLD
    label(70, 613, chapter, 19, col, mono=True)
    label(68, 672, title, 53, WHITE, True)
    label(70, 714, sub, 24)
    if t >= 54:
        label(
            1065, 746, "Earth imagery  /  Solar System Scope  /  CC BY 4.0", 15, WHITE
        )
    line((70, 761), (1530, 761), WHITE, 2, 0.35)
    line((70, 761), (70 + 1460 * t / 60, 761), col, 3)
    for cue in trace["cues"]:
        x = 70 + 1460 * cue[0] / 60
        line((x, 756), (x, 766), WHITE, 1.5)
    surface.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--window", type=Path, default=HERE / "window.json")
    parser.add_argument(
        "--textures", type=Path, default=Path.home() / ".cache" / "orbital-replay"
    )
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=60)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--samples", type=int, choices=[0, 2, 4], default=4)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if (
        not 0 <= args.start < args.end <= 60
        or args.width < 320
        or args.width % 4
        or args.fps < 1
    ):
        parser.error(
            "choose a window in [0, 60], a width divisible by four and a positive frame rate"
        )
    trace = json.loads(args.window.read_text())
    size = (args.width, args.width // 2)
    tic = time.monotonic()
    ctx = gl.create_standalone_context(backend="egl", device_index=args.device)
    print("Renderer", ctx.info["GL_RENDERER"], flush=True)
    frame = ctx.simple_framebuffer(size)
    closeup = (
        ctx.simple_framebuffer(size, samples=args.samples) if args.samples else frame
    )
    draw = scene(ctx, args.textures)
    pixels = bytearray(size[0] * size[1] * 4)
    ffmpeg = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(args.fps),
        "-i",
        "pipe:0",
        "-vf",
        "vflip",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-threads",
        "8",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Earth day and cloud textures by Solar System Scope (CC BY 4.0), projected and shaded. https://www.solarsystemscope.com/textures/ https://creativecommons.org/licenses/by/4.0/",
        str(args.output),
    ]
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as proc:
        for i in range(max(1, round((args.end - args.start) * args.fps))):
            t = args.start + i / args.fps
            kind, bodies, v = pose(trace, t)
            v["aspect"] = 2.0
            target = frame if kind == "wide" else closeup
            target.use()
            target.clear()
            draw(kind, v)
            if target is not frame:
                ctx.copy_framebuffer(frame, target)
            frame.read_into(pixels, components=4, alignment=1)
            annotate(pixels, size, trace, t, kind, bodies, v)
            proc.stdin.write(pixels)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder failed")
    print("Wall seconds", round(time.monotonic() - tic, 2))


if __name__ == "__main__":
    main()
