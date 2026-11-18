"""Render a racquetball court seen by a ZED 2i into the rwm dataset layout.

Run with Blender's own Python (headless), never from the rwm conda env:

    blender -b -P sim/blender/render_court.py -- --blend racquetball_court.blend --shots sim_out/shots.json --out sim_out/data

Camera intrinsics, camera pose and the expected court size come from configs/court_physics.json
(the same file the MuJoCo and rwm scripts read); command-line options override it.

Court frame (must match rwm): origin at the front-wall / left-wall / floor corner,
x to the right when facing the back wall, y toward the back wall, z up, meters.
With --blend, the court in that file is used: it is translated (in memory only, the file is
not modified) so the floor's front-left corner is the origin, and the court size is measured
from the floor and ceiling objects and written to meta.json. Its ball object is reused.

Output (one folder per shot, plus a static calibration frame):
    <out>/calib/   meta.json, left/0000.png, right/0000.png, depth/0000.npz, landmarks.csv,
                   gt/landmark_pixels.csv  (Blender's own projection, for the round-trip check)
    <out>/<shot>/  meta.json, left/NNNN.png, depth/NNNN.npz, gt/ball.csv, gt/events.csv
Depth is planar camera-Z of the LEFT camera in meters (ZED "DEPTH" convention), float32, npz.
"""

import argparse
import csv
import json
import math
import os
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W, L, H = 6.096, 12.192, 6.096  # regulation; replaced by measured values when --blend is used
BASELINE = 0.12          # ZED 2i stereo baseline, m (Stereolabs spec)
# Default intrinsics: approximate ZED 2i (2.1 mm lens) HD720 values, NOT a calibration.
# Replace with the fx/fy/cx/cy from your camera's SN<serial>.conf ([LEFT_CAM_HD] section).
DEFAULT_FX = 527.0

def landmarks():
    """Same ids/positions as rwm.geometry.synthetic.nominal_landmarks, for the current W, L, H."""
    return {
    "N01": (0, 0, 0), "N02": (W, 0, 0), "N03": (0, 0, H), "N04": (W, 0, H),
    "N05": (0, L, 0), "N06": (W, L, 0), "N07": (0, 6.096, 0), "N08": (W, 6.096, 0),
    "N09": (0, 4.572, 0), "N10": (W, 4.572, 0), "N11": (0, 7.620, 0), "N12": (W, 7.620, 0),
    "T01": (1.524, 0, 1.524), "T02": (4.572, 0, 1.524), "T03": (1.524, 0, 3.048),
    "T04": (4.572, 0, 3.048), "T05": (1.524, 0, 4.572), "T06": (4.572, 0, 4.572),
    "T07": (1.524, 3.048, 0), "T08": (4.572, 3.048, 0), "T09": (1.524, 9.144, 0),
    "T10": (4.572, 9.144, 0), "T11": (0, 3.048, 1.524), "T12": (0, 9.144, 3.048),
    "T13": (W, 3.048, 3.048), "T14": (W, 9.144, 1.524)}


LANDMARKS = landmarks()


# ----------------------------------------------------------------------------- args
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", help="trajectory JSON from scripts/make_sim_shots.py")
    ap.add_argument("--only", nargs="*", help="render only these shot names")
    ap.add_argument("--blend", help="court .blend to use instead of the built-in regulation court")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "court_physics.json"),
                    help="shared court/camera config (default: the repo's configs/court_physics.json)")
    ap.add_argument("--camera-config", help="JSON with image_size, left fx/fy/cx/cy and stereo T_mm "
                    "(e.g. sim/blender/cameras/zed2i_hd720_paper.json); overrides --res/--fx/--cx/--cy")
    ap.add_argument("--fx", type=float, default=DEFAULT_FX)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--cam-pos", type=float, nargs=3, default=None, help="default: back wall, centered, 3.5 m up")
    ap.add_argument("--cam-target", type=float, nargs=3, default=None, help="default: front wall center, 1.5 m up")
    ap.add_argument("--engine", default="CYCLES", help="CYCLES (CPU or GPU) or EEVEE")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--exposure", type=float, default=-3.0, help="exposure in stops (Standard view transform)")
    ap.add_argument("--gpu", action="store_true", help="Cycles on GPU (CUDA/OptiX/HIP if available)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--ball-crop", type=int, default=0,
                    help="render ball frames only in a box of this half-size (px) around the ball; "
                         "the rest stays black (RGB) / NaN (depth). Large speed-up on CPU")
    ap.add_argument("--motion-blur", type=float, default=0.0, help="shutter as a fraction of the frame time")
    ap.add_argument("--save-blend", action="store_true", help="also save the built scene as scene.blend")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- materials
def material(name, color, rough=0.6, noise=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if noise > 0:  # mild texture so the walls are not blank (stereo matching needs texture)
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 40.0
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = noise
        mix.inputs[6].default_value = (*color, 1.0)
        mix.inputs[7].default_value = tuple(0.8 * c for c in color) + (1.0,)
        nt.links.new(tex.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return m


def box(name, lo, hi, mat):
    lo, hi = Vector(lo), Vector(hi)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lo + hi) / 2)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = hi - lo
    bpy.ops.object.transform_apply(scale=True)
    ob.data.materials.append(mat)
    return ob


# ----------------------------------------------------------------------------- scene
def build_court():
    """Regulation court (USA Racquetball rule 2): 20 x 40 x 20 ft, red 1.5 in lines."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    t = 0.2  # wall thickness outside the playing volume
    wall = material("wall", (0.85, 0.85, 0.83), 0.5, noise=0.3)
    floor = material("floor", (0.72, 0.55, 0.36), 0.4, noise=0.4)
    box("floor", (-t, -t, -t), (W + t, L + t, 0), floor)
    box("ceiling", (-t, -t, H), (W + t, L + t, H + t), wall)
    box("front_wall", (-t, -t, 0), (W + t, 0, H), wall)
    box("back_wall", (-t, L, 0), (W + t, L + t, H), wall)
    box("left_wall", (-t, 0, 0), (0, L, H), wall)
    box("right_wall", (W, 0, 0), (W + t, L, H), wall)
    red = material("line_red", (0.7, 0.05, 0.05), 0.5)
    lw, eps = 0.0381, 0.001
    for y in (4.572, 6.096):  # service line, short line
        box(f"line_{y}", (0, y - lw / 2, 0), (W, y + lw / 2, eps), red)
    for x in (0.457, W - 0.457):  # doubles box lines, 18 in from the side walls
        box(f"box_{x:.3f}", (x - lw / 2, 4.572, 0), (x + lw / 2, 6.096, eps), red)
    for k in range(10):  # receiving line (dashed) at 25 ft
        x0 = k * W / 10 + 0.05
        box(f"recv_{k}", (x0, 7.620 - lw / 2, 0), (x0 + 0.15, 7.620 + lw / 2, eps), red)
    for (x, y, z) in [(W / 2 - 1.0, 3.0, H - 0.01), (W / 2 + 1.0, 3.0, H - 0.01),
                      (W / 2 - 1.0, 9.0, H - 0.01), (W / 2 + 1.0, 9.0, H - 0.01)]:
        bpy.ops.object.light_add(type="AREA", location=(x, y, z))
        li = bpy.context.active_object
        li.data.energy = 900.0
        li.data.size = 1.5
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3


def _bounds(obs):
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for ob in obs:
        for c in ob.bound_box:
            p = ob.matrix_world @ Vector(c)
            lo, hi = Vector(map(min, lo, p)), Vector(map(max, hi, p))
    return lo, hi


def align_open_court():
    """Translate the opened scene into the rwm court frame and measure the court size."""
    global W, L, H, LANDMARKS
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    floor = [o for o in meshes if "floor" in o.name.lower()]
    ceil = [o for o in meshes if "ceiling" in o.name.lower()]
    if not floor or not ceil:
        raise SystemExit("[court] need mesh objects with 'floor' and 'ceiling' in their names")
    flo, fhi = _bounds(floor)
    clo, _ = _bounds(ceil)
    shift = Vector((-flo.x, -flo.y, -fhi.z))
    for ob in bpy.context.scene.objects:
        if ob.parent is None:
            ob.location += shift
    bpy.context.view_layer.update()
    W, L, H = fhi.x - flo.x, fhi.y - flo.y, clo.z - fhi.z
    LANDMARKS = landmarks()
    print(f"[court] shifted by {tuple(round(v, 4) for v in shift)}; measured W x L x H = "
          f"{W:.4f} x {L:.4f} x {H:.4f} m (regulation 6.096 x 12.192 x 6.096)")


def check_court():
    """Fail loudly if the scene's court is not the regulation box in the rwm frame."""
    lo, hi = _bounds([o for o in bpy.context.scene.objects
                      if o.type == "MESH" and not o.name.startswith(("ball", "tape_"))])
    print(f"[court] mesh bounds lo={tuple(round(v, 3) for v in lo)} hi={tuple(round(v, 3) for v in hi)}")
    # walls may have thickness outside the playing volume, so test that the interior box fits
    ok = all(lo[i] <= 0.01 for i in range(3)) and hi[0] >= W - 0.01 and hi[1] >= L - 0.01 and hi[2] >= H - 0.01
    big = (hi - lo).length > 2 * Vector((W, L, H)).length
    if not ok or big:
        raise SystemExit("[court] scene does not span [0,W]x[0,L]x[0,H] in meters with origin at the "
                         "front-left floor corner; fix the court transform/units first.")


def add_tape_crosses():
    """Magenta tape crosses (two 30 x 5 cm strips) at the T landmarks, flush with the surface."""
    mag = material("tape_magenta", (0.9, 0.0, 0.8), 0.6)
    a, b, d = 0.15, 0.025, 0.0015
    e = 0.0005
    for lid, (x, y, z) in LANDMARKS.items():
        if not lid.startswith("T"):
            continue
        if y == 0:      # front wall: strips in x and z, slightly in front of y=0
            pairs = [((x - a, d, z - b), (x + a, 2 * d, z + b)), ((x - b, d, z - a), (x + b, 2 * d + e, z + a))]
        elif z == 0:    # floor
            pairs = [((x - a, y - b, d), (x + a, y + b, 2 * d)), ((x - b, y - a, d), (x + b, y + a, 2 * d + e))]
        elif x == 0:    # left wall
            pairs = [((d, y - a, z - b), (2 * d, y + a, z + b)), ((d, y - b, z - a), (2 * d + e, y + b, z + a))]
        else:           # right wall
            pairs = [((W - 2 * d, y - a, z - b), (W - d, y + a, z + b)),
                     ((W - 2 * d - e, y - b, z - a), (W - d, y + b, z + a))]
        for k, (lo, hi) in enumerate(pairs):
            box(f"tape_{lid}_{k}", lo, hi, mag)


def add_ball(radius):
    """Reuse the scene's ball (scaled to `radius`) if there is one, otherwise make one."""
    found = [o for o in bpy.context.scene.objects if o.type == "MESH" and "ball" in o.name.lower()]
    if found:
        ball = found[0]
        r_now = max(ball.dimensions) / 2
        ball.scale = ball.scale * (radius / r_now)
        print(f"[ball] reusing '{ball.name}', radius {r_now:.4f} -> {radius:.4f} m")
        # the trajectory comes from the rwm solver: drop the file's own animation and rigid-body sim
        ball.animation_data_clear()
        if bpy.context.scene.rigidbody_world is not None:
            bpy.context.scene.rigidbody_world.enabled = False
        ball.name = "ball"
        return ball
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=32, ring_count=16, location=(W / 2, L / 2, 1))
    ball = bpy.context.active_object
    ball.name = "ball"
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(material("ball_blue", (0.02, 0.12, 0.85), 0.35))
    return ball


# ----------------------------------------------------------------------------- ZED 2i rig
def look_at_R_wc(pos, target):
    """OpenCV camera->world rotation (x right, y down, z forward), world up = +z."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    y = -(up - up.dot(z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def add_camera(name, R_wc, t_wc, fx, fy, cx, cy, w, h):
    """Blender camera matching an OpenCV pinhole (pixel centers at integer coordinates)."""
    cam = bpy.data.cameras.new(name)
    ob = bpy.data.objects.new(name, cam)
    bpy.context.scene.collection.objects.link(ob)
    R_blender = R_wc @ np.diag([1.0, -1.0, -1.0])  # Blender camera looks down -z with +y up
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R_blender, t_wc
    ob.matrix_world = Matrix(M.tolist())
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.lens = fx * cam.sensor_width / w
    cam.clip_start, cam.clip_end = 0.05, 100.0
    # principal point: Blender shift is in units of the larger image side, image center is at
    # continuous coordinate w/2, which is OpenCV pixel (w-1)/2
    cam.shift_x = -(cx - (w - 1) / 2) / max(w, h)
    cam.shift_y = (cy - (h - 1) / 2) / max(w, h)
    return ob


def blender_pixels(cam_ob, pts, w, h):
    """Blender's own projection (independent of rwm), returned in OpenCV pixel coordinates."""
    scene = bpy.context.scene
    out = []
    for p in pts:
        c = world_to_camera_view(scene, cam_ob, Vector(p))
        out.append((c.x * w - 0.5, (1.0 - c.y) * h - 0.5, c.z))
    return out


# ----------------------------------------------------------------------------- rendering
def setup_render(a, w, h):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = a.exposure
    if a.engine.upper() == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = a.samples
        sc.cycles.use_denoising = False
        sc.cycles.device = "GPU" if a.gpu else "CPU"
        # a closed white box with many bounces over-brightens and is slow; keep light paths short
        sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 4, 2, 1
    else:
        names = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
        sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in names else "BLENDER_EEVEE"
    sc.render.use_motion_blur = a.motion_blur > 0
    if a.motion_blur > 0:
        sc.render.motion_blur_shutter = a.motion_blur


def depth_material():
    """Emission = planar view depth (camera Z) in meters; rendered as a float EXR."""
    m = bpy.data.materials.new("depth_override")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    cd = nt.nodes.new("ShaderNodeCameraData")
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cd.outputs["View Z Depth"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def render_rgb(path):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def render_depth(path_npz, depth_mat, a):
    """Second pass with a material override: 1 sample at the pixel center, no light transport."""
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    saved = (sc.render.engine, vl.material_override, sc.view_settings.view_transform, sc.render.use_motion_blur)
    sc.render.use_motion_blur = False  # depth = scene at the frame time, not blurred
    sc.render.engine = "CYCLES"
    s_samples, s_filter, s_dev = sc.cycles.samples, sc.cycles.filter_width, sc.cycles.device
    sc.cycles.samples, sc.cycles.filter_width = 1, 0.01
    sc.cycles.device = "GPU" if a.gpu else "CPU"
    vl.material_override = depth_mat
    sc.view_settings.view_transform = "Raw" if "Raw" in [
        t.identifier for t in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
    lights = [o for o in sc.objects if o.type == "LIGHT"]
    for li in lights:
        li.hide_render = True
    exr = path_npz[:-4] + ".exr"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = exr
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(exr)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], -1)[::-1, :, 0]
    bpy.data.images.remove(img)
    os.remove(exr)
    px = np.where(px > 0, px, np.nan)  # background (no hit) -> NaN
    np.savez_compressed(path_npz, depth=px.astype(np.float32))
    for li in lights:
        li.hide_render = False
    sc.render.engine, vl.material_override, sc.view_settings.view_transform, sc.render.use_motion_blur = saved
    sc.cycles.samples, sc.cycles.filter_width, sc.cycles.device = s_samples, s_filter, s_dev


def write_meta(folder, a, w, h, intr, poses, extra):
    meta = {"source": "blender", "blender_version": bpy.app.version_string,
            "image_size": [w, h], "fps": extra.pop("fps", None),
            "intrinsics_left": intr, "intrinsics_right": intr, "baseline_m": BASELINE,
            "intrinsics_note": (f"from {a.camera_config} (rectified model, fy set to fx)" if a.camera_config else
                                "default approximate ZED 2i HD720 values" if a.fx == DEFAULT_FX else "user supplied"),
            "pose_left": poses["left"], "pose_right": poses["right"],
            "pose_convention": "camera->world, OpenCV camera axes (x right, y down, z forward)",
            "depth": "planar camera-Z of the left camera, meters, float32 npz key 'depth', NaN = no hit",
            "court_m": [W, L, H], "court_source": a.blend or "built-in regulation court", "engine": a.engine, "samples": a.samples,
            "motion_blur_shutter": a.motion_blur, "exposure": a.exposure, "ball_crop_px": a.ball_crop}
    meta.update(extra)
    with open(os.path.join(folder, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def mk(*parts):
    p = os.path.join(*parts)
    os.makedirs(p, exist_ok=True)
    return p


def main():
    a = parse_args()
    w, h = (int(v) for v in a.res.lower().split("x"))
    global BASELINE
    shared = json.load(open(a.config)) if a.config and os.path.isfile(a.config) else None
    if shared:
        a.camera_config = a.camera_config or os.path.join(REPO, shared["camera"]["intrinsics_file"])
        a.cam_pos = a.cam_pos or shared["camera"]["position_m"]
        a.cam_target = a.cam_target or shared["camera"]["target_m"]
    if a.camera_config:
        cfg = json.load(open(a.camera_config))
        w, h = cfg["image_size"]
        k = cfg["left"]
        a.fx, a.cx, a.cy = k["fx"], k["cx"], k["cy"]
        BASELINE = float(np.linalg.norm(cfg["stereo"]["T_mm"])) / 1000.0
    fx = a.fx
    fy = fx  # Blender renders square pixels; fy is reported equal to fx so meta matches the render
    cx = a.cx if a.cx is not None else (w - 1) / 2
    cy = a.cy if a.cy is not None else (h - 1) / 2
    shots = json.load(open(a.shots))["shots"] if a.shots else []
    if a.only:
        shots = [s for s in shots if s["name"] in a.only]
    radius = shots[0]["radius"] if shots else 0.0286

    if a.blend:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend), load_ui=False)
        align_open_court()
        if shared and max(abs(m - c) for m, c in zip((W, L, H), shared["court_m"])) > 0.01:
            print(f"[court] WARNING: .blend court {W:.3f} x {L:.3f} x {H:.3f} m differs from "
                  f"configs/court_physics.json {shared['court_m']}; update one of them", flush=True)
    else:
        build_court()
    check_court()
    add_tape_crosses()
    ball = add_ball(radius)
    setup_render(a, w, h)

    cam_pos = a.cam_pos or [W / 2, L - 0.3, 3.5]
    cam_target = a.cam_target or [W / 2, 0.0, 1.5]
    R_wc = look_at_R_wc(cam_pos, cam_target)
    t_left = np.asarray(cam_pos, float)
    t_right = t_left + R_wc[:, 0] * BASELINE  # rectified right view along camera +x
    left = add_camera("zed_left", R_wc, t_left, fx, fy, cx, cy, w, h)
    right = add_camera("zed_right", R_wc, t_right, fx, fy, cx, cy, w, h)
    intr = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    poses = {"left": {"R_wc": R_wc.tolist(), "t_wc": t_left.tolist()},
             "right": {"R_wc": R_wc.tolist(), "t_wc": t_right.tolist()}}
    dmat = depth_material()
    sc = bpy.context.scene
    os.makedirs(a.out, exist_ok=True)
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(a.out, "scene.blend")))

    # --- static calibration frame (ball parked out of view, behind the camera)
    ball.location = Vector((W / 2, L - 0.05, 0.1))
    d = mk(a.out, "calib")
    for cam, side in ((left, "left"), (right, "right")):
        sc.camera = cam
        render_rgb(os.path.join(mk(d, side), "0000.png"))
    sc.camera = left
    render_depth(os.path.join(mk(d, "depth"), "0000.npz"), dmat, a)
    with open(os.path.join(d, "landmarks.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "type", "x_m", "y_m", "z_m", "holdout"])
        for lid, p in LANDMARKS.items():
            wr.writerow([lid, "tape" if lid.startswith("T") else "natural", *p,
                         "1" if lid in ("T02", "T07", "T12", "N10") else ""])
    with open(os.path.join(mk(d, "gt"), "landmark_pixels.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "camera", "u", "v", "depth"])
        for cam, side in ((left, "left"), (right, "right")):
            for lid, (u, v, z) in zip(LANDMARKS, blender_pixels(cam, LANDMARKS.values(), w, h)):
                wr.writerow([lid, side, f"{u:.4f}", f"{v:.4f}", f"{z:.5f}"])
    write_meta(d, a, w, h, intr, poses, {"kind": "calibration"})

    # --- ball sequences (left RGB + left depth every frame)
    for s in shots:
        d = mk(a.out, s["name"])
        frames = s["frames"][: a.max_frames] if a.max_frames else s["frames"]
        sc.render.fps = int(round(s["fps"]))
        with open(os.path.join(mk(d, "gt"), "ball.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame", "t", "x", "y", "z", "vx", "vy", "vz", "u_blender", "v_blender"])
            for fr in frames:
                ball.location = Vector(fr["p"])
                u, v, _ = blender_pixels(left, [fr["p"]], w, h)[0]
                wr.writerow([fr["frame"], f"{fr['t']:.6f}", *[f"{x:.6f}" for x in fr["p"]],
                             *[f"{x:.6f}" for x in fr["v"]], f"{u:.4f}", f"{v:.4f}"])
                if a.motion_blur > 0:  # keyframe (linear) so Cycles can blur along the motion
                    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
                    ball.keyframe_insert("location", frame=fr["frame"])
        with open(os.path.join(d, "gt", "events.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["t", "plane", "x", "y", "z"])
            for ev in s["events"]:
                wr.writerow([f"{ev['t']:.6f}", ev["plane"], *[f"{x:.6f}" for x in ev["p"]]])
        sc.camera = left
        for fr in frames:
            sc.frame_set(fr["frame"])
            ball.location = Vector(fr["p"])
            if a.ball_crop:
                u, v, _ = blender_pixels(left, [fr["p"]], w, h)[0]
                c = a.ball_crop
                sc.render.use_border, sc.render.use_crop_to_border = True, False
                sc.render.border_min_x, sc.render.border_max_x = max((u - c) / w, 0), min((u + c) / w, 1)
                sc.render.border_min_y, sc.render.border_max_y = max(1 - (v + c) / h, 0), min(1 - (v - c) / h, 1)
            render_rgb(os.path.join(mk(d, "left"), f"{fr['frame']:04d}.png"))
            render_depth(os.path.join(mk(d, "depth"), f"{fr['frame']:04d}.npz"), dmat, a)
            print(f"[{s['name']}] frame {fr['frame']}/{len(frames) - 1}", flush=True)
        write_meta(d, a, w, h, intr, poses, {"kind": "ball_sequence", "fps": s["fps"], "shot": s["name"],
                                             "ball_radius_m": s["radius"], "restitution": s["restitution"]})
    print("[done]", a.out)


if __name__ == "__main__":
    main()
