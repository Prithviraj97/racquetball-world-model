"""Add a renderable ball-center boundary to the supplied axis-aligned Blender court.

Run in Blender's Text Editor after opening the court scene. The object is
added in memory. Set DISPLAY_RADIUS_M to BALL_RADIUS_M for a true-scale view.
"""

import bpy
from mathutils import Vector

BALL_RADIUS_M = 0.0286
DISPLAY_RADIUS_M = 0.16


def surface_bounds(prefix):
    matches = [o for o in bpy.context.scene.objects
               if o.type == "MESH" and o.name.lower().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {prefix} mesh, found {len(matches)}")
    obj = matches[0]
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return [(min(c[i] for c in corners), max(c[i] for c in corners))
            for i in range(3)]


def add_boundary():
    floor = surface_bounds("floor")
    ceiling = surface_bounds("ceiling")
    bounds = [floor[0], floor[1], (floor[2][1], ceiling[2][0])]
    scale = bpy.context.scene.unit_settings.scale_length
    inset = DISPLAY_RADIUS_M / scale
    if any(high - low <= 2 * inset for low, high in bounds):
        raise ValueError("Check floor and ceiling playing faces and scene units")

    name = "Figure 1 - ball-center boundary"
    if bpy.context.scene.objects.get(name):
        raise ValueError(f"{name} already exists in this scene")
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.012 / scale
    curve.bevel_resolution = 2
    for axis in range(3):
        for start in range(8):
            if start & (1 << axis):
                continue
            segment = curve.splines.new("POLY")
            segment.points.add(1)
            for point, corner in zip(segment.points, (start, start | (1 << axis))):
                xyz = [hi - inset if corner & (1 << i) else lo + inset
                       for i, (lo, hi) in enumerate(bounds)]
                point.co = (*xyz, 1)
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (0.01, 0.31, 0.30, 1)
    curve.materials.append(mat)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    obj["physical_radius_m"] = BALL_RADIUS_M
    obj["display_inset_m"] = DISPLAY_RADIUS_M


add_boundary()
