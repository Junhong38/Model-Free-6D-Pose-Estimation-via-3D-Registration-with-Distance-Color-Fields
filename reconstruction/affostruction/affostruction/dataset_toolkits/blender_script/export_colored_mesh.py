"""
Blender script to export colored meshes from .blend files.
Bakes materials to vertex colors and applies normalization.
"""

import argparse
import sys
import os
import bpy
from mathutils import Vector


def init_scene():
    """Delete all objects except meshes and cameras."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in list(bpy.data.objects):
        if obj.type not in ["MESH", "CAMERA"]:
            bpy.data.objects.remove(obj, do_unlink=True)


def unhide_all_objects():
    """Unhide all objects in the scene."""
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)
        obj.hide_viewport = False
        obj.hide_render = False


def convert_to_meshes():
    """Convert all objects to meshes."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if mesh_objects:
        bpy.context.view_layer.objects.active = mesh_objects[0]
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")


def triangulate_meshes():
    """Triangulate all meshes."""
    bpy.ops.object.select_all(action="DESELECT")
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        return

    bpy.context.view_layer.objects.active = mesh_objects[0]
    for obj in mesh_objects:
        obj.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")


def get_material_base_color(mat):
    """Extract base color from a Blender material.

    Args:
        mat: Blender material object

    Returns:
        List of [R, G, B, A] color values (0-1 range) as plain Python floats
    """
    base_color = [0.8, 0.75, 0.7, 1.0]  # Default light beige

    if mat is None:
        return base_color

    if mat.use_nodes:
        # Find Principled BSDF or Diffuse BSDF and extract color
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                base_color_input = node.inputs.get("Base Color")
                if base_color_input:
                    # Check if there's a texture connected
                    if base_color_input.is_linked:
                        # Find the connected node
                        from_node = base_color_input.links[0].from_node

                        # Handle Image Texture node
                        if from_node.type == "TEX_IMAGE" and from_node.image:
                            # Sample the texture - use average color
                            img = from_node.image
                            pixels = list(img.pixels)
                            num_channels = len(pixels) // (img.size[0] * img.size[1])

                            # Calculate average color
                            r_avg = sum(pixels[i] for i in range(0, len(pixels), num_channels)) / (
                                img.size[0] * img.size[1]
                            )
                            g_avg = sum(
                                pixels[i + 1] for i in range(0, len(pixels), num_channels)
                            ) / (img.size[0] * img.size[1])
                            b_avg = sum(
                                pixels[i + 2] for i in range(0, len(pixels), num_channels)
                            ) / (img.size[0] * img.size[1])
                            a_avg = 1.0
                            if num_channels == 4:
                                a_avg = sum(
                                    pixels[i + 3] for i in range(0, len(pixels), num_channels)
                                ) / (img.size[0] * img.size[1])

                            base_color = [r_avg, g_avg, b_avg, a_avg]
                        # Handle Color Ramp or other nodes - use the output socket's value if available
                        elif hasattr(from_node, "outputs") and len(from_node.outputs) > 0:
                            output = from_node.outputs[0]
                            if hasattr(output, "default_value"):
                                val = output.default_value
                                # Check if val is iterable (list, tuple, or bpy_prop_array)
                                try:
                                    if len(val) >= 3:
                                        base_color = (
                                            [float(v) for v in val[:4]]
                                            if len(val) >= 4
                                            else [float(v) for v in val[:3]] + [1.0]
                                        )
                                    else:
                                        # Single value, convert to grayscale
                                        base_color = [
                                            float(val[0]) if len(val) > 0 else float(val),
                                            float(val[0]) if len(val) > 0 else float(val),
                                            float(val[0]) if len(val) > 0 else float(val),
                                            1.0,
                                        ]
                                except (TypeError, IndexError):
                                    # val is a scalar, convert to grayscale
                                    val_float = float(val)
                                    base_color = [val_float, val_float, val_float, 1.0]
                    else:
                        # No texture connected, use default value
                        base_color = [float(c) for c in base_color_input.default_value[:4]]
                return base_color

            elif node.type == "BSDF_DIFFUSE":
                color_input = node.inputs.get("Color")
                if color_input:
                    # Similar handling for diffuse
                    if color_input.is_linked:
                        from_node = color_input.links[0].from_node
                        if from_node.type == "TEX_IMAGE" and from_node.image:
                            img = from_node.image
                            pixels = list(img.pixels)
                            num_channels = len(pixels) // (img.size[0] * img.size[1])

                            r_avg = sum(pixels[i] for i in range(0, len(pixels), num_channels)) / (
                                img.size[0] * img.size[1]
                            )
                            g_avg = sum(
                                pixels[i + 1] for i in range(0, len(pixels), num_channels)
                            ) / (img.size[0] * img.size[1])
                            b_avg = sum(
                                pixels[i + 2] for i in range(0, len(pixels), num_channels)
                            ) / (img.size[0] * img.size[1])
                            a_avg = 1.0
                            if num_channels == 4:
                                a_avg = sum(
                                    pixels[i + 3] for i in range(0, len(pixels), num_channels)
                                ) / (img.size[0] * img.size[1])

                            base_color = [r_avg, g_avg, b_avg, a_avg]
                    else:
                        base_color = [float(c) for c in color_input.default_value[:4]]
                return base_color

        # If no BSDF found, try to find any output material node and trace back
        output_nodes = [n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"]
        if output_nodes:
            output_node = output_nodes[0]
            surface_input = output_node.inputs.get("Surface")
            if surface_input and surface_input.is_linked:
                shader_node = surface_input.links[0].from_node
                # Try common shader color inputs
                for input_name in ["Base Color", "Color", "Diffuse Color"]:
                    if input_name in shader_node.inputs:
                        color_input = shader_node.inputs[input_name]
                        if not color_input.is_linked:
                            base_color = [float(c) for c in color_input.default_value[:4]]
                            return base_color
    else:
        # Use diffuse color if not using nodes
        if hasattr(mat, "diffuse_color") and mat.diffuse_color is not None:
            base_color = [float(c) for c in mat.diffuse_color[:4]]

    return base_color


def bake_materials_to_vertex_colors():
    """Bake material colors to vertex colors.

    Uses a simple sampling approach - evaluates the material's diffuse color
    by looking at the rendered appearance.
    """
    import mathutils
    import random

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]

    for obj in mesh_objects:
        print(f"  Processing object: {obj.name}")

        # Ensure we have a color attribute for vertex colors
        if not obj.data.vertex_colors:
            obj.data.vertex_colors.new()

        color_layer = obj.data.vertex_colors.active

        # Build a lookup table of material index -> base color
        # Try to evaluate materials by sampling their surface shader output
        material_colors = {}
        if len(obj.material_slots) > 0:
            for mat_idx, mat_slot in enumerate(obj.material_slots):
                mat = mat_slot.material

                # Try to get a more accurate color by evaluating the shader nodes
                if mat and mat.use_nodes:
                    # Look for the output node and trace back to get the surface color
                    output_nodes = [n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"]
                    if output_nodes:
                        output_node = output_nodes[0]
                        surface_input = output_node.inputs.get("Surface")
                        if surface_input and surface_input.is_linked:
                            shader_node = surface_input.links[0].from_node

                            # Handle Mix Shader - find the first BSDF in the mix
                            if shader_node.type == "MIX_SHADER":
                                # Check both shader inputs
                                for input_name in ["Shader", "Shader_001"]:
                                    shader_input = shader_node.inputs.get(input_name)
                                    if shader_input and shader_input.is_linked:
                                        bsdf_node = shader_input.links[0].from_node
                                        if bsdf_node.type in ["BSDF_DIFFUSE", "BSDF_PRINCIPLED"]:
                                            shader_node = bsdf_node
                                            break

                            # For Diffuse or Principled BSDF, sample the color input
                            if shader_node.type in ["BSDF_DIFFUSE", "BSDF_PRINCIPLED"]:
                                color_socket_name = (
                                    "Color" if shader_node.type == "BSDF_DIFFUSE" else "Base Color"
                                )
                                color_input = shader_node.inputs.get(color_socket_name)

                                if color_input:
                                    if not color_input.is_linked:
                                        # Direct color value
                                        color = list(color_input.default_value)
                                    else:
                                        # Color input is linked - try to extract from connected node
                                        color_node = color_input.links[0].from_node

                                        # Handle TEX_IMAGE (texture) node
                                        if color_node.type == "TEX_IMAGE" and color_node.image:
                                            # Sample the texture - use average color
                                            img = color_node.image
                                            pixels = list(img.pixels)
                                            if len(pixels) > 0:
                                                num_channels = len(pixels) // (
                                                    img.size[0] * img.size[1]
                                                )

                                                # Calculate average color
                                                r_avg = sum(
                                                    pixels[i]
                                                    for i in range(0, len(pixels), num_channels)
                                                ) / (img.size[0] * img.size[1])
                                                g_avg = sum(
                                                    pixels[i + 1]
                                                    for i in range(0, len(pixels), num_channels)
                                                ) / (img.size[0] * img.size[1])
                                                b_avg = sum(
                                                    pixels[i + 2]
                                                    for i in range(0, len(pixels), num_channels)
                                                ) / (img.size[0] * img.size[1])
                                                a_avg = 1.0
                                                if num_channels == 4:
                                                    a_avg = sum(
                                                        pixels[i + 3]
                                                        for i in range(
                                                            0, len(pixels), num_channels
                                                        )
                                                    ) / (img.size[0] * img.size[1])

                                                color = [r_avg, g_avg, b_avg, a_avg]
                                            else:
                                                # No pixels, use fallback
                                                color = [0.8, 0.75, 0.7, 1.0]
                                        # Handle MIX_RGB (color mix) node
                                        elif color_node.type == "MIX_RGB":
                                            # Get the two colors being mixed
                                            color1_input = color_node.inputs.get("Color1")
                                            color2_input = color_node.inputs.get("Color2")

                                            # Use Color2 if available (usually the lighter/base color)
                                            if color2_input and not color2_input.is_linked:
                                                color = [
                                                    float(c)
                                                    for c in color2_input.default_value[:4]
                                                ]
                                            elif color1_input and not color1_input.is_linked:
                                                color = [
                                                    float(c)
                                                    for c in color1_input.default_value[:4]
                                                ]
                                            else:
                                                # Both are linked, use average or fallback
                                                if (
                                                    hasattr(mat, "diffuse_color")
                                                    and mat.diffuse_color is not None
                                                ):
                                                    color = [
                                                        float(c) for c in mat.diffuse_color[:4]
                                                    ]
                                                else:
                                                    color = [0.8, 0.75, 0.7, 1.0]
                                        else:
                                            # Other procedural nodes - use material's diffuse_color
                                            if (
                                                hasattr(mat, "diffuse_color")
                                                and mat.diffuse_color is not None
                                            ):
                                                color = [float(c) for c in mat.diffuse_color[:4]]
                                            else:
                                                # Last resort fallback
                                                color = [0.8, 0.75, 0.7, 1.0]

                                    # Ensure color is a plain list with plain floats (not bpy types)
                                    color = [
                                        float(c) for c in color[:4]
                                    ]  # Convert each element to float
                                    material_colors[mat_idx] = color
                                    print(
                                        f"    Material {mat_idx} ({mat.name}): RGB({color[0]:.3f}, {color[1]:.3f}, {color[2]:.3f})"
                                    )
                                    continue

                # Fallback to simple color extraction
                color = get_material_base_color(mat)
                # Ensure color is a plain list with plain floats (not bpy types)
                color = [float(c) for c in color[:4]]  # Convert each element to float
                material_colors[mat_idx] = color
                print(
                    f"    Material {mat_idx} ({mat.name if mat else 'None'}): RGB({color[0]:.3f}, {color[1]:.3f}, {color[2]:.3f})"
                )
        else:
            # No materials - use default light gray
            default_color = [0.8, 0.8, 0.8, 1.0]
            material_colors[0] = default_color
            print(
                f"    No materials found, using default: RGB({default_color[0]:.3f}, {default_color[1]:.3f}, {default_color[2]:.3f})"
            )

        # Default color if material index not found
        fallback_color = [0.8, 0.8, 0.8, 1.0]  # Light gray

        # Assign color per-face based on material slot
        for poly in obj.data.polygons:
            # Get the color for this polygon's material
            if poly.material_index in material_colors:
                face_color = material_colors[poly.material_index]
            else:
                face_color = fallback_color

            # Apply color to all loops (vertex corners) of this face
            for loop_idx in poly.loop_indices:
                color_layer.data[loop_idx].color = face_color


def apply_normalization(scale: float, offset: list):
    """Apply scale and offset transformation to normalize the scene."""
    # Get all root objects (objects without parent)
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]

    if len(scene_root_objects) > 1:
        # Create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # Parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0] if scene_root_objects else None

    if scene:
        # Apply scale
        scene.scale = scene.scale * scale

        # Update to apply scale
        bpy.context.view_layer.update()

        # Apply offset
        offset_vec = Vector(offset)
        scene.matrix_world.translation += offset_vec

        # Update again
        bpy.context.view_layer.update()


def main(args):
    # Get current scene
    print(f"[INFO] Processing {args.blend_file}")

    # Delete invisible objects
    print("[INFO] Cleaning scene...")
    unhide_all_objects()
    convert_to_meshes()

    # Bake materials to vertex colors
    print("[INFO] Baking materials to vertex colors...")
    bake_materials_to_vertex_colors()

    # Apply normalization
    print(f"[INFO] Applying normalization (scale={args.scale}, offset={args.offset})...")
    apply_normalization(args.scale, args.offset)

    # Triangulate meshes
    print("[INFO] Triangulating meshes...")
    triangulate_meshes()

    # Verify vertex colors are present before export
    print("[INFO] Verifying vertex colors...")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            if obj.data.vertex_colors:
                print(
                    f"  Object '{obj.name}' has {len(obj.data.vertex_colors)} vertex color layers"
                )
                # Make sure the first layer is active
                obj.data.vertex_colors.active_index = 0
                print(f"    Active layer: {obj.data.vertex_colors.active.name}")
            else:
                print(f"  WARNING: Object '{obj.name}' has NO vertex colors!")

    # Export PLY with vertex colors
    print(f"[INFO] Exporting to {args.output_file}...")
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    # Export PLY with vertex colors
    # Note: Blender 3.0.x uses the older export_mesh.ply API
    # Blender 3.3+ uses wm.ply_export
    try:
        # Try newer Blender 3.3+ API first
        bpy.ops.wm.ply_export(
            filepath=args.output_file,
            export_colors="SRGB",  # Export vertex colors
            ascii_format=False,
        )
        print(f"[INFO] Used wm.ply_export")
    except (AttributeError, RuntimeError):
        # Fall back to older Blender 3.0.x API
        print(f"[INFO] Using export_mesh.ply (older API)")
        # Select all mesh objects for export and make one active
        bpy.ops.object.select_all(action="DESELECT")
        mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
        if mesh_objects:
            for obj in mesh_objects:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objects[0]
            print(
                f"[INFO] Selected {len(mesh_objects)} mesh objects, active: {mesh_objects[0].name}"
            )

        # Note: export_mesh.ply exports ONLY SELECTED objects
        # Important: use_uv_coords=False to avoid s,t properties that confuse trimesh
        bpy.ops.export_mesh.ply(
            filepath=args.output_file,
            use_colors=True,
            use_uv_coords=False,  # Don't export UV coordinates (s, t)
            use_ascii=False,
        )

    print(f"[INFO] Export complete! File saved to {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export colored mesh from .blend file")
    parser.add_argument("--blend_file", type=str, required=True, help="Path to .blend file")
    parser.add_argument("--output_file", type=str, required=True, help="Output PLY file path")
    parser.add_argument(
        "--scale", type=float, required=True, help="Scale factor from transforms.json"
    )
    parser.add_argument(
        "--offset",
        type=float,
        nargs=3,
        required=True,
        help="Offset [x, y, z] from transforms.json",
    )
    # Parse arguments after '--'
    argv = sys.argv[sys.argv.index("--") + 1 :]
    args = parser.parse_args(argv)

    main(args)
