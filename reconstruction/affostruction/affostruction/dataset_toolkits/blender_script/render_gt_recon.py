import argparse, sys, os, math, re, glob
from typing import *
import bpy
from mathutils import Vector, Matrix
import numpy as np
import json
import glob


"""=============== BLENDER ==============="""

IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.import_scene.obj,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.import_scene.usd,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl,
    "usda": bpy.ops.import_scene.usda,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.import_mesh.ply,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}

EXT = {
    "PNG": "png",
    "JPEG": "jpg",
    "OPEN_EXR": "exr",
    "TIFF": "tiff",
    "BMP": "bmp",
    "HDR": "hdr",
    "TARGA": "tga",
}


def init_render(engine="CYCLES", resolution=512, geo_mode=False):
    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_mode = "RGB"  # RGB only (not RGBA)
    bpy.context.scene.render.film_transparent = False  # Black background for RGB

    # Set world background to black for RGB rendering
    if not bpy.data.worlds:
        bpy.ops.world.new()
    world = bpy.data.worlds[0]
    if world.use_nodes:
        bg_node = world.node_tree.nodes.get("Background")
        if bg_node:
            bg_node.inputs[0].default_value = (0, 0, 0, 1)  # Black RGBA
            bg_node.inputs[1].default_value = 0  # Strength = 0
    else:
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
        world.node_tree.nodes["Background"].inputs[1].default_value = 0

    if engine == "CYCLES":
        bpy.context.scene.cycles.device = "GPU"
        bpy.context.scene.cycles.samples = 128 if not geo_mode else 1
        bpy.context.scene.cycles.filter_type = "BOX"
        bpy.context.scene.cycles.filter_width = 1
        bpy.context.scene.cycles.diffuse_bounces = 1
        bpy.context.scene.cycles.glossy_bounces = 1
        bpy.context.scene.cycles.transparent_max_bounces = 3 if not geo_mode else 0
        bpy.context.scene.cycles.transmission_bounces = 3 if not geo_mode else 1
        bpy.context.scene.cycles.use_denoising = False

        bpy.context.preferences.addons["cycles"].preferences.get_devices()
        bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
    else:
        bpy.context.scene.eevee.taa_render_samples = 4
        bpy.context.scene.eevee.gi_diffuse_bounces = 0


def init_nodes(save_normal=False):
    """
    Initialize compositor nodes.
    Note: Normal rendering now uses material override instead of compositor nodes
    for accurate world-space normal output.
    """
    # No compositor nodes needed - normal is rendered via material override
    return {}, {}


def init_scene() -> None:
    """Resets the scene to a clean state.

    Returns:
        None
    """
    # delete everything
    for obj in bpy.data.objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)

    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)

    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)


def init_camera():
    from mathutils import Vector

    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    # Don't use TRACK_TO constraint - we'll set rotation manually in the render loop
    return cam


def init_lighting():
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()

    # Create key light
    default_light = bpy.data.objects.new(
        "Default_Light", bpy.data.lights.new("Default_Light", type="POINT")
    )
    bpy.context.collection.objects.link(default_light)
    default_light.data.energy = 1000
    default_light.location = (4, 1, 6)
    default_light.rotation_euler = (0, 0, 0)

    # create top light
    top_light = bpy.data.objects.new("Top_Light", bpy.data.lights.new("Top_Light", type="AREA"))
    bpy.context.collection.objects.link(top_light)
    top_light.data.energy = 10000
    top_light.location = (0, 0, 10)
    top_light.scale = (100, 100, 100)

    # create bottom light
    bottom_light = bpy.data.objects.new(
        "Bottom_Light", bpy.data.lights.new("Bottom_Light", type="AREA")
    )
    bpy.context.collection.objects.link(bottom_light)
    bottom_light.data.energy = 1000
    bottom_light.location = (0, 0, -10)
    bottom_light.rotation_euler = (0, 0, 0)

    return {"default_light": default_light, "top_light": top_light, "bottom_light": bottom_light}


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # install usdz io package
        dirname = os.path.dirname(os.path.realpath(__file__))
        usdz_package = os.path.join(dirname, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_package)
        # enable it
        addon_name = "io_scene_usdz"
        bpy.ops.preferences.addon_enable(module=addon_name)
        # import the usdz
        from io_scene_usdz.import_usdz import import_usdz

        import_usdz(context, filepath=object_path, materials=True, animations=True)
        return None

    # load from existing import functions
    import_function = IMPORT_FUNCTIONS[file_extension]

    print(f"Loading object from {object_path}")
    if file_extension == "blend":
        import_function(directory=object_path, link=False)
    elif file_extension in {"glb", "gltf"}:
        import_function(filepath=object_path, merge_vertices=True, import_shading="NORMALS")
    else:
        import_function(filepath=object_path)


def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene.

    Returns:
        None
    """
    # bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.hide_viewport or obj.hide_render:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.hide_select = False
            obj.select_set(True)
    bpy.ops.object.delete()

    # Delete invisible collections
    invisible_collections = [col for col in bpy.data.collections if col.hide_viewport]
    for col in invisible_collections:
        bpy.data.collections.remove(col)


def split_mesh_normal():
    bpy.ops.object.select_all(action="DESELECT")
    objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.context.view_layer.objects.active = objs[0]
    for obj in objs:
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.split_normals()
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")


def delete_custom_normals():
    for this_obj in bpy.data.objects:
        if this_obj.type == "MESH":
            bpy.context.view_layer.objects.active = this_obj
            bpy.ops.mesh.customdata_custom_splitnormals_clear()


def override_material():
    new_mat = bpy.data.materials.new(name="Override0123456789")
    new_mat.use_nodes = True
    new_mat.node_tree.nodes.clear()
    bsdf = new_mat.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
    bsdf.inputs[1].default_value = 1
    output = new_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    new_mat.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    # Determine the correct view layer name (fallback logic for different datasets)
    view_layer_name = (
        "View Layer" if "View Layer" in bpy.context.scene.view_layers else "ViewLayer"
    )
    bpy.context.scene.view_layers[view_layer_name].material_override = new_mat


def create_world_normal_material():
    """
    Create a material that outputs world-space normals as RGB.

    Applies rotation to match predicted mesh coordinate system WITHOUT rotating the mesh itself:
    - GT mesh orientation: -Y (front), +Z (up), +X (right)
    - Pred mesh orientation: +Z (front), +Y (up), +X (right)

    To match normals without rotating mesh:
    1. Apply X-axis -90° rotation to normals: (X, Y, Z) -> (X, -Z, Y)
    2. This rotates GT normals to align with Pred's coordinate system

    Note: There may still be minor left-right differences due to mesh geometry variations.
    """
    mat = bpy.data.materials.new(name="WorldNormalMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # Geometry node provides world-space normal
    geom_node = nodes.new("ShaderNodeNewGeometry")

    # Separate XYZ to apply rotation transformation
    separate_xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom_node.outputs["Normal"], separate_xyz.inputs["Vector"])

    invert_y = nodes.new("ShaderNodeMath")
    invert_y.operation = "MULTIPLY"
    invert_y.inputs[1].default_value = -1.0
    links.new(separate_xyz.outputs["Y"], invert_y.inputs[0])

    invert_z = nodes.new("ShaderNodeMath")
    invert_z.operation = "MULTIPLY"
    invert_z.inputs[1].default_value = -1.0
    links.new(separate_xyz.outputs["Z"], invert_z.inputs[0])

    combine_xyz = nodes.new("ShaderNodeCombineXYZ")
    links.new(separate_xyz.outputs["X"], combine_xyz.inputs["X"])
    links.new(invert_z.outputs["Value"], combine_xyz.inputs["Y"])
    links.new(invert_y.outputs["Value"], combine_xyz.inputs["Z"])

    # Map from [-1, 1] to [0, 1] using VectorMath
    # Formula: (normal + 1) / 2
    vec_add = nodes.new("ShaderNodeVectorMath")
    vec_add.operation = "ADD"
    vec_add.inputs[1].default_value = (1.0, 1.0, 1.0)
    links.new(combine_xyz.outputs["Vector"], vec_add.inputs[0])

    vec_scale = nodes.new("ShaderNodeVectorMath")
    vec_scale.operation = "SCALE"
    vec_scale.inputs[3].default_value = 0.5  # Scale by 0.5 (divide by 2)
    links.new(vec_add.outputs["Vector"], vec_scale.inputs[0])

    # Emission shader to output as color
    # Set strength to 1.0 explicitly (no extra lighting)
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    links.new(vec_scale.outputs["Vector"], emission.inputs["Color"])

    # Output
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(emission.outputs["Emission"], output.inputs["Surface"])

    return mat


def unhide_all_objects() -> None:
    """Unhides all objects in the scene.

    Returns:
        None
    """
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)


def convert_to_meshes() -> None:
    """Converts all objects in the scene to meshes.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = [
        obj for obj in bpy.context.scene.objects if obj.type == "MESH"
    ][0]
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")


def triangulate_meshes() -> None:
    """Triangulates all meshes in the scene.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.context.view_layer.objects.active = objs[0]
    for obj in objs:
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")


def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)

    Returns:
        Tuple[Vector, Vector]: The minimum and maximum coordinates of the bounding box.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [
        obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)
    ]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> Tuple[float, Vector]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin.

    Mostly taken from the Point-E / Shap-E rendering script
    (https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112),
    but fix for multiple root objects: (see bug report here:
    https://github.com/openai/shap-e/pull/60).

    Returns:
        Tuple[float, Vector]: The scale factor and the offset applied to the scene.
    """
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        # create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]

    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    scene.scale = scene.scale * scale

    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")

    return scale, offset


def get_transform_matrix(obj: bpy.types.Object) -> list:
    pos, rt, _ = obj.matrix_world.decompose()
    rt = rt.to_matrix()
    matrix = []
    for ii in range(3):
        a = []
        for jj in range(3):
            a.append(rt[ii][jj])
        a.append(pos[ii])
        matrix.append(a)
    matrix.append([0, 0, 0, 1])
    return matrix


def main(arg):
    import sys

    os.makedirs(arg.output_folder, exist_ok=True)

    # Initialize context
    init_render(engine=arg.engine, resolution=arg.resolution, geo_mode=False)
    outputs, spec_nodes = init_nodes(save_normal=True)

    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
        if arg.split_normal:
            split_mesh_normal()

    # Verify scene has mesh objects
    mesh_objects = [obj for obj in bpy.context.scene.objects.values() if obj.type == "MESH"]
    if len(mesh_objects) == 0:
        print("[ERROR] No mesh objects found in scene!")
        return
    print(f"[INFO] Scene initialized with {len(mesh_objects)} mesh object(s)")

    # normalize scene
    scale, offset = normalize_scene()
    bpy.context.view_layer.update()
    print(f"[INFO] Scene normalized (scale={scale:.4f})")

    # Initialize camera and lighting
    cam = init_camera()
    init_lighting()
    print("[INFO] Camera and lighting initialized.")

    # Parse single view from JSON
    view = json.loads(arg.view)

    # Camera position formula from render_utils.py:
    # pos = [sin(yaw)*cos(pitch), cos(yaw)*cos(pitch), sin(pitch)] * radius
    # Use same formula as prediction
    cam.location = (
        view["radius"] * np.sin(view["yaw"]) * np.cos(view["pitch"]),
        view["radius"] * np.cos(view["yaw"]) * np.cos(view["pitch"]),
        view["radius"] * np.sin(view["pitch"]),
    )

    # Point camera at origin (0, 0, 0)
    from mathutils import Vector

    direction = Vector((0, 0, 0)) - Vector(cam.location)
    # Use Y as up vector (GT mesh has different coordinate system than prediction)
    # GT: -Y (front), +Z (up) | Prediction: +Z (front), +Y (up)
    # By using UP_Y for camera, we compensate for the coordinate difference
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_quat.to_euler()

    # Set camera focal length from FOV
    cam.data.lens = 16 / np.tan(view["fov"] / 2)

    # Update scene
    bpy.context.view_layer.update()

    print(f"[INFO] Rendering view at yaw={view['yaw']:.4f}, pitch={view['pitch']:.4f}")

    # === Render RGB with lighting ===
    print("[INFO] Rendering RGB...")
    bpy.context.scene.render.filepath = os.path.join(arg.output_folder, "rgb.png")
    # Reset any material override for RGB rendering
    view_layer_name = (
        "View Layer" if "View Layer" in bpy.context.scene.view_layers else "ViewLayer"
    )
    bpy.context.scene.view_layers[view_layer_name].material_override = None
    bpy.ops.render.render(write_still=True)
    bpy.context.view_layer.update()

    # Save camera parameters to camera.txt
    # (Normal will be rendered separately using TRELLIS renderer)
    with open(os.path.join(arg.output_folder, "camera.txt"), "w") as f:
        f.write(f"{view['yaw']} {view['pitch']}\n")

    print(f"[INFO] RGB rendering complete. Output saved to {arg.output_folder}")
    print(f"[INFO] Normal will be rendered separately using TRELLIS renderer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Renders GT mesh with random camera view for reconstruction evaluation."
    )
    parser.add_argument(
        "--view",
        type=str,
        help="JSON string of single view. Contains {yaw, pitch, radius, fov} object.",
    )
    parser.add_argument("--object", type=str, help="Path to the 3D model file to be rendered.")
    parser.add_argument(
        "--output_folder", type=str, default="/tmp", help="The path the output will be dumped to."
    )
    parser.add_argument("--resolution", type=int, default=512, help="Resolution of the images.")
    parser.add_argument(
        "--engine",
        type=str,
        default="CYCLES",
        help="Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...",
    )
    parser.add_argument(
        "--split_normal", action="store_true", help="Split the normals of the mesh."
    )
    argv = sys.argv[sys.argv.index("--") + 1 :]
    args = parser.parse_args(argv)

    main(args)
