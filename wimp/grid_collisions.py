# import os
# from pathlib import Path

# import numpy as np
# from pydrake.all import (
#     AddMultibodyPlantSceneGraph,
#     DiagramBuilder,
#     LoadModelDirectives,
#     MeshcatVisualizer,
#     MeshcatVisualizerParams,
#     Parser,
#     PointCloud,
#     ProcessModelDirectives,
#     Rgba,
#     Role,
# )
# from pydrake.geometry import Box
# from pydrake.geometry import Meshcat
import os
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    Box,
    DiagramBuilder,
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    Parser,
    PointCloud,
    Rgba,
    Role,
)

from wimp import scene

GRID_SIZE = 0.10
EDGE_INSET = 0.05


def make_meshcat() -> Meshcat:
    """Start Meshcat using the shared wimp.scene helper."""
    return scene.start_meshcat()


def scene_paths():
    repo_root = Path(scene.REPO_ROOT)
    scene_dir = repo_root / "living_room_scene"
    directives = scene_dir / "living_room_scene.dmd.yaml"
    return repo_root, scene_dir, directives

# GRID_SIZE = 0.10
# EDGE_INSET = 0.05


# def make_meshcat() -> Meshcat:
#     """Start Meshcat, using the Docker-compatible host configuration."""
#     meshcat = Meshcat()
#     print(f"Meshcat: {meshcat.web_url().replace('*', 'localhost')}")
#     return meshcat


# def scene_paths():
#     repo_root = Path(__file__).resolve().parents[1]
#     scene_dir = repo_root / "living_room_scene"
#     directives = scene_dir / "living_room_scene.dmd.yaml"
#     return repo_root, scene_dir, directives


# def generate_top_surface_grid(grid_size=GRID_SIZE, edge_inset=EDGE_INSET):
#     """Generate top-face points for all suitable box collision geometries."""
#     repo_root, scene_dir, directives = scene_paths()

#     if not directives.is_file():
#         raise FileNotFoundError(
#             f"Living-room scene directives not found: {directives}"
#         )

#     builder = DiagramBuilder()
#     plant, scene_graph = AddMultibodyPlantSceneGraph(
#         builder, time_step=0.0
#     )
#     parser = Parser(plant)
#     parser.package_map().Add("living_room", str(scene_dir))

#     ProcessModelDirectives(
#         LoadModelDirectives(str(directives)),
#         plant,
#         parser,
#     )
#     plant.Finalize()

#     diagram = builder.Build()
#     context = diagram.CreateDefaultContext()
#     plant_context = plant.GetMyContextFromRoot(context)
#     scene_graph_context = scene_graph.GetMyContextFromRoot(context)
#     inspector = scene_graph.model_inspector()

#     proximity_ids = inspector.GetAllGeometryIds(Role.kProximity)
#     surface_points = []

#     for geometry_id in proximity_ids:
#         shape = inspector.GetShape(geometry_id)

#         if not isinstance(shape, Box):
#             continue

#         source_id = inspector.GetSourceId(geometry_id)
#         frame_id = inspector.GetFrameId(geometry_id)

#         if source_id is None or frame_id is None:
#             continue

#         model_instance = plant.GetModelInstanceFromFrameId(frame_id)
#         model_name = plant.GetModelInstanceName(model_instance)

#         # The phone is an intentional search target, not an occupied
#         # ground-surface candidate.
#         if model_name == "phone":
#             continue

#         X_WG = inspector.GetPoseInFrame(
#             scene_graph_context,
#             geometry_id,
#             plant.world_frame(),
#         )

#         width = shape.width()
#         depth = shape.depth()
#         height = shape.height()

#         # Avoid thin, nearly zero-height objects and room walls.
#         # The floor and furniture tops are the meaningful horizontal boxes.
#         if height < 0.02:
#             continue

#         local_z = height / 2.0
#         inset_x = min(edge_inset, width / 2.0)
#         inset_y = min(edge_inset, depth / 2.0)

#         xs = np.arange(
#             -width / 2.0 + inset_x,
#             width / 2.0 - inset_x + grid_size * 0.5,
#             grid_size,
#         )
#         ys = np.arange(
#             -depth / 2.0 + inset_y,
#             depth / 2.0 - inset_y + grid_size * 0.5,
#             grid_size,
#         )

#         if len(xs) == 0:
#             xs = np.array([0.0])
#         if len(ys) == 0:
#             ys = np.array([0.0])

#         gx, gy = np.meshgrid(xs, ys)
#         local_xy = np.column_stack(
#             (gx.ravel(), gy.ravel(), np.full(gx.size, local_z))
#         )

#         world_xyz = np.vstack(
#             [
#                 X_WG.multiply(point)
#                 for point in local_xy
#             ]
#         )
#         surface_points.append(world_xyz)

#     if not surface_points:
#         raise RuntimeError(
#             "No top-surface grid points were found in the living-room scene"
#         )

#     cells = np.vstack(surface_points)

#     # Remove floating-point duplicates from overlapping or nested geometries.
#     cells = np.unique(np.round(cells, decimals=6), axis=0)

#     # Retain only strictly upward-facing horizontal top surfaces.
#     # Here, top means that the geometry's local +z axis maps to world +z.
#     horizontal_cells = []
#     for geometry_id in proximity_ids:
#         shape = inspector.GetShape(geometry_id)
#         if not isinstance(shape, Box):
#             continue

#         frame_id = inspector.GetFrameId(geometry_id)
#         if frame_id is None:
#             continue

#         model_instance = plant.GetModelInstanceFromFrameId(frame_id)
#         model_name = plant.GetModelInstanceName(model_instance)
#         if model_name == "phone":
#             continue

#         X_WG = inspector.GetPoseInFrame(
#             scene_graph_context,
#             geometry_id,
#             plant.world_frame(),
#         )
#         local_z_axis = np.array([0.0, 0.0, 1.0])
#         world_z_axis = X_WG.rotation().multiply(local_z_axis)

#         if world_z_axis.dot(np.array([0.0, 0.0, 1.0])) < 0.99:
#             continue

#         width = shape.width()
#         depth = shape.depth()
#         height = shape.height()

#         if height < 0.02:
#             continue

#         inset_x = min(edge_inset, width / 2.0)
#         inset_y = min(edge_inset, depth / 2.0)
#         xs = np.arange(
#             -width / 2.0 + inset_x,
#             width / 2.0 - inset_x + grid_size * 0.5,
#             grid_size,
#         )
#         ys = np.arange(
#             -depth / 2.0 + inset_y,
#             depth / 2.0 - inset_y + grid_size * 0.5,
#             grid_size,
#         )

#         if len(xs) == 0:
#             xs = np.array([0.0])
#         if len(ys) == 0:
#             ys = np.array([0.0])

#         gx, gy = np.meshgrid(xs, ys)
#         local_xy = np.column_stack(
#             (gx.ravel(), gy.ravel(), np.full(gx.size, height / 2.0))
#         )
#         horizontal_cells.append(
#             np.vstack(
#                 [X_WG.multiply(point) for point in local_xy]
#             )
#         )

#     if not horizontal_cells:
#         raise RuntimeError("No horizontal top surfaces were found")

#     cells = np.unique(
#         np.round(np.vstack(horizontal_cells), decimals=6),
#         axis=0,
#     )

#     return diagram, builder, cells
def horizontal_surface_boxes(plant, query_object):
    """Yield environment box geometries with a horizontal top face."""
    inspector = query_object.inspector()
    for geometry_id in inspector.GetAllGeometryIds(Role.kProximity):
        shape = inspector.GetShape(geometry_id)
        if not isinstance(shape, Box):
            continue

        frame_id = inspector.GetFrameId(geometry_id)
        body = plant.GetBodyFromFrameId(frame_id)
        if body is None:
            continue

        model_name = plant.GetModelInstanceName(body.model_instance())
        if model_name == "phone" or model_name in scene.ROBOT_INSTANCES:
            continue

        X_WG = query_object.GetPoseInWorld(geometry_id)
        world_z_axis = X_WG.rotation().multiply(np.array([0.0, 0.0, 1.0]))
        if world_z_axis.dot(np.array([0.0, 0.0, 1.0])) < 0.99:
            continue

        if shape.height() >= 0.02:
            yield geometry_id, model_name, X_WG, shape


def build_room_geometry(layout=None):
    """Build the room-only diagram used for support geometry queries."""
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    scene.load_room(Parser(plant), layout=layout)
    plant.Finalize()
    diagram = builder.Build()
    return diagram, builder, plant, scene_graph


def generate_top_surface_grid(grid_size=GRID_SIZE, edge_inset=EDGE_INSET, layout=None):
    """Generate top-face points for all horizontal box collision geometries."""
    diagram, builder, plant, scene_graph = build_room_geometry(layout)
    context = diagram.CreateDefaultContext()
    scene_graph_context = scene_graph.GetMyContextFromRoot(context)
    query_object = scene_graph.get_query_output_port().Eval(scene_graph_context)

    horizontal_cells = []
    for _, _, X_WG, shape in horizontal_surface_boxes(plant, query_object):
        width, depth, height = shape.width(), shape.depth(), shape.height()

        inset_x = min(edge_inset, width / 2.0)
        inset_y = min(edge_inset, depth / 2.0)
        xs = np.arange(
            -width / 2.0 + inset_x,
            width / 2.0 - inset_x + grid_size * 0.5,
            grid_size,
        )
        ys = np.arange(
            -depth / 2.0 + inset_y,
            depth / 2.0 - inset_y + grid_size * 0.5,
            grid_size,
        )
        if len(xs) == 0:
            xs = np.array([0.0])
        if len(ys) == 0:
            ys = np.array([0.0])

        gx, gy = np.meshgrid(xs, ys)
        local_xy = np.column_stack(
            (gx.ravel(), gy.ravel(), np.full(gx.size, height / 2.0))
        )
        horizontal_cells.append(
            np.vstack([X_WG.multiply(pt) for pt in local_xy])
        )

    if not horizontal_cells:
        raise RuntimeError("No horizontal top surfaces were found")

    cells = np.unique(
        np.round(np.vstack(horizontal_cells), decimals=6),
        axis=0,
    )
    return diagram, builder, cells
# check if grid appears on objects as expected

def main():
    diagram, builder, cells = generate_top_surface_grid()

    meshcat = make_meshcat()

    MeshcatVisualizer.AddToBuilder(
        builder,
        diagram.GetSubsystemByName("scene_graph"),
        meshcat,
        MeshcatVisualizerParams(role=Role.kProximity),
    )

    meshcat.SetProperty("/Grid", "visible", True)

    pc = PointCloud(cells.shape[0])
    pc.mutable_xyzs()[:] = cells.T
    pc.SetDescriptor(
        np.arange(cells.shape[0], dtype=np.uint64),
    )

    meshcat.SetObject(
        "search/cells",
        pc,
        point_size=0.035,
        rgba=Rgba(1.0, 0.0, 0.0, 1.0),
    )

    print(f"Generated {cells.shape[0]} top-surface grid points.")
    print(
        "Open the Meshcat URL above and select "
        "‘search/cells’ to inspect the grid."
    )

    input("Press Enter to exit...")
    if os.environ.get("MESHCAT_PORT"):
        os.environ.pop("MESHCAT_PORT", None)


if __name__ == "__main__":
    main()
