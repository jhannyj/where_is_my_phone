from pydrake.all import (SceneGraph, 
                         RigidTransform, 
                         RotationMatrix, 
                         MultiBodyPlant,
                         AddMultibodyPlantSceneGraph,
                         DiagramBuilder,
                         Parser,
                         Role,
                         PointCloud,
                         Rgba,
                         StartMeshcat, 
                         MeshcatVisualizer, 
                         MeshcatVisualizerParams)
from pydrake.geometry import Box
import numpy as np

grid_size = 0.1  # Define your grid size here
scene_path = "" # TODO: Add your scene path here

builder = DiagramBuilder()
plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
parser = Parser(builder)
parser.AddModelFromFile("path/to/your/model.sdf")
plant.Finalize()

inspector = scene_graph.model_inspector()
ids = inspector.GetAllGeometryIds(Role.kProximity)

cells = [] # collection of grid points

for id in ids:
    shape = inspector.GetShape(id)
    X_WO = inspector.GetPoseInWorld(id) # object wrt world frame
    if isinstance(shape, Box):
        if shape.height() < 2.0 and shape.height() > 0.15: # not a wall, not a phone
            # create grid
            w, d, h = shape.width(), shape.depth(), shape.height()
            # 1. Grid of points on the top face, in the box's own frame
            xs = np.arange(-w/2 + 0.05, w/2, grid_size)      # stay 5 cm in from the edge
            ys = np.arange(-d/2 + 0.05, d/2, grid_size)
            gx, gy = np.meshgrid(xs, ys)
            local_grid = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, h/2)])

            # 2. Move the points into the room (world frame)
            R = X_WO.rotation().matrix()
            t = X_WO.translation()
            grid_world = local_grid @ R.T + t

            cells.append(grid_world)
            cells = np.vstack(cells)
    print(f"Grid points generated for object with id {id}: {len(cells)} points.")

meshcat = StartMeshcat()   # prints a link; open it in your browser
MeshcatVisualizer.AddToBuilder(
    builder, scene_graph, meshcat,
    MeshcatVisualizerParams(role=Role.kProximity))
pc = PointCloud(len(cells))
pc.mutable_xyzs()[:] = cells.T          # Drake wants shape (3, N)
meshcat.SetObject("search/cells", pc, point_size=0.03, rgba=Rgba(1, 0, 0, 1))

    

