"""
Probabilistic object search with next-best-view (NBV) selection.

Pieces (each is one function below):
  make_cells()           where the phone could be (grid on flat surfaces) --> import grid_collisions.py
  visibility_matrix()    P[v, c] = chance a look from v detects a phone at c
  travel_time()          rough time to drive from the current pose to each viewpoint
  select_next_viewpoint() best (belief covered) / (time) viewpoint
  update_after_miss()    lower belief where the robot looked and saw nothing
  apply_audio_likelihood() the ONLY place audio touches the search

Idea: 
    - Cells are a grid on the flat surfaces in the room (floor, tables, counters).
    - The robot maintains a belief distribution over the cells (equal belief that a phone is in any cell).
    - It chooses the next viewpoint to maximize (belief covered) / (time to get there + look time).
    - (Viewpoints are a grid of collision-free robot poses (x, y, yaw))
    - It drives there, looks, and updates the belief based on what it sees.
    - Repeat until the phone is found or no viewpoint covers any remaining belief.

All furniture sizes below are PLACEHOLDERS. Replace them (or replace
make_cells / is_collision_free entirely) using the collision boxes from Drake.
"""



from grid_collisions import *
import numpy as np
rng = np.random.default_rng(0)
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    LoadModelDirectives,
    SceneGraphCollisionChecker
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    Parser,
    ProcessModelDirectives,
    Rgba,
    Role
)


ROOM = (-5.0, 5.0, -5.0, 5.0)        # x_min, x_max, y_min, y_max (from the yaml)
VIEW_SPACING = 0.5                   # m between candidate viewpoints
N_HEADINGS = 8                       # headings per position (every 45 deg)
CELL_SPACING = 0.10                  # m between belief cells
ROBOT_RADIUS = 0.5                   # ~half-diagonal of the 0.8 x 0.6 chassis
PADDING = 0.1                        # extra clearance, m

V_MAX, W_MAX = 0.5, 0.8              # m/s, rad/s (D-006)
LOOK_TIME = 1.0                      # s spent looking at each viewpoint

# Camera, derived from the base pose. TODO(drake): get from the stowed-arm model.

CAM_OFFSET_XY = (0.3, 0.0)           # camera position in the base frame
CAM_HEIGHT = 0.9                     # m above the floor
CAM_PITCH = np.deg2rad(20)           # tilted down
HFOV, VFOV = np.deg2rad(90), np.deg2rad(60)
NEAR, FAR = 0.3, 5.0

IMG_W, IMG_H, FOV_Y = 320, 240, np.pi / 3

# Camera optical frame relative to the camera body frame.
X_BODY_CAM = RigidTransform(RotationMatrix(np.array([
    [0, 0, 1],
    [-1, 0, 0],
    [0, -1, 0],
])))

# Made-up detection model. TODO: replace with numbers measured in simulation.
FULL_RANGE, ZERO_RANGE = 2.0, 5.0    # 100% detection up to 2 m, 0% beyond 5 m
MAX_DETECT = 0.95                    # never 1.0, so belief never hits exactly 0
SMOKE = 1.0                          # 1 = clear air, smaller = smokier



def wrap(a):
    """Wrap angles to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# is this necessary?
def inside_rect(xy, center, size, margin=0.0):
    """True for points inside an axis-aligned rectangle grown by `margin`."""
    return (np.abs(xy[:, 0] - center[0]) < size[0] / 2 + margin) & \
           (np.abs(xy[:, 1] - center[1]) < size[1] / 2 + margin)

def make_cells():
    grid = generate_top_surface_grid(grid_size=CELL_SPACING, edge_inset=0.05)
    return grid


# Viewpoints where the robot can stand and look from 


def is_collision_free(x, y, yaw):
    """Rough check: robot circle vs. furniture rectangles and room walls.

    TODO(drake): replace with SceneGraphCollisionChecker on (x, y, yaw) with
    the arm stowed (D-003, D-004).
    """


def make_viewpoints():
    """Returns (V, 3) array of (x, y, yaw) poses, collision-free only."""
    xs = np.arange(ROOM[0], ROOM[1] + 1e-9, VIEW_SPACING)
    ys = np.arange(ROOM[2], ROOM[3] + 1e-9, VIEW_SPACING)
    yaws = np.linspace(-np.pi, np.pi, N_HEADINGS, endpoint=False)
    poses = [(x, y, w) for x in xs for y in ys for w in yaws
             if is_collision_free(x, y, w)]
    return np.array(poses)


# Creating the visibility matrix

def camera_frames(viewpoints):
    """Camera position and axes (forward, right, up) for every viewpoint."""
    x, y, yaw = viewpoints.T
    c, s = np.cos(yaw), np.sin(yaw)
    pos = np.column_stack([x + c * CAM_OFFSET_XY[0] - s * CAM_OFFSET_XY[1],
                           y + s * CAM_OFFSET_XY[0] + c * CAM_OFFSET_XY[1],
                           np.full(len(x), CAM_HEIGHT)])
    cp, sp = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    fwd = np.column_stack([c * cp, s * cp, np.full(len(x), -sp)])
    right = np.column_stack([s, -c, np.zeros(len(x))])
    up = np.cross(right, fwd)
    return pos, fwd, right, up


def occluded(cam_pos, cells):
    """(V, C) bool: True if the line from camera to cell hits furniture.

    TODO: start by returning all False (distance + field of view only), then
    add either a ray-vs-box test against the hitboxes or a Drake depth render
    per viewpoint (compare cell depth to rendered depth).
    """
    return np.zeros((len(cam_pos), len(cells)), dtype=bool)


def visibility_matrix(viewpoints, cells, smoke=SMOKE):
    pos, fwd, right, up = camera_frames(viewpoints)
    d = cells[None, :, :] - pos[:, None, :]            # (V, C, 3) camera -> cell
    z = np.einsum("vcj,vj->vc", d, fwd)                # distance along view axis
    x = np.einsum("vcj,vj->vc", d, right)
    y = np.einsum("vcj,vj->vc", d, up)
    with np.errstate(divide="ignore", invalid="ignore"):
        in_view = (z > NEAR) & (z < FAR) & \
                  (np.abs(np.arctan2(x, z)) < HFOV / 2) & \
                  (np.abs(np.arctan2(y, z)) < VFOV / 2)
    rng_m = np.linalg.norm(d, axis=2)
    p_range = np.clip((ZERO_RANGE - rng_m) / (ZERO_RANGE - FULL_RANGE), 0, 1)
    # TODO: also scale by viewing angle (phone seen edge-on is harder to spot).
    P = in_view & ~occluded(pos, cells)
    return P * p_range * MAX_DETECT * smoke


# 4. Travel cost (turn - drive - turn, like D-015)

def travel_time(pose, viewpoints):
    dxy = viewpoints[:, :2] - pose[:2]
    dist = np.linalg.norm(dxy, axis=1)
    h = np.where(dist > 1e-6, np.arctan2(dxy[:, 1], dxy[:, 0]), pose[2])
    best_turn = np.full(len(viewpoints), np.inf)
    for heading in (h, h + np.pi):                     # drive forwards or reversed
        turn = np.abs(wrap(heading - pose[2])) + np.abs(wrap(viewpoints[:, 2] - heading))
        best_turn = np.minimum(best_turn, turn)
    return dist / V_MAX + best_turn / W_MAX


# 5. Choose the next viewpoint, and update the belief

def select_next_viewpoint(b, P, pose, viewpoints, banned=()):
    chance = P @ b                                     # belief each view could cover
    score = chance / (travel_time(pose, viewpoints) + LOOK_TIME)
    score[list(banned)] = -np.inf                      # e.g. unreachable viewpoints
    best = int(np.argmax(score))
    return best, chance[best]


def update_after_miss(b, P, v):
    b = b * (1.0 - P[v])
    return b / b.sum()


def apply_audio_likelihood(b, likelihood):
    """The ONLY audio hook. likelihood[c] = p(audio reading | phone at cell c).
    Video-only arm: never call this. Audio arm: call it on every reading."""
    b = b * likelihood
    return b / b.sum()

def red_mask():
    """Return a boolean mask of red pixels in the image."""
    pixels_from_cam = get_image_from_camera()  # Placeholder function to get the image from the camera

    red_threshold = 200  # Placeholder threshold for red channel
    red_pixels = pixels_from_cam[:, :, 0] > red_threshold # Assuming no need to loop; might need to check shape + blue green channels
    # want red_pixels to be a 2D boolean array where True indicates red pixels
    return red_pixels # returning array

# Demo loop with a FAKE detector

def main(max_steps=60):
    # Set up the scene
    builder = DiagramBuilder()
    diagram = builder.AddSystem(DiagramBuilder())
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    parser = Parser(plant)
    directives = LoadModelDirectives("scene.sdf.dmd.yaml")
    ProcessModelDirectives(directives, parser)
    parser.AddModels("mobile_manipulator.dmd.yaml") # --> adding robot model this way works?
    context = diagram.CreateDefaultContext() 
    plant_context = plant.GetMyContextFromRoot(context)
    plant.Finalize()

    def is_collision_free(x, y, yaw):
        # Use Drake collision checking to determine if the robot at (x, y, yaw) is collision-free
        checker = SceneGraphCollisionChecker()
        return checker.CheckConfigCollisionFree()

    #

    # get cells and viewpoints
    cells = make_cells()
    viewpoints = make_viewpoints()
    P = visibility_matrix(viewpoints, cells)

    # Drop cells no viewpoint can see (they would hold belief nobody can clear).
    seen = P.max(axis=0) > 0
    cells, P = cells[seen], P[:, seen]
    print(f"{len(cells)} cells, {len(viewpoints)} viewpoints, P shape {P.shape}")

    b = np.full(len(cells), 1.0 / len(cells))          # video-only: uniform prior
    pose = np.array([0.0, 0.0, 0.0])                   # robot start (from the yaml)

    # Pretend the phone is on the coffee table.
    true_c = int(np.argmin(np.linalg.norm(cells - np.array([2.8, 0.0, 0.45]), axis=1)))

    for step in range(max_steps):
        v, chance = select_next_viewpoint(b, P, pose, viewpoints)
        if chance < 1e-6:
            print("No viewpoint covers any remaining belief.")
            break
        # TODO(drake): drive there with the real base planner, then run the
        # real red detector on the real camera image.
        pose = viewpoints[v]
        #found = red_mask.sum() > threshold: # threshold is a hyperparameter to tune, maybe 5% of the image area
        found = rng.random() < P[v, true_c] # REPLACE: WANT THIS TO BE TRUE IF THERE IS A CERTAIN AMT OF RED PIXELS IN THE IMAGE 
        print(f"step {step:2d}: view {pose.round(2)}  covers {chance:.3f}  found={found}")
        if found:
            print("Found it.") #Next: USE DEPTH CAMERA TO GET THE POSITION OF THE PHONE AND THEN PARK AND GRASP
            break
        b = update_after_miss(b, P, v)


if __name__ == "__main__":
    main()
