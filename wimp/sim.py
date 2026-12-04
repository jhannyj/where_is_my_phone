"""Physics simulation of the robot tracking joint-space reference
trajectories (D-007: joint PD on every actuator, ideal gravity compensation
for the robot). The phone and the furniture are simulated normally.

D-026: ``build_sim(..., monitor_contacts=True)`` adds a ContactMonitor that
reads the plant's contact results at every plant step (1 ms) and records
every contact between the robot and anything else (see classify_contact).
"""

import copy
from typing import Optional, Sequence

import numpy as np
from pydrake.all import (
    AbstractValue,
    AddMultibodyPlant,
    BodyIndex,
    ContactResults,
    DiagramBuilder,
    EventStatus,
    JointActuatorIndex,
    LeafSystem,
    MeshcatVisualizer,
    MultibodyPlantConfig,
    Parser,
    PdControllerGains,
    PiecewisePolynomial,
    Rgba,
    TrajectorySource,
    VectorLogSink,
)

from wimp import scene

BASE_XY_GAINS = PdControllerGains(p=8000.0, d=1600.0)
BASE_YAW_GAINS = PdControllerGains(p=3000.0, d=400.0)
ARM_GAINS = PdControllerGains(p=1000.0, d=100.0)
# Closing the fingers past the object makes the PD act as a force
# controller: squeeze ~ p * (penetration of the setpoint) = 800 * 0.034 ~ 27 N.
GRIPPER_GAINS = PdControllerGains(p=800.0, d=10.0)

GRIPPER_OPEN = np.array([-scene.GRIPPER_OPEN, scene.GRIPPER_OPEN])
GRIPPER_CLOSED = np.array([0.0, 0.0])


# ---------------------------------------------------------------- trajectories
def hold(q, duration) -> PiecewisePolynomial:
    q = np.asarray(q, float).reshape(-1, 1)
    return PiecewisePolynomial.ZeroOrderHold([0.0, duration], np.hstack([q, q]))


def smooth_samples(samples: Sequence[np.ndarray], dt: float) -> PiecewisePolynomial:
    """Dense samples (e.g. from diff IK) -> C2 cubic spline, zero end velocity."""
    Q = np.array(samples).T
    t = np.arange(Q.shape[1]) * dt
    z = np.zeros((Q.shape[0], 1))
    return PiecewisePolynomial.CubicWithContinuousSecondDerivatives(t, Q, z, z)


def ramp(q0, q1, duration) -> PiecewisePolynomial:
    Q = np.column_stack([q0, q1])
    return PiecewisePolynomial.CubicHermite([0.0, duration], Q, np.zeros_like(Q))


def concat(segments: Sequence[PiecewisePolynomial]) -> PiecewisePolynomial:
    out = None
    for seg in segments:
        seg = copy.copy(seg)
        if out is None:
            seg.shiftRight(-seg.start_time())
            out = seg
        else:
            seg.shiftRight(out.end_time() - seg.start_time())
            out.ConcatenateInTime(seg)
    return out


def concat_base(segments: Sequence[PiecewisePolynomial], tol: float = 1e-3) -> PiecewisePolynomial:
    """concat() for base (x, y, yaw) trajectories, keeping yaw continuous (K-2).

    The yaw joint is continuous, so yaw and yaw + 2 pi k are the same pose,
    but the yaw PD tracks the number: a segment planned from a pose whose
    yaw is written differently from where the previous segment ended (e.g.
    a parking pose with yaw in [-pi, pi] after the search unwound the yaw to
    -14.9 rad) made the reference jump by 4 pi, and the PD spun the base at
    up to ~50 rad/s. Each segment is shifted by the multiple of 2 pi that
    makes it start where the previous one ended. Any other gap larger than
    tol (m or rad) is a planning bug and raises ValueError.
    """
    out = []
    prev_end = None
    for seg in segments:
        start = seg.value(seg.start_time()).ravel()
        if prev_end is not None:
            k = np.round((prev_end[2] - start[2]) / (2 * np.pi))
            if k != 0:
                offset = np.zeros((len(start), 1))
                offset[2, 0] = 2 * np.pi * k
                n = seg.get_number_of_segments() + 1
                seg = seg + PiecewisePolynomial.ZeroOrderHold(
                    seg.get_segment_times(), np.tile(offset, (1, n)))
                start = seg.value(seg.start_time()).ravel()
            gap = np.abs(start - prev_end)
            if np.max(gap) > tol:
                raise ValueError(
                    f"base trajectory segment starts at {np.round(start, 4)} but the "
                    f"previous one ends at {np.round(prev_end, 4)}")
        prev_end = seg.value(seg.end_time()).ravel()
        out.append(seg)
    return concat(out)


# ------------------------------------------------------------ contacts (D-026)
# Phases in which the gripper may touch the phone (the intended grasp). In
# every other phase a gripper-phone contact is a collision (e.g. the stowed
# gripper knocking the phone during search). Provisional, needs team
# confirmation (D-026): the decision says "gripper-phone excluded" without a
# phase; alternatives: exclude it in every phase, or only from the moment
# the fingers start closing.
GRASP_CONTACT_PHASES = ("grasp", "lift")


def classify_contact(kind_a: str, kind_b: str, phase: str) -> str:
    """What a contact between two bodies means for D-026.

    kinds: "gripper" (WSG bodies, part of the robot), "robot" (base, arm,
    camera), "phone", "env" (room, furniture, anything else).
    Returns "collision" (robot vs environment, robot vs phone, or gripper vs
    phone outside GRASP_CONTACT_PHASES), "grasp" (gripper vs phone during
    grasp / lift: allowed), "self" (robot vs robot: logged, not a D-026
    collision) or "ignored" (no robot body: e.g. phone on its support).

    Provisional, needs team confirmation (D-026): self-contacts do not fail a
    trial, and any contact counts, with no force or duration threshold
    (alternative: ignore contacts below ~1 N or shorter than ~10 ms).
    """
    robot = ("robot", "gripper")
    a_robot, b_robot = kind_a in robot, kind_b in robot
    if not (a_robot or b_robot):
        return "ignored"
    if a_robot and b_robot:
        return "self"
    other = kind_b if a_robot else kind_a
    own = kind_a if a_robot else kind_b
    if other == "phone" and own == "gripper" and phase in GRASP_CONTACT_PHASES:
        return "grasp"
    return "collision"


def phase_at(phases, t: float) -> str:
    """Name of the phase containing time t; phases = [(name, t_start, t_end)]
    in order (the last phase also holds every later time)."""
    if not phases:
        return "all"
    for name, t0, t1 in phases:
        if t < t1:
            return name
    return phases[-1][0]


class ContactMonitor(LeafSystem):
    """Samples the plant's contact results every ``period`` (the plant step,
    so a contact that lasts one step is still seen) and accumulates, per body
    pair, its D-026 class, first / last time, number of steps in contact,
    deepest penetration and largest contact force (the pair's total over its
    contact points at one step). Point and hydroelastic contacts are both
    read. A pair with several contact points at one step (e.g. box on box)
    counts once for that step."""

    def __init__(self, plant, scene_graph, period: float, phases=None):
        LeafSystem.__init__(self)
        self._plant = plant
        self._inspector = scene_graph.model_inspector()
        self.phases = list(phases or [])
        self._port = self.DeclareAbstractInputPort(
            "contact_results", AbstractValue.Make(ContactResults()))
        self.DeclarePeriodicPublishEvent(period, 0.0, self._sample)
        robot = {int(plant.GetModelInstanceByName(n)) for n in scene.ROBOT_INSTANCES}
        gripper = int(plant.GetModelInstanceByName(scene.GRIPPER_INSTANCE))
        phone = int(plant.GetModelInstanceByName("phone"))
        self._kind, self._name = {}, {}
        for i in range(plant.num_bodies()):
            body = plant.get_body(BodyIndex(i))
            inst = body.model_instance()
            kind = ("gripper" if int(inst) == gripper else "robot" if int(inst) in robot
                    else "phone" if int(inst) == phone else "env")
            self._kind[int(body.index())] = kind
            self._name[int(body.index())] = (
                f"{plant.GetModelInstanceName(inst)}::{body.name()}")
        self.pairs = {}               # (name_a, name_b) -> record
        self.samples = 0
        self.collision_steps = 0
        self.self_steps = 0
        self.ignored = 0              # contacts without a robot body (phone on its support)
        self.first_collision = None   # record of the first collision
        self.first_grasp_contact_t = None

    def _body_of_geometry(self, geometry_id):
        return int(self._plant.GetBodyFromFrameId(
            self._inspector.GetFrameId(geometry_id)).index())

    def _contacts(self, results):
        for i in range(results.num_point_pair_contacts()):
            info = results.point_pair_contact_info(i)
            yield (int(info.bodyA_index()), int(info.bodyB_index()),
                   float(info.point_pair().depth), float(np.linalg.norm(info.contact_force())))
        for i in range(results.num_hydroelastic_contacts()):
            info = results.hydroelastic_contact_info(i)
            surface = info.contact_surface()
            yield (self._body_of_geometry(surface.id_M()), self._body_of_geometry(surface.id_N()),
                   float("nan"), float(np.linalg.norm(info.F_Ac_W().translational())))

    def _sample(self, context):
        t = float(context.get_time())
        results = self._port.Eval(context)
        self.samples += 1
        phase = phase_at(self.phases, t)
        collided = selfc = False
        # Group this step's contact points by body pair (a pair can touch at
        # several points at once): one step per pair, its total force.
        now = {}
        for a, b, depth, force in self._contacts(results):
            cls = classify_contact(self._kind[a], self._kind[b], phase)
            if cls == "ignored":
                self.ignored += 1
                continue
            names = tuple(sorted((self._name[a], self._name[b])))
            cur = now.setdefault(names, dict(cls=cls, depth=0.0, force=0.0))
            if np.isfinite(depth):
                cur["depth"] = max(cur["depth"], depth)
            cur["force"] += force
        for names, cur in now.items():
            cls = cur["cls"]
            rec = self.pairs.get(names)
            if rec is None:
                rec = self.pairs[names] = dict(
                    pair=f"{names[0]} vs {names[1]}", cls=cls, phase=phase,
                    first_t=t, last_t=t, steps=0, max_depth_m=0.0, max_force_n=0.0,
                    classes={})
            rec["last_t"] = t
            rec["steps"] += 1
            rec["classes"][cls] = rec["classes"].get(cls, 0) + 1
            if cls == "collision" and rec["cls"] != "collision":
                # e.g. gripper-phone first in grasp, later outside it
                rec["cls"], rec["phase"] = "collision", phase
            rec["max_depth_m"] = max(rec["max_depth_m"], cur["depth"])
            rec["max_force_n"] = max(rec["max_force_n"], cur["force"])
            if cls == "collision":
                collided = True
                if self.first_collision is None:
                    self.first_collision = dict(pair=rec["pair"], phase=phase, t=t)
            elif cls == "self":
                selfc = True
            elif cls == "grasp" and self.first_grasp_contact_t is None:
                self.first_grasp_contact_t = t
        self.collision_steps += collided
        self.self_steps += selfc
        return EventStatus.Succeeded()

    def summary(self) -> dict:
        """D-026 fields of the trial metrics plus every pair (raw log)."""
        collisions = [r for r in self.pairs.values() if r["cls"] == "collision"]
        first = self.first_collision
        return dict(
            collision_free=self.first_collision is None,
            first_collision_pair=None if first is None else first["pair"],
            first_collision_phase=None if first is None else first["phase"],
            first_collision_time_s=None if first is None else round(first["t"], 4),
            collision_pairs=len(collisions),
            collision_steps=int(self.collision_steps),
            self_contact_steps=int(self.self_steps),
            gripper_phone_contact=self.first_grasp_contact_t is not None,
            contact_samples=int(self.samples),
            ignored_contacts=int(self.ignored),
            pairs=sorted(({**r, "first_t": round(r["first_t"], 4),
                           "last_t": round(r["last_t"], 4)} for r in self.pairs.values()),
                         key=lambda r: r["first_t"]),
            phases=[(n, round(a, 4), round(b, 4)) for n, a, b in self.phases],
        )


# ---------------------------------------------------------------- diagram
def build_sim(meshcat, base_traj, arm_traj, gripper_traj, time_step=0.001, phone_pose=None,
              monitor_contacts: bool = False, phases=None, layout=None):
    """Simulation diagram tracking the three reference trajectories.

    ``meshcat=None``: no visualizer (trial runs; the returned visualizer is
    None). The robot starts where ``base_traj`` starts (any start pose,
    D-032.4), with the arm stowed and the gripper open. ``monitor_contacts``
    adds a ContactMonitor (D-026) as ``loggers["contacts"]``; ``phases`` =
    [(name, t_start, t_end)] names the phase of each contact.
    """
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlant(
        # "similar" (a SAP-family solver, so joint PD control still works):
        # plain "sap" let the light phone settle ~8 mm into the table even
        # with an explicit point-contact stiffness. See D-007.
        MultibodyPlantConfig(time_step=time_step, discrete_contact_approximation="similar"),
        builder,
    )
    base_start = np.asarray(base_traj.value(base_traj.start_time()), float).ravel()
    scene.load_scene(Parser(plant), base_start=tuple(base_start[:3]), phone_pose=phone_pose,
                     layout=layout)
    base = plant.GetModelInstanceByName(scene.BASE_INSTANCE)
    arm = plant.GetModelInstanceByName(scene.ARM_INSTANCE)
    wsg = plant.GetModelInstanceByName(scene.GRIPPER_INSTANCE)
    phone = plant.GetModelInstanceByName("phone")

    for inst in scene.robot_instances(plant):
        plant.set_gravity_enabled(inst, False)
    # (GetJointActuatorIndices(model) is empty before Finalize, so loop over all.)
    for i in range(plant.num_actuators()):
        act = plant.get_mutable_joint_actuator(JointActuatorIndex(i))
        inst = act.model_instance()
        if inst == base:
            g = BASE_YAW_GAINS if act.joint().name() == "yaw_joint" else BASE_XY_GAINS
        elif inst == arm:
            g = ARM_GAINS
        elif inst == wsg:
            g = GRIPPER_GAINS
        else:
            continue
        act.set_controller_gains(g)
    plant.Finalize()

    for inst, traj in [(base, base_traj), (arm, arm_traj), (wsg, gripper_traj)]:
        src = builder.AddSystem(TrajectorySource(traj, output_derivative_order=1))
        builder.Connect(src.get_output_port(), plant.get_desired_state_input_port(inst))

    loggers = {}
    for name, inst in [("base", base), ("arm", arm), ("phone", phone), ("wsg", wsg)]:
        log = builder.AddSystem(VectorLogSink(plant.num_multibody_states(inst)))
        builder.Connect(plant.get_state_output_port(inst), log.get_input_port())
        loggers[name] = log
    if monitor_contacts:
        monitor = builder.AddSystem(ContactMonitor(plant, scene_graph, time_step, phases))
        builder.Connect(plant.get_contact_results_output_port(), monitor.get_input_port(0))
        loggers["contacts"] = monitor

    visualizer = (MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)
                  if meshcat is not None else None)
    return builder.Build(), plant, visualizer, loggers


def draw_polyline(meshcat, path, name, z, width, rgba: Rgba):
    pts = np.array([[q[0], q[1], z] for q in path]).T
    meshcat.SetLine(name, pts, width, rgba)
