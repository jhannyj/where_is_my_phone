"""D-027 room descriptions, independent of Drake and the trial method."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np


ROOM_HALF_EXTENT = 5.0
REFERENCE_START = (-3.5, 0.0, 0.0)
LAYOUT_MODES = ("reference", "random")
LAYOUT_VERSION = 1
LAYOUT_STREAM = 71
AISLE_WIDTH = 1.20
WALL_GAP = 1.20
DEFAULT_FURNITURE_COUNT = 6

# Conservative local XY footprint of each SDF, including overhangs.
FURNITURE = {
    "couch": (0.90, 2.00),
    "coffee_table": (0.60, 1.20),
    "tv_shelf": (0.40, 1.60),
    "bookshelf": (0.35, 1.00),
    "floor_lamp": (0.40, 0.40),
    "side_table": (0.52, 0.52),
    "dining_table": (0.90, 1.50),
    "armchair": (0.85, 0.85),
}
ANCHORS = ("couch", "coffee_table", "bookshelf")


@dataclass(frozen=True)
class LayoutConfig:
    furniture_count: int = DEFAULT_FURNITURE_COUNT
    aisle_width: float = AISLE_WIDTH

    def __post_init__(self):
        if self.furniture_count < len(ANCHORS):
            raise ValueError(f"--furniture-count must include the {len(ANCHORS)} anchor pieces")
        if not math.isfinite(self.aisle_width) or self.aisle_width < 0:
            raise ValueError("--aisle-width must be a finite, non-negative distance in metres")
        usable_area = (2 * (ROOM_HALF_EXTENT - WALL_GAP)) ** 2
        smallest_footprint = min(width * depth for width, depth in FURNITURE.values())
        if self.furniture_count * smallest_footprint > usable_area:
            raise ValueError("--furniture-count exceeds the available room area")


def add_layout_args(parser, default):
    parser.add_argument("--layout", choices=LAYOUT_MODES, default=default,
                        help=f"seeded random room or fixed reference room (default {default})")
    parser.add_argument("--furniture-count", type=int,
                        help=f"total furniture pieces in a random room (default {DEFAULT_FURNITURE_COUNT})")
    parser.add_argument("--aisle-width", type=float, metavar="METRES",
                        help=f"minimum gap between furniture footprints (default {AISLE_WIDTH:g} m)")


def parse_layout_config(parser, args):
    if args.layout == "reference":
        if args.furniture_count is not None or args.aisle_width is not None:
            parser.error("--furniture-count and --aisle-width require --layout random")
        return None
    try:
        return LayoutConfig(
            furniture_count=(DEFAULT_FURNITURE_COUNT if args.furniture_count is None
                             else args.furniture_count),
            aisle_width=AISLE_WIDTH if args.aisle_width is None else args.aisle_width,
        )
    except ValueError as error:
        parser.error(str(error))


@dataclass(frozen=True)
class FurniturePlacement:
    name: str
    model: str
    x: float
    y: float
    yaw_deg: int

    def bounds(self):
        width, depth = FURNITURE[self.model]
        if self.yaw_deg % 180 == 90:
            width, depth = depth, width
        return self.x - width / 2, self.x + width / 2, self.y - depth / 2, self.y + depth / 2


@dataclass(frozen=True)
class RoomLayout:
    seed: int
    furniture: tuple[FurniturePlacement, ...]
    config: LayoutConfig

    @property
    def id(self):
        payload = json.dumps([asdict(item) for item in self.furniture], sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return f"random-v{LAYOUT_VERSION}-{digest}"

    def record(self):
        return {"mode": "random", "seed": self.seed, "version": LAYOUT_VERSION,
                "id": self.id, "settings": asdict(self.config),
                "furniture": [asdict(item) for item in self.furniture]}


def reference_record():
    return {"mode": "reference", "id": "reference"}


def _rectangles_separated(a, b, clearance):
    return (a[1] + clearance <= b[0] or b[1] + clearance <= a[0]
            or a[3] + clearance <= b[2] or b[3] + clearance <= a[2])


def random_layout(seed: int, config: LayoutConfig = LayoutConfig()) -> RoomLayout:
    """Place shared anchors, then choose extras from the furniture catalogue.

    Cardinal headings make the rectangular footprint test exact for its
    bounds. Keep a continuous route around each item and space for the
    legacy fixed start. A complete layout is redrawn if placement fails.
    """
    seed = int(seed)
    rng = np.random.default_rng([LAYOUT_STREAM, seed])
    extras = [model for model in FURNITURE if model not in ANCHORS]
    extra_count = config.furniture_count - len(ANCHORS)
    distinct_extras = min(extra_count, len(extras))
    start_x, start_y, _ = REFERENCE_START
    fixed_start_area = (start_x - .55, start_x + .55, start_y - .55, start_y + .55)
    for _ in range(40):
        models = [*ANCHORS, *map(str, rng.choice(extras, size=distinct_extras, replace=False))]
        if extra_count > distinct_extras:
            models.extend(map(str, rng.choice(extras, size=extra_count - distinct_extras)))
        placements = []
        instances = {}
        for model in sorted(models, key=lambda m: -np.prod(FURNITURE[m])):
            instances[model] = instances.get(model, 0) + 1
            number = instances[model]
            name = model if number == 1 else f"{model}_{number}"
            for _ in range(160):
                x, y = (float(v) for v in np.round(rng.uniform(-4.0, 4.0, size=2), 3))
                item = FurniturePlacement(name, model, x, y, int(rng.integers(4)) * 90)
                bounds = item.bounds()
                if max(map(abs, bounds)) > ROOM_HALF_EXTENT - WALL_GAP:
                    continue
                if not _rectangles_separated(bounds, fixed_start_area, .25):
                    continue
                if all(_rectangles_separated(bounds, other.bounds(), config.aisle_width)
                       for other in placements):
                    placements.append(item)
                    break
            else:
                break
        if len(placements) == len(models):
            return RoomLayout(seed, tuple(placements), config)
    raise RuntimeError(f"could not place {config.furniture_count} pieces with "
                       f"{config.aisle_width:g} m aisles for seed {seed}; "
                       "try fewer pieces or a smaller aisle width")
