"""The populations a design plan can be drawn from, by name.

``default`` is the population of Generate_Parameterized_Dataset (RANGES and its cap), unchanged. ``next_dataset_geometry_v1``
holds the ranges decided for the next dataset (user decisions 2026-12-01, 2026-12-04 for the cap and 2026-12-07 for 15
stories): shorter typical stories, and a ground story from the typical height up to 1.5 times it and at most 20 ft.

``next_dataset_v1`` is the same geometry on the hazard sites decided 2026-12-01 for the next dataset: Category D low, D high and
E in equal shares, without Category C. The stronger site ``sdc_e_near`` stays out until a pilot at Category E shows it is worth
adding. The other populations keep the sites of Generate_Parameterized_Dataset.SEISMIC_SITES.

The 0.5 ft step of the ground story height is the existing length grid, proposed 2026-12-21 and not yet decided.
"""
from dataclasses import dataclass, field, replace

import Generate_Parameterized_Dataset as generation

DEFAULT_POPULATION = "default"
NEXT_DATASET = "next_dataset_geometry_v1"
NEXT_DATASET_SITES = "next_dataset_v1"                 # NEXT_DATASET on its own hazard sites
POPULATION_IDS = (DEFAULT_POPULATION, NEXT_DATASET, NEXT_DATASET_SITES)
GROUND = "ground_story_height_ft"                      # the case key of a ground story with its own height


def _half_foot(low_ft, high_ft):
    return tuple(tick / 2 for tick in range(round(2 * low_ft), round(2 * high_ft) + 1))


@dataclass(frozen=True)
class Population:
    id: str
    basis: str
    ranges: dict = field(hash=False)
    max_height_to_width_ratio: float
    cap_decision: str
    ground_story_max_ratio: float = 1.0                # 1: every story has one height
    ground_story_max_ft: float = None
    seismic_sites: tuple = field(default_factory=lambda: tuple(generation.SEISMIC_SITES))

    @property
    def has_ground_story(self):
        return self.ground_story_max_ratio > 1.0

    def ground_story_levels(self, story_height_ft):
        """The ground story heights allowed over one typical story height, shortest first."""
        step = generation.GEOMETRY_INCREMENT_FT
        limit = min(self.ground_story_max_ratio * story_height_ft, self.ground_story_max_ft)
        return tuple(story_height_ft + step * k for k in range(int((limit - story_height_ft) / step + 1e-9) + 1))

    def ground_story_table(self):
        """{typical height: its ground story heights}, for a plan's record."""
        return {f"{typical:g}": list(self.ground_story_levels(typical)) for typical in self.ranges["story_height_ft"]}

    def ground_story_problems(self, case):
        """What is wrong with a case's ground story height, as text; an empty list when nothing is."""
        ground = case.get(GROUND)
        if not self.has_ground_story:
            return [] if ground is None else [f"{GROUND} = {ground} ft: this population has one story height per building"]
        if isinstance(ground, bool) or not isinstance(ground, (int, float)):
            return [f"{GROUND} must be a number, got {ground!r}"]
        allowed = self.ground_story_levels(case["story_height_ft"])
        return [] if float(ground) in allowed else [f"{GROUND} = {ground} ft is not a level over a {case['story_height_ft']} ft "
                                                    f"typical story ({allowed[0]}..{allowed[-1]} ft in 0.5 ft steps)"]

    def height_ft(self, case):
        typical = float(case["story_height_ft"])
        return case["num_floor"] * typical + (float(case.get(GROUND) or typical) - typical)

    def height_to_width_ratio(self, case):
        """Building height over the least plan dimension."""
        width = min(case["num_bay_x"] * float(case["bay_x_width_ft"]), case["num_bay_y"] * float(case["bay_y_width_ft"]))
        if width <= 0.0:
            raise ValueError("A plan dimension must be positive.")
        return self.height_ft(case) / width

    def admissible(self, case):
        """Whether a case is a member: every value a level, the ground story allowed, the height ratio within the cap."""
        for key, levels in self.ranges.items():
            if (key.startswith("num_") and type(case[key]) is not int) or float(case[key]) not in [float(v) for v in levels]:
                return False
        return not self.ground_story_problems(case) and (
            self.height_to_width_ratio(case) <= self.max_height_to_width_ratio + 1e-12)

    def manifest_block(self):
        """What a manifest's design basis adds for a population other than the default."""
        return {} if self.id == DEFAULT_POPULATION else {
            "population": self.id, "ground_story": {"max_ratio_to_typical": self.ground_story_max_ratio,
                                                    "max_ft": self.ground_story_max_ft},
            **({} if self.seismic_sites == tuple(generation.SEISMIC_SITES) else {"seismic_sites": list(self.seismic_sites)})}


def default_population():
    """The population of Generate_Parameterized_Dataset as it is now."""
    return Population(DEFAULT_POPULATION, generation.POPULATION_BASIS, generation.RANGES,
                      generation.MAX_HEIGHT_TO_WIDTH_RATIO, "2026-10-14")


def population_named(population_id):
    if population_id == DEFAULT_POPULATION:
        return default_population()
    if population_id == NEXT_DATASET:
        return Population(
            NEXT_DATASET, "geometry_bays3_6_floors3_15_18_30ft_typical_11_14ft_ground_to_1p5_max_20ft_half_foot_steps_"
                          "aspect_le_2p5_20261207",
            {"num_bay_x": tuple(range(3, 7)), "num_bay_y": tuple(range(3, 7)), "num_floor": tuple(range(3, 16)),
             "story_height_ft": _half_foot(11, 14), "bay_x_width_ft": _half_foot(18, 30), "bay_y_width_ft": _half_foot(18, 30)},
            2.5, "2026-12-04", 1.5, 20.0)
    if population_id == NEXT_DATASET_SITES:
        geometry = population_named(NEXT_DATASET)
        return replace(geometry, id=NEXT_DATASET_SITES, basis=geometry.basis + "_sites_d_low_d_high_e_equal_20261201",
                       seismic_sites=("sdc_d_low", "sdc_d_high", "sdc_e"))
    raise ValueError(f"Unknown geometry population {population_id!r}; known: {POPULATION_IDS}")


def population_of_manifest(manifest):
    """The population a manifest declares in its design basis; a manifest that names none is of the default one."""
    return population_named((manifest.get("design_basis") or {}).get("population", DEFAULT_POPULATION))
