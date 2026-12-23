"""Separate experimental entry point; never emits a production design record.

Two engines: ``heuristic_v2`` (the existing iterative genetic search, Design.Genetic_Search.search, unchanged and the
default) and ``generation_v3`` (the bounded serial generation controller, Design.Genetic_Generation: six mutation
operators on normalized diagnostics, versioned population selection, accepted-design registry, checkpoint/resume).

``--beam-rho-practical-max`` sets the run's practical beam face steel ratio ceiling (RebarConfig.rho_beam_practical_max,
default 0.015) up to the authorized Design.Config.BEAM_PRACTICAL_RATIO_AUTHORIZED_MAX, never above; the request records
it (design_config_overrides) and it enters the evaluation identity, so the basis, the cache and a resume follow it.
generation_v3 declares its proposal policies (--guided-selection, --beam-jumps and their parameters) in the request's
generation_config and its basis (proposal_policy); the defaults are the earlier rules. --guided-selection
severity_preferred_jumps_v1 (with --beam-jumps demand_sized_v1) gives --preferred-share of the guided draws to the
severe screened demand-sized proposals (failures at --preferred-severe-utilization and above);
severity_preferred_jumps_v2 scales that share by the failure weight the pool addresses. --drift-jumps
stiffness_sized_v1 lets H5 add a larger catalog step for a severe drift or stability failure. --selection-policy
seisframe_ga_selection_v3 compares candidates on their failure families (lower bounds where evidence is missing),
keeps an elite and draws parents by rank (Design.Genetic_Population); v2, the earlier rule, is the default.

``--design-evidence PROFILE.json`` loads the run's design-evidence profile (Design.Design_Evidence_Profile, schema
design_evidence_profile_v1; tools/genetic_design_search/evidence_profiles/README.md): a slab refinement plan and the
engineering slab-action assertions, apart, with provenance, review and declared scope. It is validated and checked
against the run's case, profile, geometry, slab materials, loads and slab policy before anything is evaluated, and
its plan must resolve on the seed's floors; the configuration it implies enters the evaluation identity, its summary
(identity sha256 included, with the seed's plan resolution) the request (``design_evidence``), and its id, kind, review
status, asserted flag and identity sha256 the generation_v3 basis, so the cache, the registry and a resume follow it.
Without it the run keeps the unreviewed
defaults (single-mesh slab actions, nothing asserted). --plan-only prints the request with the profile's summary.

``--design-objective staged_design_objective_v1`` (generation_v3 with --grouping system_three_story_corner_v1;
Design.Genetic_Objective) keeps the first accepted design and goes on: the strong-column and axial targets, then the
practical alternatives around the designs that meet them, until the sweep is complete or a limit is reached. Its limits
default to 128 evaluations, 42 generations and 86400 s, with a saved comparison at 96 evaluations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

RC_DIR = Path(__file__).resolve().parents[2]
for path in (RC_DIR, RC_DIR / "Data_Generation"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from Design import ACI_Edition as aci

ENGINES = ("heuristic_v2", "generation_v3")
# Options of one engine only: None means "not given", so the other engine can refuse it. The generation_v3 names
# are chosen so that no heuristic_v2 option, full or abbreviated as the earlier runner accepted it, changes meaning.
V2_ONLY = {"heuristic_probability": .75, "crossover_probability": .8, "random_jump_probability": .2,
           "max_proposals_per_evaluation": 30}
V3_ONLY = {"offspring_per_generation": None, "proposal_budget": 400, "max_wall_seconds": None,
           "initialization": "seed_r1_neighbors_v1", "initialization_evaluations": 3, "guided_probability": .75,
           "max_exploration_evaluations": 4, "max_stagnant_generations": 3, "max_attempts_per_child": 30,
           "target_accepted": None, "target_distinct_profiles": None, "diversity_view_size": 8,
           "evaluation_error_limit": 2, "guided_selection": "uniform_operator_v1", "severity_floor": .2,
           "severity_cap": 1.0, "categorical_weight": .5, "beam_jumps": "local_frontier_v1", "jump_target_dcr": .85,
           "jump_max_sections": 8, "jump_max_seconds": 15.0, "jump_partial_tolerance": .02, "jump_min_gain": .02,
           "preferred_severe_utilization": 1.25, "preferred_share": .80, "drift_jumps": "none",
           "selection_policy": "seisframe_ga_selection_v2", "cycle_repair": "none", "joint_route": "core_only",
           "beam_companion": "none", "column_order": "both_offered_v1", "weak_story": "none", "design_objective": "none",
           "objective_corner_cap": 2.0, "objective_reinforcement": "upper", "objective_checkpoint": 96}
# The per-design limits agreed on 2026-12-15 for a run under a design objective; a given option replaces its own.
OBJECTIVE_LIMITS = {"max_evaluations": 128, "max_generations": 42, "max_wall_seconds": 86400.0}
EXIT_ERROR_BOUND = 3                      # generation_v3 stopped at its evaluation-error bound (see the first error)


def parser():
    from Design.SMRF_Staggered_Laps import CHOICES as LAP_CHOICES, METHOD as STAGGERED_LAPS
    from Design.Story_Strength_Choice import METHODS as TOP_COLUMN_BARS
    from Design.Grouped_Runner import GROUPINGS, DEFAULT_GROUPING
    from Design.Genetic_Generation import INITIALIZATION_POLICIES
    from Design.Genetic_Jumps import POLICIES as JUMP_POLICIES
    from Design.Genetic_Operators import DRIFT_POLICIES, SELECTION_POLICIES
    from Design.Genetic_Population import SELECTION_POLICIES as SURVIVAL_POLICIES
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--engine", choices=ENGINES, default="heuristic_v2")
    result.add_argument("--aci-edition", choices=aci.EDITIONS, default=aci.LEGACY,
                        help="Concrete checks. Use 318-25 for the redesign pilot with US errata 2026-09-24. "
                             "Default 318-19 preserves the historical methodology.")
    result.add_argument("--slab-placement", choices=(aci.LOCAL_PLACEMENT,), default=None,
                        help="Allow locally repositioned and supplemental continuous slab bars on the 318-25 grouped path.")
    result.add_argument("--beam-laps", choices=(STAGGERED_LAPS,), default=None,
                        help="Stagger the beam laps along the span on the 318-25 grouped path. Default: the current laps.")
    result.add_argument("--beam-lap-choice", action="append", choices=tuple(LAP_CHOICES), default=None, metavar="CHOICE",
                        help="An open code reading the staggered laps may use, one per flag; every one is off by default: "
                             + "; ".join(f"{name} ({text})" for name, text in LAP_CHOICES.items()).replace("%", "%%"))
    result.add_argument("--top-column-bars", choices=TOP_COLUMN_BARS, default=None,
                        help="Choose the bars of the top frame columns with the strength of the story below the top in view "
                             "(ASCE 7-22 12.3.3; meant for Seismic Design Categories E and F). Default: the choice does not read it.")
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="Existing screening manifest")
    source.add_argument("--case-file", type=Path, help="JSON object describing one case")
    result.add_argument("--case-id", help="Required with --manifest")
    result.add_argument("--profile", help="Optional explicit analysis profile with --case-file")
    result.add_argument("--grouping", choices=GROUPINGS, default=DEFAULT_GROUPING)
    result.add_argument("--seed-column", nargs=3, type=float, required=True, metavar=("B", "H", "FC"))
    result.add_argument("--seed-beam", nargs=3, type=float, required=True, metavar=("B", "H", "FC"))
    result.add_argument("--seed-gravity-column", nargs=2, type=float, default=None, metavar=("B", "H"),
                        help="the starting section of the gravity columns of a two-system grouping (default: the "
                             "frame's --seed-column size); a size only, the gravity grade starts on its own ladder; "
                             "never larger than the frame's")
    result.add_argument("--seed-gravity-beam", nargs=2, type=float, default=None, metavar=("B", "H"),
                        help="the starting section of the gravity beams of a two-system grouping (default: the frame's "
                             "--seed-beam size); never wider or deeper than the frame's")
    result.add_argument("--gravity-joint-basis", choices=("table_18_8_4_3_row_v1", "chapter_15_table_v1"), default=None,
                        help="the strength coefficient of a joint direction outside the seismic force-resisting system "
                             "(CapacityPolicy.gravity_joint_strength_basis): table_18_8_4_3_row_v1 (default: the special "
                             "moment frame row of the same joint, the earlier rule) or chapter_15_table_v1 (the Chapter "
                             "15 table's own coefficient)")
    result.add_argument("--concrete-grades", choices=("role_concrete_grades_v1", "role_concrete_grades_v2"), default=None,
                        help="the concrete grade policy (Design.Concrete_Grades): role_concrete_grades_v1 (default: "
                             "special-frame columns 6-10 ksi, beams 5, 6, 8 ksi, gravity columns 5-7 ksi) or "
                             "role_concrete_grades_v2 (columns 6-10 ksi, one grade per floor on 6-8 ksi, gravity "
                             "columns 4-8 ksi; the beam seed must then be on the 6-8 ksi ladder)")
    result.add_argument("--population-size", type=int, default=None, help="heuristic_v2: 8; generation_v3: 4")
    result.add_argument("--max-evaluations", type=int, default=None, help="24; 128 under a design objective")
    result.add_argument("--max-generations", type=int, default=None,
                        help="heuristic_v2: offspring generations after the initial population (10); generation_v3: 6")
    result.add_argument("--random-seed", type=int, default=20261030)
    result.add_argument("--heuristic-probability", type=float, default=None, help="heuristic_v2 only (0.75)")
    result.add_argument("--crossover-probability", type=float, default=None, help="heuristic_v2 only (0.8)")
    result.add_argument("--random-jump-probability", type=float, default=None, help="heuristic_v2 only (0.2)")
    result.add_argument("--max-proposals-per-evaluation", type=int, default=None, help="heuristic_v2 only (30)")
    result.add_argument("--offspring-per-generation", type=int, default=None, help="generation_v3: default the population size")
    result.add_argument("--proposal-budget", type=int, default=None, help="generation_v3: every proposal attempt (400)")
    result.add_argument("--max-wall-seconds", type=float, default=None,
                        help="generation_v3: cumulative, checked between steps (an evaluation in progress finishes)")
    result.add_argument("--initialization", choices=INITIALIZATION_POLICIES, default=None,
                        help="generation_v3 (seed_r1_neighbors_v1)")
    result.add_argument("--initialization-evaluations", type=int, default=None, help="generation_v3: draws after the seed (3)")
    result.add_argument("--guided-probability", type=float, default=None, help="generation_v3 (0.75)")
    result.add_argument("--max-exploration-evaluations", type=int, default=None,
                        help="generation_v3: exploration evaluations over the whole run while no parent is eligible; "
                             "no-op, duplicate and cache-hit draws are not counted (4)")
    result.add_argument("--max-stagnant-generations", type=int, default=None, help="generation_v3 (3)")
    result.add_argument("--max-attempts-per-child", type=int, default=None, help="generation_v3 (30)")
    result.add_argument("--target-accepted", type=int, default=None,
                        help="generation_v3: stop at this many distinct code-accepted realized designs")
    result.add_argument("--target-distinct-profiles", type=int, default=None,
                        help="generation_v3: stop at this many distinct accepted section profiles")
    result.add_argument("--diversity-view-size", type=int, default=None, help="generation_v3 (8)")
    result.add_argument("--evaluation-error-limit", type=int, default=None,
                        help="generation_v3: stop at this many evaluation exceptions, raised by the evaluator or in "
                             "processing its result (2)")
    result.add_argument("--beam-rho-practical-max", type=float, default=None,
                        help="the run's practical beam face steel ratio ceiling (RebarConfig.rho_beam_practical_max, "
                             "default 0.015; at most the authorized 0.0175; the 18.6.3.1 limit governs when lower)")
    result.add_argument("--beam-min-rho-margin", type=float, default=None,
                        help="the margin added to the 9.6.1.2 minimum beam face steel ratio for this run (default 0, the "
                             "code minimum; at most 0.005)")
    result.add_argument("--guided-selection", choices=SELECTION_POLICIES, default=None,
                        help="generation_v3: uniform_operator_v1 (the earlier rule, default), severity_weighted_v1, "
                             "severity_preferred_jumps_v1 or severity_preferred_jumps_v2 (v1 with a branch guard)")
    result.add_argument("--severity-floor", type=float, default=None,
                        help="generation_v3, severity_weighted_v1: the least weight of an eligible failure (0.2)")
    result.add_argument("--severity-cap", type=float, default=None,
                        help="generation_v3, severity_weighted_v1: the severity at which a failure's weight reaches 1 (1.0)")
    result.add_argument("--categorical-weight", type=float, default=None,
                        help="generation_v3, severity_weighted_v1: the weight of a failure without a defensible ratio (0.5)")
    result.add_argument("--beam-jumps", choices=JUMP_POLICIES, default=None,
                        help="generation_v3: local_frontier_v1 (the earlier rule, default) or demand_sized_v1")
    result.add_argument("--drift-jumps", choices=DRIFT_POLICIES, default=None,
                        help="generation_v3: none (the one-step H5, default), stiffness_sized_v1 (a bounded larger "
                             "catalog step for a severe drift failure, sized on member stiffness; full evaluation "
                             "decides), stiffness_sized_v2 (v1 plus the concrete grades and the governing row) or "
                             "stiffness_sized_v3 (v2 with the concrete grades held back while the route has a larger section left)")
    result.add_argument("--beam-companion", choices=("none", "scwb_sized_v1"), default=None,
                        help="generation_v3: none (default) or scwb_sized_v1 (a guided size step of a frame beam short "
                             "in flexure takes the columns of its joints with it, sized on the parent's failing ratios)")
    result.add_argument("--selection-policy", choices=SURVIVAL_POLICIES, default=None,
                        help="generation_v3: seisframe_ga_selection_v2 (the earlier rule, default) or "
                             "seisframe_ga_selection_v3 (failure-family quality, elite, rank-weighted parents)")
    result.add_argument("--cycle-repair", choices=("none", "invariant_shortfall_v1"), default=None,
                        help="generation_v3: none (default) or invariant_shortfall_v1 (one bounded repair child of an "
                             "unresolved reinforcement cycle whose tried states share an unmet selection rule)")
    result.add_argument("--joint-route", choices=("core_only", "core_and_column_above_v1", "column_step_removed_v1"),
                        default=None,
                        help="generation_v3: core_only (default), core_and_column_above_v1 (H4 also grows a smaller "
                             "column above the joint core, whose section sets the effective joint area) or "
                             "column_step_removed_v1 (that column takes the core's size and the core's own size "
                             "step is withheld)")
    result.add_argument("--column-order", choices=("both_offered_v1", "grade_first_v1", "grade_first_v2"), default=None,
                        help="generation_v3: both_offered_v1 (default: a failing column is offered its size step and "
                             "its family grade step), grade_first_v1 (the size step is withheld while the family has "
                             "a higher concrete grade left; the drift and stability route is untouched) or "
                             "grade_first_v2 (v1, and a threading blockage at a column short of its own strength "
                             "raises that column's grade before it grows)")
    result.add_argument("--weak-story", choices=("none", "top_columns_down_v1"), default=None,
                        help="generation_v3: none (default) or top_columns_down_v1 (where the story below the top is weaker "
                             "than ASCE 7-22 12.3.3.1 permits, propose the next two smaller sizes of the top frame columns; "
                             "meant for Seismic Design Categories E and F)")
    result.add_argument("--design-objective", choices=("none", "staged_design_objective_v1"), default=None,
                        help="generation_v3: none (default) or staged_design_objective_v1 (keep the first accepted design, "
                             "meet the strong-column and axial targets, then compare practical alternatives; needs "
                             "--grouping system_three_story_corner_v1 and no accepted-design target)")
    result.add_argument("--objective-corner-cap", type=float, default=None,
                        help="generation_v3, design objective: the trial upper limit of the corner strong-column ratio (2.0; "
                             "provisional, a research target and not a code limit)")
    result.add_argument("--objective-reinforcement", choices=("upper", "central", "off"), default=None,
                        help="generation_v3, design objective: the reinforcement preference among designs with equal form "
                             "counts (upper: the excess over the family's P90 steel ratio)")
    result.add_argument("--objective-checkpoint", type=int, default=None,
                        help="generation_v3, design objective: the evaluation count at which its state is saved (96)")
    result.add_argument("--jump-target-dcr", type=float, default=None,
                        help="generation_v3, demand_sized_v1: the DCR a jump is sized to on frozen demand (0.85)")
    result.add_argument("--jump-max-sections", type=int, default=None,
                        help="generation_v3, demand_sized_v1: sections priced per gene, the parent's included (8)")
    result.add_argument("--jump-max-seconds", type=float, default=None,
                        help="generation_v3, demand_sized_v1: screen time per observation, within the wall budget (15)")
    result.add_argument("--jump-partial-tolerance", type=float, default=None,
                        help="generation_v3, demand_sized_v1: a partial option within this DCR of the best (0.02)")
    result.add_argument("--jump-min-gain", type=float, default=None,
                        help="generation_v3, demand_sized_v1: the least DCR gain of a partial option (0.02)")
    result.add_argument("--preferred-severe-utilization", type=float, default=None,
                        help="generation_v3, severity_preferred_jumps_v1: the failure utilization from which its screened "
                             "demand-sized proposals enter the preferred pool (1.25; a search parameter, not a code limit)")
    result.add_argument("--preferred-share", type=float, default=None,
                        help="generation_v3, severity_preferred_jumps_v1: the share of guided draws given to the preferred "
                             "pool when it is not empty (0.80)")
    result.add_argument("--redundancy-basis", default=None,
                        choices=("rho_1_3_every_sdc_v1", "asce7_22_12_3_4_demonstrated_v1"),
                        help="the redundancy basis (DemandPolicy.redundancy_basis): rho_1_3_every_sdc_v1 (default: 1.3 in "
                             "every strength combination and under the drift limit in every SDC) or "
                             "asce7_22_12_3_4_demonstrated_v1 (1.0 by ASCE 7-22 12.3.4.1 or 12.3.4.2 condition 2, which "
                             "each design demonstrates in its demands.redundancy row)")
    result.add_argument("--stability-beta-basis", default=None,
                        choices=("beta_1_0_v1", "asce7_22_12_8_7_story_strength_v1"),
                        help="the stability basis (DemandPolicy.stability_beta_basis): beta_1_0_v1 (default: beta of ASCE "
                             "7-22 12.8.7 taken as 1.0, theta_max 0.10) or asce7_22_12_8_7_story_strength_v1 (beta formed "
                             "for every story and direction from the story shear strength of the final design, not less "
                             "than 1.25 / Omega0)")
    result.add_argument("--drift-force-basis", default=None,
                        choices=("strength_level_elf_v1", "asce7_22_12_8_6_design_model_period_v1"),
                        help="the drift force basis (DemandPolicy.drift_force_basis): strength_level_elf_v1 (default: the "
                             "strength-level ELF forces on the drift runs) or asce7_22_12_8_6_design_model_period_v1 (forces "
                             "from the computed period of the lateral design model, without the Cu Ta limit and the 0.044 "
                             "SDS Ie lower bound, ASCE 7-22 12.8.6.1 and 12.8.6.2)")
    result.add_argument("--drift-period-factor", type=float, default=None,
                        help="the factor on that computed period (DemandPolicy.drift_period_factor), in (0, 1]: 1.0 by "
                             "default, 0.85 as the commentary of ASCE 7-22 12.8.6.2 advises; only with the "
                             "design-model-period basis")
    result.add_argument("--lateral-design-basis", default=None,
                        choices=("released_gravity_beams_v1", "perimeter_leaning_gravity_v1"),
                        help="the lateral design basis of a two-system grouping (DemandPolicy.lateral_design_basis): "
                             "released_gravity_beams_v1 (default: interior beams released, interior columns continuous) "
                             "or perimeter_leaning_gravity_v1 (the interior columns released as well: leaning columns, "
                             "so the design analyses credit the gravity system with no lateral stiffness)")
    result.add_argument("--risk-category", default=None, choices=("II", "III"),
                        help="the Risk Category of the run (ASCE 7-22 Table 1.5-1): it fixes Ie (Table 1.5-2) and the story "
                             "drift limit (Table 12.12-1). Default III. The analysis profile must be one declared under "
                             "the category (II: v2_nonlinear_flexure_screening_risk_ii_v1)")
    result.add_argument("--design-evidence", type=Path, default=None,
                        help="a design-evidence profile (design_evidence_profile_v1): slab refinement plan and slab-action "
                             "assertions with provenance, review and scope; default: single-mesh, nothing asserted")
    result.add_argument("--resume", action="store_true", help="generation_v3: continue the run in --output-dir")
    result.add_argument("--output-dir", type=Path, help="A new directory (existing ones are refused unless --resume)")
    result.add_argument("--plan-only", action="store_true", help="Validate inputs and print the search space; no solves or files")
    return result


# The risk category of a run that names none: Structure_Parameters' own default (owner decision 2026-10-01).
DEFAULT_RISK_CATEGORY = "III"


def dump(value):
    from Design.Grouped_Design import _json_safe
    return json.dumps(_json_safe(value), indent=2, allow_nan=False) + "\n"


def engine_options(args):
    """Fill the chosen engine's defaults and refuse the other engine's options."""
    own, other = (V2_ONLY, V3_ONLY) if args.engine == "heuristic_v2" else (V3_ONLY, V2_ONLY)
    given = sorted(key for key in other if getattr(args, key, None) is not None)
    if given:
        raise ValueError(f"--{given[0].replace('_', '-')} does not apply to --engine {args.engine}")
    if getattr(args, "resume", False) and args.engine != "generation_v3":
        raise ValueError("--resume applies to --engine generation_v3")
    for key, default in own.items():
        if getattr(args, key, None) is None:
            setattr(args, key, default)
    if args.engine == "generation_v3" and args.design_objective != "none":
        for key, limit in OBJECTIVE_LIMITS.items():
            if getattr(args, key, None) is None:
                setattr(args, key, limit)
    if getattr(args, "max_evaluations", None) is None:
        args.max_evaluations = 24
    if args.population_size is None:
        args.population_size = 8 if args.engine == "heuristic_v2" else 4
    if args.max_generations is None:
        args.max_generations = 10 if args.engine == "heuristic_v2" else 6


def generation_config(args):
    from Design.Genetic_Generation import GenerationConfig

    def option(key):
        value = getattr(args, key, None)
        return V3_ONLY[key] if value is None else value
    config = GenerationConfig(
        random_seed=args.random_seed, population_size=args.population_size,
        offspring_per_generation=(args.population_size if args.offspring_per_generation is None
                                  else args.offspring_per_generation),
        max_generations=args.max_generations, max_evaluations=args.max_evaluations, max_proposals=args.proposal_budget,
        max_wall_seconds=args.max_wall_seconds, initialization_policy=args.initialization,
        initialization_evaluations=args.initialization_evaluations, guided_probability=args.guided_probability,
        max_exploration_evaluations=args.max_exploration_evaluations,
        max_stagnant_generations=args.max_stagnant_generations, max_attempts_per_child=args.max_attempts_per_child,
        target_accepted_designs=args.target_accepted, target_distinct_profiles=args.target_distinct_profiles,
        diversity_view_size=args.diversity_view_size, max_evaluation_errors=args.evaluation_error_limit,
        guided_selection=option("guided_selection"), severity_floor=option("severity_floor"),
        severity_cap=option("severity_cap"), categorical_weight=option("categorical_weight"),
        beam_jump_policy=option("beam_jumps"), beam_jump_target_dcr=option("jump_target_dcr"),
        beam_jump_max_sections=option("jump_max_sections"), beam_jump_max_seconds=option("jump_max_seconds"),
        beam_jump_partial_tolerance=option("jump_partial_tolerance"), beam_jump_min_gain=option("jump_min_gain"),
        preferred_severe_utilization=option("preferred_severe_utilization"), preferred_share=option("preferred_share"),
        drift_jump_policy=option("drift_jumps"), selection_policy=option("selection_policy"),
        cycle_repair_policy=option("cycle_repair"), joint_route_policy=option("joint_route"),
        beam_companion_policy=option("beam_companion"), column_order_policy=option("column_order"),
        weak_story_policy=option("weak_story"),
        design_objective=option("design_objective"), objective_corner_cap=option("objective_corner_cap"),
        objective_reinforcement=option("objective_reinforcement"), objective_checkpoint=option("objective_checkpoint"))
    config.validate()
    return config


def prepare(args):
    with aci.use(getattr(args, "aci_edition", aci.LEGACY)):
        return _prepare(args)


def _prepare(args):
    from Design import Design_Driver as driver, Genetic_Search as ga, Grouped_Record as gr
    from Design.Config import BEAM_PRACTICAL_RATIO_AUTHORIZED_MAX, DesignConfig, with_beam_practical_ratio
    from Design.Screening_Manifest import load_manifest
    from Design.Verify_Designs import configure_case
    from Design.Verification_Integrity import file_sha256
    from Model import Member_Groups as mg

    if not hasattr(args, "engine"):
        args.engine = "heuristic_v2"
    engine_options(args)
    if args.manifest:
        if not args.case_id or args.profile:
            raise ValueError("With --manifest, supply --case-id and use the manifest's profile")
        manifest = load_manifest(args.manifest)
        matching = [c for c in manifest["cases"] if c["case_id"] == args.case_id]
        if len(matching) != 1:
            raise ValueError(f"Expected one manifest case matching {args.case_id!r}")
        case, profile = matching[0], manifest["profile_id"]
        source_path = args.manifest
    else:
        if args.case_id:
            raise ValueError("--case-id is used only with --manifest")
        case = json.loads(args.case_file.read_text(encoding="utf-8-sig"))
        profile, source_path = args.profile, args.case_file
    # The risk category of this run (2026-11-12), set before the analysis profile checks the state it requires and
    # before the configuration is read, so the profile identity and the request identity carry it; a run without the
    # option is explicitly on the default category.
    import Structure_Parameters as _sp_risk
    declared_risk = getattr(args, "risk_category", None)
    _sp_risk.apply_risk_category(DEFAULT_RISK_CATEGORY if declared_risk is None else declared_risk)
    configure_case(case, profile)
    # The concrete grade policy of this run (2026-11-14), set before the seed and the design space are built; a run
    # without the option is explicitly on the default policy.
    from Design import Concrete_Grades as _grades
    declared_grades = getattr(args, "concrete_grades", None)
    _grades.apply_policy(declared_grades)
    # The beam minimum steel margin of this run (2026-11-11), set before the configuration is read so the request
    # identity carries it; a run without the option is explicitly on the code minimum.
    import Structure_Parameters as _sp
    minimum_margin = getattr(args, "beam_min_rho_margin", None)
    _sp.apply_beam_min_rho_margin(0.0 if minimum_margin is None else minimum_margin)
    cfg = DesignConfig.from_structure_parameters()
    ceiling, overrides = getattr(args, "beam_rho_practical_max", None), None
    if minimum_margin:
        overrides = {"rebar.rho_beam_min_margin": {"value": float(minimum_margin), "default": 0.0,
                                                   "authorized_max": _sp.BEAM_MIN_RHO_MARGIN_MAX}}
    if declared_grades is not None and declared_grades != _grades.DEFAULT_POLICY_ID:
        overrides = {**(overrides or {}),
                     "materials.concrete_grade_policy": {"value": declared_grades, "default": _grades.DEFAULT_POLICY_ID}}
    if declared_risk is not None and declared_risk != DEFAULT_RISK_CATEGORY:
        overrides = {**(overrides or {}),
                     "demands.risk_category": {"value": declared_risk, "default": DEFAULT_RISK_CATEGORY}}
    if ceiling is not None:
        # Validated (at most the authorized ceiling) and recorded before the evaluation identity is taken.
        overrides = {**(overrides or {}),
                     "rebar.rho_beam_practical_max": {"value": float(ceiling), "default": cfg.rebar.rho_beam_practical_max,
                                                      "authorized_max": BEAM_PRACTICAL_RATIO_AUTHORIZED_MAX}}
        cfg = with_beam_practical_ratio(cfg, ceiling)
    # The design-evidence profile (2026-11-01): validated, checked against this run's scope and applied before the
    # evaluation identity is taken; without one, the unreviewed defaults are kept and said so.
    from Design import Design_Evidence_Profile as evidence_profile
    if getattr(args, "design_evidence", None) is not None:
        profile_file = evidence_profile.load(args.design_evidence)
        problems = profile_file.scope_problems(case, file_sha256(source_path), profile, cfg)
        if problems:
            raise ValueError("the design-evidence profile does not cover this run: " + "; ".join(problems[:6]))
        cfg = profile_file.apply(cfg)
        design_evidence = profile_file.summary()
    else:
        design_evidence = evidence_profile.default_summary()
    declared_redundancy = getattr(args, "redundancy_basis", None)
    if declared_redundancy is not None and declared_redundancy != cfg.demands.redundancy_basis:
        # Recorded with the run's other configuration overrides, before the evaluation identity is taken.
        from dataclasses import replace as _replace
        overrides = dict(overrides or {})
        overrides["demands.redundancy_basis"] = {"value": declared_redundancy, "default": cfg.demands.redundancy_basis}
        cfg = _replace(cfg, demands=_replace(cfg.demands, redundancy_basis=declared_redundancy))
    declared_stability = getattr(args, "stability_beta_basis", None)
    if declared_stability is not None and declared_stability != cfg.demands.stability_beta_basis:
        # The stability basis of this run (2026-11-12), recorded with the other configuration overrides.
        from dataclasses import replace as _replace_policy
        overrides = dict(overrides or {})
        overrides["demands.stability_beta_basis"] = {"value": declared_stability,
                                                     "default": cfg.demands.stability_beta_basis}
        cfg = _replace_policy(cfg, demands=_replace_policy(cfg.demands, stability_beta_basis=declared_stability))
    declared_joints = getattr(args, "gravity_joint_basis", None)
    if aci.is_2025():
        from Design.SMRF_Capacity_Design import GRAVITY_JOINT_CHAPTER_15_TABLE
        if declared_joints not in (None, GRAVITY_JOINT_CHAPTER_15_TABLE):
            raise ValueError("318-25 requires the Chapter 15 gravity joint basis")
        declared_joints = GRAVITY_JOINT_CHAPTER_15_TABLE
        aci.check_floor_path(cfg)
    if declared_joints is not None and declared_joints != cfg.capacity.gravity_joint_strength_basis:
        # The strength basis of the gravity joint directions of this run (2026-11-14), recorded with the other
        # configuration overrides before the evaluation identity is taken.
        from dataclasses import replace as _replace_capacity
        overrides = dict(overrides or {})
        overrides["capacity.gravity_joint_strength_basis"] = {"value": declared_joints,
                                                              "default": cfg.capacity.gravity_joint_strength_basis}
        cfg = _replace_capacity(cfg, capacity=_replace_capacity(cfg.capacity, gravity_joint_strength_basis=declared_joints))
    declared_forces = getattr(args, "drift_force_basis", None)
    declared_factor = getattr(args, "drift_period_factor", None)
    if (declared_forces is not None and declared_forces != cfg.demands.drift_force_basis) \
            or (declared_factor is not None and declared_factor != cfg.demands.drift_period_factor):
        # The drift force basis of this run (2026-11-13), recorded with the other configuration overrides.
        from dataclasses import replace as _replace_forces
        from Design.SMRF_Demands import drift_period_factor as _checked_factor
        overrides = dict(overrides or {})
        demands_now = cfg.demands
        if declared_forces is not None and declared_forces != demands_now.drift_force_basis:
            overrides["demands.drift_force_basis"] = {"value": declared_forces, "default": demands_now.drift_force_basis}
            demands_now = _replace_forces(demands_now, drift_force_basis=declared_forces)
        if declared_factor is not None and declared_factor != demands_now.drift_period_factor:
            overrides["demands.drift_period_factor"] = {"value": declared_factor,
                                                       "default": demands_now.drift_period_factor}
            demands_now = _replace_forces(demands_now, drift_period_factor=declared_factor)
        _checked_factor(demands_now)               # a factor outside (0, 1], or one without its basis, stops here
        cfg = _replace_forces(cfg, demands=demands_now)
    declared_lateral = getattr(args, "lateral_design_basis", None)
    if declared_lateral is not None and declared_lateral != cfg.demands.lateral_design_basis:
        # The lateral design basis of this run (2026-11-14), recorded with the other configuration overrides.
        from dataclasses import replace as _replace_lateral
        overrides = dict(overrides or {})
        overrides["demands.lateral_design_basis"] = {"value": declared_lateral,
                                                     "default": cfg.demands.lateral_design_basis}
        cfg = _replace_lateral(cfg, demands=_replace_lateral(cfg.demands, lateral_design_basis=declared_lateral))
    if getattr(args, "slab_placement", None) is not None:
        from dataclasses import replace
        overrides = dict(overrides or {})
        overrides["floor_analysis.slab_placement"] = {"value": args.slab_placement, "default": None}
        cfg = replace(cfg, floor_analysis=replace(cfg.floor_analysis, slab_placement=args.slab_placement))
        aci.check_floor_path(cfg)
    lap_method, lap_choices = getattr(args, "beam_laps", None), getattr(args, "beam_lap_choice", None)
    if lap_method is not None or lap_choices:
        # The staggered beam laps and the open choices of this run (2026-12-21), recorded with the other overrides.
        from dataclasses import replace
        from Design.SMRF_Staggered_Laps import CHOICES as LAP_CHOICES
        ordered = tuple(name for name in LAP_CHOICES if name in (lap_choices or ()))
        overrides = dict(overrides or {})
        overrides["capacity.beam_lap_method"] = {"value": lap_method, "default": None}
        overrides["capacity.beam_lap_choices"] = {"value": list(ordered), "default": []}
        cfg = replace(cfg, capacity=replace(cfg.capacity, beam_lap_method=lap_method, beam_lap_choices=ordered))
        aci.check_floor_path(cfg)
    if getattr(args, "top_column_bars", None) is not None:
        # The choice of the top column bars of this run (2026-12-22), recorded with the other overrides.
        from dataclasses import replace
        overrides = dict(overrides or {})
        overrides["rebar.top_column_bars"] = {"value": args.top_column_bars, "default": None}
        cfg = replace(cfg, rebar=replace(cfg.rebar, top_column_bars=args.top_column_bars))
    grouping = mg.default_system_policy(case.get("seismic_site")) if args.grouping == "auto" else args.grouping
    state, seed = gr.seed_from_sections(args.seed_column, args.seed_beam, policy_id=grouping,
                                        gravity_column=getattr(args, "seed_gravity_column", None),
                                        gravity_beam=getattr(args, "seed_gravity_beam", None))
    space = ga.DesignSpace(state)
    if cfg.floor_analysis.slab_refinement is not None:
        # The profile's plan resolved on the seed's own floors (no solve): a plan the slab stage would refuse is refused
        # here, before any evaluation.
        from Design import SMRF_Floor_Sections as floor_sections
        from Design.SMRF_Slab_Refinement import _plan
        seed_plan = []
        with mg.installed(state):
            for sha, sections, served in floor_sections.distinct_floors(floor_sections.by_floor()):
                try:
                    grids, resolution = _plan(driver._slab_geometry(), cfg.floor_analysis.slab_refinement,
                                              sections=sections)
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"the design-evidence profile's slab refinement plan does not resolve on the seed's "
                                     f"floors: {exc}") from exc
                if resolution is not None and resolution.get("status") != "resolved":
                    # Fewer than two affordable levels, or fewer than all four recipe levels when a local extension is
                    # declared: the slab stage would record every such floor unresolved, with no refined evidence, so
                    # the plan is refused before any evaluation.
                    raise ValueError(f"the design-evidence profile's slab refinement plan does not resolve on the seed's "
                                     f"floor set {sha[:12]} (floors {served}): {resolution.get('status')}, "
                                     f"{resolution.get('detail')}")
                seed_plan.append({"floor_sections_sha256": sha, "floors": served, "meshes": len(grids),
                                  "status": "explicit" if resolution is None else resolution["status"],
                                  "levels": None if resolution is None else [
                                      {k: level[k] for k in ("level", "shell_count", "cells_per_bay")}
                                      for level in resolution["resolved_levels"]]})
        design_evidence["seed_plan_resolution"] = seed_plan
    request = {
        "version": ga.VERSION, "experimental": True, "production_accepted": False, "engine": args.engine,
        "case": case, "profile": profile,
        "case_source": {"path": str(source_path.resolve()), "sha256": file_sha256(source_path)},
        "evaluation_identity": driver.design_request_identity(cfg),
        "design_evidence": design_evidence,
        "runner_sha256": file_sha256(Path(__file__)),
        "grouping": mg.policy_of(grouping), "seed": seed, "seed_state": state.to_record(),
    }
    if aci.is_2025():
        request["design_basis"] = aci.basis()
    if overrides is not None:
        request["design_config_overrides"] = overrides
    if args.engine == "heuristic_v2":
        policy = ga.GeneticPolicy(**{key: getattr(args, key) for key in asdict(ga.GeneticPolicy())})
        policy.validate()
        request["policy"] = asdict(policy)            # the existing request layout: policy, genes, probe flag
    request.update(genes=[asdict(gene) for gene in space.genes], probe_assertions=False)
    if args.engine == "generation_v3":
        from Design import Genetic_Generation as gen, Grouped_Design  # noqa: F401 -- loaded before the sources are hashed
        import Structure_Parameters as sp
        config = generation_config(args)
        if config.design_objective != "none":
            from Design import Genetic_Objective
            Genetic_Objective.require_grouping(state.policy_id)
        policy = config
        request.update(version=gen.VERSION, generation_config=asdict(config),
                       basis=generation_basis(request, state, sp, config, cfg), loaded_sources_sha256=loaded_sources())
    request["sha256"] = hashlib.sha256(dump(request).encode("utf-8")).hexdigest()
    return state, cfg, policy, request


def loaded_sources():
    """{repository path: sha256} of every repository module loaded at this point, beyond the folders the evaluation
    identity hashes (Geometry_Overrides, Run_Naming, Data_Generation ...): a resume refuses any edited source."""
    from Design.Verification_Integrity import file_sha256
    rows = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path or not str(path).endswith(".py"):
            continue
        resolved = Path(path).resolve()
        try:
            name = resolved.relative_to(RC_DIR).as_posix()
        except ValueError:
            continue
        if not name.startswith("tests/"):
            rows[name] = file_sha256(resolved)
    return dict(sorted(rows.items()))


def generation_basis(request, state, sp, config=None, cfg=None):
    """The result-affecting evaluation basis of a generation_v3 run (its id keys the cache, registry and diagnostics):
    the evaluator identity (design inputs, configuration and source hashes), evaluation and contract versions, the case
    and profile, the grouping, the seed design and the longitudinal steel grade, the design-evidence profile (its id,
    kind, review status, whether it asserts and its identity sha256; none without one); with ``config``, the proposal
    policy (Genetic_Generation.proposal_policy: selection, beam jumps and the beam steel ratio ceiling they price with)."""
    from Design import Code_Check_Contract as contract, Grouped_Design as gd
    evidence = request.get("design_evidence") or {}
    basis = {"evaluation_identity_sha256": request["evaluation_identity"]["sha256"],
             "evaluation_version": gd.EVALUATION_VERSION, "contract_version": contract.contract_version(),
             "case": request["case"], "profile": request["profile"], "grouping": request["grouping"]["id"],
             "seed_state_identity": state.identity(), "longitudinal_fy_ksi": sp.FY_KSI,
             "design_evidence": {k: evidence.get(k) for k in ("schema", "profile_id", "kind", "review_status", "asserted",
                                                              "identity_sha256", "procedure_status",
                                                              "procedure_identity_sha256")}}
    if aci.is_2025():
        basis["design_basis"] = aci.basis()
    if config is not None:
        from Design import Genetic_Generation as gen
        basis["proposal_policy"] = gen.proposal_policy(config, cfg)
    return basis


def _validate_prepared_basis(request, cfg, engine):
    """Public engine entry points can be called after prepare() has restored the caller's edition."""
    expected = aci.basis() if aci.is_2025() else None
    identity = request.get("evaluation_identity") or {}
    if (request.get("design_basis") != expected or
            (identity.get("policy") or {}).get("design_basis") != expected):
        raise ValueError("The request and evaluation identity must match the selected ACI edition and errata")
    if engine == "generation_v3":
        from Design import Code_Check_Contract as contract
        basis = request.get("basis") or {}
        if (basis.get("design_basis") != expected or
                (aci.is_2025() and (basis.get("contract_version") != contract.contract_version() or
                                    basis.get("evaluation_identity_sha256") != identity.get("sha256")))):
            raise ValueError("The generation basis does not match the selected ACI edition and evaluation identity")
    if aci.is_2025():
        from Design.SMRF_Capacity_Design import GRAVITY_JOINT_CHAPTER_15_TABLE
        aci.check_floor_path(cfg)
        if cfg.capacity.gravity_joint_strength_basis != GRAVITY_JOINT_CHAPTER_15_TABLE:
            raise ValueError("318-25 requires the Chapter 15 gravity joint basis")
        body = {k: v for k, v in request.items() if k != "sha256"}
        if request.get("engine") != engine or hashlib.sha256(dump(body).encode("utf-8")).hexdigest() != request.get("sha256"):
            raise ValueError("The prepared 318-25 request or engine changed before execution")


def run_v2(args, state, cfg, policy, request):
    with aci.use(getattr(args, "aci_edition", aci.LEGACY)):
        _validate_prepared_basis(request, cfg, "heuristic_v2")
        return _run_v2(args, state, cfg, policy, request)


def _run_v2(args, state, cfg, policy, request):
    from Design import Genetic_Search as ga
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "request.json").write_text(dump(request), encoding="utf-8")
    started = time.perf_counter()
    try:
        result = ga.search(state, cfg, policy=policy, log_path=out / "candidates.jsonl")
    except Exception as exc:
        result = {"version": ga.VERSION, "experimental": True, "production_accepted": False,
                  "status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        code = 1
    else:
        result["status"] = "search_complete"
        code = 0
    result.update(request_sha256=request["sha256"], elapsed_seconds=time.perf_counter() - started)
    (out / "result.json").write_text(dump(result), encoding="utf-8")
    print(dump({k: result[k] for k in ("status", "stop", "counts", "outcomes", "error") if k in result}), end="")
    print(f"Experimental evidence saved to {out}")
    return code


def directory_refusal(kind, out):
    """The runner's advice for a directory the controller refuses (Genetic_Generation.RunDirectoryError kinds)."""
    return {
        "has_request": f"{out} already holds this request's run; continue it with --resume (identical command) or "
                       "choose a new --output-dir",
        "has_other_request": f"{out} already holds the run of another request; choose a new --output-dir (a run "
                             "resumes only with identical inputs)",
        "foreign": f"{out} already exists and holds no saved request of this tool; choose a new --output-dir or empty it",
        "no_request": f"{out} holds no saved request, so there is no run to resume; start one without --resume in a "
                      "new or empty --output-dir",
        "request_unreadable": f"{out / 'request.json'} is not a complete request; inspect it (a run is never started "
                              "without its whole request)",
        "request_differs": "the saved request differs from this one (case, profile, sources, seed or configuration); "
                           "a run resumes only with identical inputs",
    }[kind]


def run_v3(args, state, cfg, config, request):
    with aci.use(getattr(args, "aci_edition", aci.LEGACY)):
        _validate_prepared_basis(request, cfg, "generation_v3")
        return _run_v3(args, state, cfg, config, request)


def _run_v3(args, state, cfg, config, request):
    """Exit codes: 0 the search stopped (any stop reason; see result.json), 1 the controller raised (error.json) or
    releasing the lease failed after the run finished (result.json holds the run, no error.json is written),
    EXIT_ERROR_BOUND the search stopped at its evaluation-error bound (the first error is printed).

    The directory checks run twice: here first, so a directory this check refuses gets nothing (not even the lease
    marker), then by the controller under the lease, which decides: the request of a new run is saved only by the
    process that owns the directory, so two launches cannot both claim it."""
    from Design import Genetic_Generation as gen
    out = args.output_dir.resolve()
    # Built (and so validated) before any directory or file exists: a refused configuration leaves nothing behind.
    controller = gen.GenerationRun(state, cfg, config, out, case_id=request["case"].get("case_id"),
                                   basis=request["basis"])

    def advice(kind):
        # A saved request is this one (resume it), another (a new directory) or not a whole request (inspect it): a
        # launch that lost the claim to another request is not told to resume.
        if kind == "has_request":
            saved = gen.request_refusal(out, request["sha256"])
            kind = ("request_unreadable" if saved == "request_unreadable" else
                    "has_other_request" if saved is not None else kind)
        return directory_refusal(kind, out)
    kind = gen.request_refusal(out, request["sha256"]) if args.resume else gen.new_run_refusal(out)
    if kind is not None:
        raise ValueError(advice(kind))
    try:
        if args.resume:
            # A directory whose request was saved but which never reached its first checkpoint starts its run.
            controller.resume(request_sha256=request["sha256"])
        else:
            controller.start(request_text=dump(request))
    except gen.RunDirectoryError as exc:
        raise ValueError(advice(exc.kind)) from exc
    try:
        result = controller.run()
    except Exception as exc:
        # The controller recorded the exception in error.json under its lease (a failure to release the lease after
        # the run finished is reported here only; result.json then holds the finished run).
        print(dump({"status": "error", "error": f"{type(exc).__name__}: {gen.exception_text(exc)}"}), end="")
        return 1
    summary = {"status": "search_stopped", "stop": result["stop"], "counts": {
        k: result["counts"][k] for k in ("evaluations", "proposals", "cache_hits", "noop", "outcomes",
                                         "evaluation_errors")}, "metrics": result["metrics"]}
    code = 0
    if result["stop"]["reason"] == "evaluation_error_bound_reached":
        first = next((r for r in result["views"]["analysis_recovery_queue"] if r["kind"] == "evaluation_exception"), None)
        summary["first_evaluation_error"] = None if first is None else {"id": first["id"], "problems": first["problems"]}
        code = EXIT_ERROR_BOUND
    print(dump(summary), end="")
    print(f"Experimental evidence saved to {out}")
    return code


def run(args):
    with aci.use(getattr(args, "aci_edition", aci.LEGACY)):
        return _run(args)


def _run(args):
    state, cfg, policy, request = prepare(args)
    if args.plan_only:
        print(dump(request), end="")
        return 0
    if args.output_dir is None:
        raise ValueError("--output-dir is required for an experimental run")
    if args.engine == "heuristic_v2":
        return run_v2(args, state, cfg, policy, request)
    return run_v3(args, state, cfg, policy, request)


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        arguments.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
