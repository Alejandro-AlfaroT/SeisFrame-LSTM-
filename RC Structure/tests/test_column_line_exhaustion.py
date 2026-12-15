"""An exhausted SFRS column line has its own diagnostic and reaches its band's size and grade through H2
(2026-11-08). Contract-valid synthetic records on the fixture frame; the exhaustion row is built through the compact
row, as the evaluator saves it, and the line is read from the record's constraints. Routing semantics only."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
from Design import Code_Check_Contract as contract  # noqa: E402
from Design import Genetic_Diagnostics as dg  # noqa: E402
from Design import Genetic_Generation as gen  # noqa: E402
from Design import Genetic_Operators as ops  # noqa: E402
from Design import Genetic_Population as population  # noqa: E402
from Design import Genetic_Search as ga  # noqa: E402

BASIS = "fixture-basis"
KEY = ("reinforcement", "reinforcement.selected_for_every_group", "")
BAND = ["s01_03__column__corner", "s01_03__column__x_boundary_edge", "s01_03__column__y_boundary_edge"]
BLOCKED_BY = "no admissible cage of this band meets its own strength and strong-column demands"
SELECTION = {"severity_floor": 0.2, "severity_cap": 1.0, "categorical_weight": 0.5}


class ExhaustedLine(unittest.TestCase):
    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.seed = gfx.seed_state()
        self.space = ga.DesignSpace(self.seed)
        self.settled = dict(gfx.record(self.seed)["constraints"])

    def tearDown(self):
        self.fixture.__exit__(None, None, None)

    def evaluate(self, blocked_at="+".join(BAND), exhausted=BAND, **constraints):
        lines = {} if blocked_at is None else {"sfrs_column": {"blocked_at": blocked_at, "blocked_by": BLOCKED_BY}}
        row = gfx.row(*KEY, len(exhausted), 0, "==")
        record = gfx.record(self.seed, replace={KEY: row},
                            constraints={**self.settled, "exhausted_column_lines": lines,
                                         "exhausted_groups": list(exhausted), **constraints})
        assessed = contract.assess_evaluation(record, submitted_identity=self.seed.identity(), submitted_state=self.seed)
        ctx = dg.parent_context(self.space, record["state"], basis_identity=BASIS,
                                realized_identity=record["code_checks"]["realized_identity"],
                                capacity=record["evidence"]["capacity"])
        return assessed, ctx, dg.diagnose(record, assessed, ctx)

    def items(self, result):
        return [d for d in result["diagnostics"] if d["reason"] == "column_line_exhausted"]

    def test_an_exhausted_line_routes_to_its_band_size_and_grade(self):
        assessed, ctx, result = self.evaluate()
        self.assertEqual(assessed["classification"], "check_failed")
        (d,) = self.items(result)
        self.assertTrue(d["evidence_valid"], d["evidence_problems"])
        self.assertEqual((d["group_id"], d["band_groups"], d["line"], d["blocked_by"]),
                         (BAND[0], BAND, "sfrs_column", BLOCKED_BY))
        self.assertEqual(d["dependencies"], {"exhausted_line_record": True, "longitudinal_selection": True})
        self.assertEqual((d["comparison"], d["demand"], d["capacity"]), ("==", 3, 0))     # the row's own predicate
        self.assertIsNone(ops.utilization(d))                                            # categorical weight
        routed = ops.route(ctx, d)
        self.assertEqual((routed["status"], routed["operator"]), ("proposed", "H2"))
        genes = {p["requested_gene"] for p in routed["proposals"]}
        self.assertEqual(genes, {"s01_03__sfrs_column", "sfrs_column_grade"})
        self.assertEqual({o["lever"] for p in routed["proposals"] for o in p["origins"]}, {"column_up", "grade_up"})

    def test_the_line_keeps_its_own_weight_beside_a_p_m_failure_of_its_band(self):
        _assessed, ctx, result = self.evaluate()
        (line,) = self.items(result)
        deps = dg.RULES["column_pm"][1]
        pm = {"id": "synthetic:column_pm", "reason": "column_pm", "status": "fail", "applicable": True,
              "evidence_valid": True, "parent_identity": ctx["parent_identity"], "basis_identity": ctx["basis_identity"],
              "dependencies": {k: True for k in deps}, "demand": 1.05, "capacity": 1.0, "comparison": "<=",
              "units": "DCR", "synthetic": True, "group_id": BAND[0]}
        alternatives = ops.guided_alternatives(ctx, [line, pm])
        self.assertEqual(sorted(alternatives["failures"]), ["column_line|s01_03__sfrs_column",
                                                            "member_strength|s01_03__sfrs_column"])
        rows, shares = ops.failure_table(alternatives, SELECTION)
        weight = {row["key"]: row["weight"] for row in rows}
        self.assertEqual(weight["column_line|s01_03__sfrs_column"], 0.5)                 # categorical, kept
        self.assertAlmostEqual(weight["member_strength|s01_03__sfrs_column"], 0.2 + 0.8 * 0.05)
        for genome, (share, row) in shares.items():
            self.assertEqual(row["key"], "column_line|s01_03__sfrs_column")              # the larger share governs
            self.assertAlmostEqual(share, 0.5 / len(row["genomes"]))

    def test_a_cleared_line_is_resolved_by_the_child_diagnosis_whatever_keeps_the_row_failing(self):
        _assessed, _ctx, result = self.evaluate()
        (line,) = self.items(result)
        key = population.canonical_key({"family": KEY[0], "id": KEY[1], "location": KEY[2]})
        parent = {"id": "o0001", "diagnostics": {"diagnostics": [line]}, "quantities": None,
                  "checks": {key: {"s": "fail", "v": 1.0, "u": None, "b": "basis"}}}

        def versus(child_diagnostics, row_state):
            child = {"origins": [{"diagnostic_id": line["id"], "reason": "column_line_exhausted", "operator": "H2"}],
                     "quantities": None, "diagnostics": child_diagnostics,
                     "checks": {key: {"s": row_state, "v": 1.0 if row_state == "fail" else 0.0, "u": None, "b": "basis"}}}
            (target,) = gen.GenerationRun._versus_parent(None, parent, child, {})["targets"]
            return target
        # The line cleared while exhausted beams keep the row failing: resolved.
        target = versus({"status": "diagnosed", "diagnostics": []}, "fail")
        self.assertEqual((target["child"]["status"], target["resolved"], target["improved"]), ("pass", True, True))
        # The child still names the line: not resolved, with the band where it breaks.
        target = versus({"status": "diagnosed", "diagnostics": [line]}, "fail")
        self.assertEqual((target["child"]["status"], target["resolved"], target["improved"]), ("fail", False, False))
        self.assertEqual(target["child"]["blocked_at"], BAND)
        # Without a diagnosis the child is unknown.
        target = versus({"status": "invalid_record", "diagnostics": []}, "pass")
        self.assertEqual((target["child"]["status"], target["resolved"], target["improved"]), ("unknown", False, None))

    def test_without_column_lines_the_row_stays_unsupported(self):
        _assessed, _ctx, result = self.evaluate(blocked_at=None, exhausted=["s01_03__beam_x__edge"])
        self.assertEqual(self.items(result), [])
        self.assertIn("reinforcement|reinforcement.selected_for_every_group", str(result["unsupported"]))

    def test_a_band_outside_the_recorded_exhaustion_is_not_routed(self):
        _assessed, ctx, result = self.evaluate(exhausted=BAND[:1])
        (d,) = self.items(result)
        self.assertFalse(d["dependencies"]["exhausted_line_record"])
        self.assertEqual(ops.route(ctx, d)["reason"], "trigger_dependencies_incomplete")

    def test_blocked_groups_of_two_bands_or_of_another_member_are_invalid_evidence(self):
        for blocked in ("s01_03__column__corner+s04_04__column__corner", "s01_03__beam_x__edge"):
            with self.subTest(blocked=blocked):
                _assessed, ctx, result = self.evaluate(blocked_at=blocked, exhausted=blocked.split("+"))
                (d,) = self.items(result)
                self.assertFalse(d["evidence_valid"])
                self.assertEqual(ops.route(ctx, d)["reason"], "invalid_or_inapplicable_evidence")

    def test_an_unsettled_longitudinal_selection_abstains(self):
        _assessed, ctx, result = self.evaluate(longitudinal_selection_settled=False)
        (d,) = self.items(result)
        self.assertFalse(d["dependencies"]["longitudinal_selection"])
        self.assertEqual(ops.route(ctx, d)["reason"], "trigger_dependencies_incomplete")


if __name__ == "__main__":
    unittest.main()
