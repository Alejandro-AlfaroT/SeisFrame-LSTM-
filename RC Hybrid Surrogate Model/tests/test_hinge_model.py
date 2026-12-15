"""The hinge model, its graph and data code, its loss and scores, and the training script, on small synthetic frames.

What is checked is what the model is meant to guarantee by construction (the gravity state at clock row 0, the bound
on the moment ratio, no dependence of a spring on which other springs are computed with it, no dependence of a clock
step on later ground motion) and that the pieces fit together: graphs of different sizes, statistics from the
training designs only, a loss that an optimiser can reduce, scores by spring class, and a training run that writes its
files and can be reloaded. Nothing here says how well the model predicts a real frame.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

TESTS = Path(__file__).resolve().parent
MODEL_ROOT = TESTS.parent
for path in (TESTS, MODEL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import hinge_fixture as fixture  # noqa: E402
import train_hinges  # noqa: E402
from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402
from rc_hybrid_surrogate.hinge_model import HingeModel  # noqa: E402
from rc_hybrid_surrogate.hinge_training import Scores, evaluate, hinge_loss  # noqa: E402


def small_model(sample, **sizes):
    torch.manual_seed(0)
    options = dict(hidden=24, graph_layers=2, frame_hidden=24, frame_layers=1, frame_out=16, hinge_embed=16, hinge_hidden=16)
    options.update(sizes)
    return HingeModel(node_dim=sample["node_x"].shape[1], edge_dim=sample["edge_attr"].shape[1],
                      spring_dim=sample["spring_x"].shape[1], global_dim=sample["global_x"].shape[0],
                      motion_dim=sample["ground_motion"].shape[1], **options)


class GraphOfADesign(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.design = hs.load_design(fixture.write_design(self.root, "two", stories=2))
        self.graph = hd.build_graph(self.design)

    def test_nodes_edges_and_floor_nodes(self):
        g = self.graph
        self.assertEqual(g.node_x.shape, (3 * 4 + 2, len(hd.NODE_FEATURES)))
        self.assertEqual(g.edge_index.shape, (2, 2 * 16 + 2 * 8))
        self.assertEqual(g.edge_attr.shape, (48, len(hd.EDGE_FEATURES)))
        self.assertEqual(g.floor_node.tolist(), [12, 13])
        column = dict(zip(hd.NODE_FEATURES, g.node_x.T))
        self.assertEqual(int(column["is_base"].sum()), 4)
        self.assertEqual(int(column["is_floor_node"].sum()), 2)
        self.assertEqual(int(column["is_corner"].sum()), 12)                # a one-bay frame has only corner nodes
        self.assertTrue(np.allclose(sorted(set(column["z_over_height"][:12])), [0.0, 0.5, 1.0]))
        self.assertTrue(np.allclose(column["floor_weight_share"][12:], np.array([500.0, 450.0]) / 475.0))

    def test_every_member_is_an_edge_in_both_directions_and_every_joint_is_tied_to_its_floor(self):
        g = self.graph
        edge = dict(zip(hd.EDGE_FEATURES, g.edge_attr.T))
        tie = edge["is_floor_tie"] == 1
        self.assertEqual((int(tie.sum()), int((~tie).sum())), (16, 32))
        pairs = {(int(s), int(t)) for s, t in g.edge_index.T}
        self.assertTrue(all((t, s) in pairs for s, t in pairs))
        for source, target in g.edge_index.T[tie]:
            joint, floor = (source, target) if source < 12 else (target, source)
            self.assertEqual(int(floor), 12 + int(round(g.node_x[joint, 2] * 2)) - 1)
        self.assertEqual(int(edge["is_reversed"].sum()), 24)
        self.assertEqual(int((edge["is_column"] + edge["is_beam_x"] + edge["is_beam_y"])[~tie].sum()), 32)

    def test_springs_know_their_joint_the_far_end_and_their_class(self):
        g, a = self.graph, self.design.arrays
        self.assertEqual(g.springs, 8 * 4 + 8 * 2)
        self.assertTrue(np.all(g.spring_joint != g.spring_far))
        first = np.flatnonzero(a["spring_member_tag"] == 1)                  # the first column: base node to level 1
        self.assertEqual(sorted(set(g.node_x[g.spring_joint[first], 2].round(3).tolist())), [0.0, 0.5])
        self.assertTrue(np.allclose(g.node_x[g.spring_far[first], 2], 0.5 - g.node_x[g.spring_joint[first], 2]))
        counts = np.bincount(g.spring_class, minlength=4).tolist()
        self.assertEqual(counts, [8, 8, 24, 8])                             # frame beams, gravity beams, frame and gravity columns
        self.assertTrue(np.allclose(g.spring_gravity_ratio, hs.gravity_ratio(self.design), rtol=1e-6))
        self.assertTrue(np.all(np.isfinite(g.global_x)))
        self.assertEqual(len(g.spring_names), g.spring_x.shape[1])

    def test_feature_blocks(self):
        base = hd.build_graph(self.design, ("base",))
        self.assertEqual(base.spring_x.shape[1], hd.BASE_SPRING_COLUMNS)
        self.assertGreater(self.graph.spring_x.shape[1], base.spring_x.shape[1])
        with self.assertRaises(hd.DataError):
            hd.build_graph(self.design, ("base", "modal"))                  # this design has no modal block
        with self.assertRaises(hd.DataError):
            hd.build_graph(self.design, ("members",))
        modal = hs.load_design(fixture.write_design(self.root, "modal", modal=True))
        with_modal = hd.build_graph(modal, ("base", "members", "modal"))
        self.assertEqual(with_modal.spring_x.shape[1], self.graph.spring_x.shape[1] + 6)
        self.assertAlmostEqual(float(with_modal.global_x[hd.GLOBAL_FEATURES.index("period_x_sec")]), 0.9, places=6)


class DataSet(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.two = fixture.write_design(self.root, "two", stories=2, runs=(("a", "Landers"), ("b", "Kobe")), seed=1)
        self.three = fixture.write_design(self.root, "three", stories=3, seed=2, floor_weight=False)
        self.samples = hs.discover(self.root)
        self.statistics = hd.fit_statistics(hd.graphs_of([s for s in self.samples if s[0] == self.two]).values())
        self.data = hd.HingeDataset(self.samples, self.statistics)

    def test_items_of_designs_of_different_size(self):
        self.assertEqual(len(self.data), 3)
        sizes = {}
        for item in range(3):
            sample = self.data[item]
            springs, rows = sample["spring_x"].shape[0], sample["ground_motion"].shape[0]
            sizes[sample["design_id"]] = springs
            self.assertEqual(sample["moment_ratio"].shape, (rows, springs))
            self.assertEqual(sample["plastic"].shape, (rows, springs))
            self.assertEqual(sample["ground_motion"].shape, (40, 8))
            self.assertEqual(sample["floor_drift"].shape[0], rows)
            self.assertTrue(torch.isnan(sample["floor_drift"][0]).all() and torch.isfinite(sample["floor_drift"][1:]).all())
            self.assertEqual(sample["intensity"].shape, (2,))
            self.assertTrue(torch.all(sample["ground_motion"][0] == 0))
        self.assertEqual(sizes, {"two": 48, "three": 72})
        self.assertEqual({self.data[i]["event"] for i in range(3)}, {"Landers", "Kobe"})

    def test_statistics_come_from_the_training_designs_and_leave_flags_alone(self):
        spring, edge, global_x = hd.standardise(self.data.design(self.two)[1], self.statistics)
        varying = self.statistics["spring_std"] != 1.0
        self.assertTrue(np.allclose(spring[:, varying].mean(axis=0), 0.0, atol=1e-4))
        self.assertTrue(np.allclose(spring[:, varying].std(axis=0), 1.0, atol=1e-3))
        graph = self.data.design(self.two)[1]
        self.assertTrue(np.array_equal(edge[:, :hd.EDGE_FLAGS], graph.edge_attr[:, :hd.EDGE_FLAGS]))
        tie = graph.edge_attr[:, hd.EDGE_FEATURES.index("is_floor_tie")] == 1
        self.assertTrue(np.array_equal(edge[tie], graph.edge_attr[tie]))
        other = hd.standardise(self.data.design(self.three)[1], self.statistics)[0]
        self.assertFalse(np.allclose(other[:, varying].mean(axis=0), 0.0, atol=1e-4))     # not refitted on a held-out design
        self.assertTrue(np.all(np.isfinite(global_x)))
        with self.assertRaises(hd.DataError):
            hd.fit_statistics([])

    def test_a_shorter_window_and_the_target_of_the_reader(self):
        short = hd.HingeDataset(self.samples[:1], self.statistics, max_rows=16)[0]
        self.assertEqual((short["ground_motion"].shape[0], short["plastic"].shape[0]), (16, 16))
        design = hs.load_design(self.samples[0][0])
        ratio, plastic = hs.targets(design, hs.load_run(design, self.samples[0][1]))
        full = self.data[0]
        self.assertTrue(np.array_equal(full["moment_ratio"].numpy(), ratio) and np.array_equal(full["plastic"].numpy(), plastic))
        self.assertGreater(float(full["plastic"].abs().max()), hd.YIELD_THRESHOLD)       # the fixture yields some springs
        self.assertLessEqual(float(full["moment_ratio"].abs().max()), 1.0 + 1e-6)


class Model(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture.write_design(self.root, "two", stories=2, seed=3)
        samples = hs.discover(self.root)
        self.data = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))
        self.sample = self.data[0]
        self.model = small_model(self.sample).eval()

    def test_shapes_and_the_bound_on_the_moment_ratio(self):
        out = self.model(self.sample)
        self.assertEqual(out["moment_ratio"].shape, (40, 48))
        self.assertEqual(out["plastic"].shape, (40, 48))
        self.assertEqual(out["floor_drift"].shape, (40, 2, 2))
        self.assertLess(float(out["moment_ratio"].abs().max()), self.model.moment_bound)
        with torch.no_grad():
            for parameter in self.model.head.parameters():
                parameter.mul_(200.0)
        self.assertLessEqual(float(self.model(self.sample)["moment_ratio"].abs().max()), self.model.moment_bound)

    def test_clock_row_0_is_the_gravity_state_whatever_the_weights(self):
        out = self.model(self.sample)
        self.assertTrue(torch.allclose(out["moment_ratio"][0], self.sample["spring_gravity_ratio"], atol=1e-6))
        self.assertTrue(torch.equal(out["plastic"][0], torch.zeros(48)))
        self.assertTrue(torch.equal(out["floor_drift"][0], torch.zeros(2, 2)))
        self.assertTrue(torch.allclose(self.sample["moment_ratio"][0], self.sample["spring_gravity_ratio"], atol=1e-6))

    def test_a_spring_does_not_depend_on_the_springs_computed_with_it(self):
        full = self.model(self.sample)
        index = torch.tensor([7, 0, 31, 12])
        part = self.model(self.sample, index)
        self.assertTrue(torch.allclose(part["moment_ratio"], full["moment_ratio"][:, index], atol=1e-6))
        self.assertTrue(torch.allclose(part["plastic"], full["plastic"][:, index], atol=1e-6))
        chunked = self.model.predict(self.sample, chunk=5)
        self.assertTrue(torch.allclose(chunked["plastic"], full["plastic"], atol=1e-6))
        self.assertTrue(torch.allclose(chunked["moment_ratio"], full["moment_ratio"], atol=1e-6))

    def test_a_clock_step_does_not_depend_on_later_ground_motion(self):
        later = dict(self.sample, ground_motion=self.sample["ground_motion"].clone())
        later["ground_motion"][25:] += 0.5
        a, b = self.model(self.sample), self.model(later)
        for key in ("moment_ratio", "plastic", "floor_drift"):
            self.assertTrue(torch.allclose(a[key][:25], b[key][:25], atol=1e-6), key)
            self.assertFalse(torch.allclose(a[key][25:], b[key][25:], atol=1e-6), key)

    def test_the_output_depends_on_the_structure_and_on_the_spring(self):
        base = self.model(self.sample)["plastic"]
        heavier = dict(self.sample, edge_attr=self.sample["edge_attr"] + 0.5)
        self.assertFalse(torch.allclose(self.model(heavier)["plastic"], base, atol=1e-7))
        other_spring = dict(self.sample, spring_x=self.sample["spring_x"].roll(1, dims=0))
        self.assertFalse(torch.allclose(self.model(other_spring)["plastic"], base, atol=1e-7))

    def test_every_part_receives_a_gradient(self):
        self.model.train()
        loss, parts = hinge_loss(self.model(self.sample), self.sample)
        loss.backward()
        self.assertEqual(set(parts), {"moment", "plastic", "peak", "floor", "total"})
        for name in ("encoder", "context", "frame", "frame_start", "frame_out", "floor_head", "spring_embed", "hinge",
                     "hinge_start", "head"):
            gradient = sum(float(p.grad.abs().sum()) for p in getattr(self.model, name).parameters() if p.grad is not None)
            self.assertGreater(gradient, 0.0, name)

    def test_the_model_is_rebuilt_from_its_configuration(self):
        twin = HingeModel(**self.model.config)
        twin.load_state_dict(self.model.state_dict())
        self.assertTrue(torch.equal(twin.eval()(self.sample)["plastic"], self.model(self.sample)["plastic"]))


class LossAndScores(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture.write_design(self.root, "two", stories=2, seed=4)
        samples = hs.discover(self.root)
        self.data = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))
        self.sample = self.data[0]
        self.exact = {"moment_ratio": self.sample["moment_ratio"].clone(), "plastic": self.sample["plastic"].clone(),
                      "floor_drift": torch.nan_to_num(self.sample["floor_drift"])}

    def test_the_reference_run_itself_has_no_loss_and_perfect_scores(self):
        total, parts = hinge_loss(self.exact, self.sample)
        self.assertEqual(float(total), 0.0)
        scores = Scores()
        scores.add(self.exact, self.sample)
        summary = scores.summary()
        self.assertEqual(set(summary) - {"samples", "floor_drift_rmse_percent"}, {"all", *hd.SPRING_CLASSES})
        overall = summary["all"]
        self.assertEqual((overall["springs"], overall["moment_ratio_rmse"], overall["plastic_rmse"]), (48, 0.0, 0.0))
        self.assertEqual((overall["yield_precision"], overall["yield_recall"], overall["peak_relative_error_median"]), (1.0, 1.0, 0.0))
        self.assertEqual(overall["plastic_r2_yielded_median"], 1.0)
        self.assertEqual(summary["floor_drift_rmse_percent"], 0.0)
        self.assertGreater(overall["yielded"], 0)
        self.assertLess(overall["yielded"], 48)

    def test_errors_are_scored(self):
        wrong = {"moment_ratio": self.exact["moment_ratio"] + 0.1, "plastic": self.exact["plastic"] * 0.5,
                 "floor_drift": self.exact["floor_drift"] + 0.2}
        total, parts = hinge_loss(wrong, self.sample)
        self.assertGreater(parts["moment"], 0.0)
        self.assertGreater(parts["peak"], 0.0)
        scores = Scores()
        scores.add(wrong, self.sample)
        overall = scores.summary()["all"]
        self.assertAlmostEqual(overall["moment_ratio_rmse"], 0.1, places=5)
        self.assertAlmostEqual(overall["peak_relative_error_median"], 0.5, places=5)
        self.assertAlmostEqual(overall["peak_relative_bias_median"], -0.5, places=5)
        self.assertAlmostEqual(scores.summary()["floor_drift_rmse_percent"], 0.2, places=5)
        missed = {**self.exact, "plastic": torch.zeros_like(self.exact["plastic"])}
        scores = Scores()
        scores.add(missed, self.sample)
        self.assertEqual(scores.summary()["all"]["yield_recall"], 0.0)

    def test_yielded_springs_weigh_more_and_a_subset_uses_its_own_targets(self):
        yielded = self.sample["plastic"].abs().amax(dim=0) > hd.YIELD_THRESHOLD
        on_yielded = {**self.exact, "plastic": self.exact["plastic"] + 0.02 * yielded}
        on_others = {**self.exact, "plastic": self.exact["plastic"] + 0.02 * (~yielded)}
        per_yielded = hinge_loss(on_yielded, self.sample)[1]["plastic"] / int(yielded.sum())
        per_other = hinge_loss(on_others, self.sample)[1]["plastic"] / int((~yielded).sum())
        self.assertAlmostEqual(per_yielded / per_other, 5.0, places=3)
        index = torch.tensor([3, 20, 41])
        part = {"moment_ratio": self.exact["moment_ratio"][:, index], "plastic": self.exact["plastic"][:, index],
                "floor_drift": self.exact["floor_drift"]}
        self.assertEqual(float(hinge_loss(part, self.sample, index)[0]), 0.0)

    def test_an_optimiser_reduces_the_loss(self):
        model = small_model(self.sample).train()
        optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
        first = last = None
        for _ in range(60):
            loss, _parts = hinge_loss(model(self.sample), self.sample)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            first = loss.item() if first is None else first
            last = loss.item()
        self.assertLess(last, 0.5 * first, (first, last))
        loss, summary = evaluate(model, self.data, "cpu")
        self.assertEqual(summary["samples"], 1)
        self.assertAlmostEqual(loss["total"], last, delta=0.5 * last + 1e-3)


class TrainingScript(unittest.TestCase):
    def test_a_short_run_writes_its_files_and_keeps_the_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "samples", Path(tmp) / "run"
            for number, name in enumerate(("b1", "b2", "b3", "b4")):
                fixture.write_design(root, name, stories=2 + number % 2, runs=(("x", "Landers"), ("y", "Kobe")), seed=number)
            arguments = ["--samples", str(root), "--output", str(out), "--epochs", "2", "--device", "cpu",
                         "--test-designs", "b4", "--validation-designs", "b3", "--test-events", "Kobe",
                         "--hidden", "16", "--graph-layers", "1", "--frame-hidden", "16", "--frame-layers", "1",
                         "--hinge-hidden", "8", "--springs-per-step", "20"]
            self.assertEqual(train_hinges.main(arguments), 0)
            for name in ("config.json", "history.json", "best.pt", "last.pt", "scores.json"):
                self.assertTrue((out / name).exists(), name)
            config = json.loads((out / "config.json").read_text())
            split = {name: sorted(tuple(x) for x in members) for name, members in config["split"].items()}
            self.assertEqual(split["train"], [("b1", "x"), ("b2", "x")])
            self.assertEqual(split["validation"], [("b3", "x")])
            self.assertEqual(split["test_seen_design_new_event"], [("b1", "y"), ("b2", "y"), ("b3", "y")])
            self.assertEqual(split["test_new_design_seen_event"], [("b4", "x")])
            self.assertEqual(split["test_new_design_new_event"], [("b4", "y")])
            history = json.loads((out / "history.json").read_text())
            self.assertEqual([row["epoch"] for row in history], [1, 2])
            self.assertIn("validation", history[0])
            scores = json.loads((out / "scores.json").read_text())
            self.assertEqual(set(scores), set(hs.SPLIT_CELLS))
            self.assertEqual(scores["test_seen_design_new_event"]["scores"]["samples"], 3)
            saved = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            model = HingeModel(**saved["model_config"])
            model.load_state_dict(saved["model"])
            self.assertEqual(saved["blocks"], ["base", "members"])
            self.assertEqual(len(saved["spring_inputs"]), saved["model_config"]["spring_dim"])
            with self.assertRaises(SystemExit):
                train_hinges.main(arguments)                               # the output folder is never reused
            with self.assertRaises(SystemExit):
                train_hinges.main(["--samples", str(root), "--output", str(Path(tmp) / "other"), "--test-designs", "nobody"])


if __name__ == "__main__":
    unittest.main()
