"""The gated plastic head of the hinge model (2026-11-17): the rules R1 and R2 hold exactly, the default head is unchanged,
the gated model starts from the level model's weights, the increments learn from the start, the scores, and the
trainer's option and resume. Runs on the CPU, on random tensors and the hinge_fixture designs.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # two OpenMP runtimes in the OpPy environment (see the trainer)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture as fixture  # noqa: E402  (puts the model root on the path)
import test_hinge_study as study_tests  # noqa: E402  (module import only: its test cases are not collected twice)
from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate import hinge_evaluation as he  # noqa: E402
from rc_hybrid_surrogate import hinge_model as hm  # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
from rc_hybrid_surrogate import hinge_training as ht  # noqa: E402
import train_hinge_study as trainer  # noqa: E402


def springs_of_2026_11_16(model, sample, node, frame, index):
    """HingeModel.springs as it was before the plastic head option (copied verbatim), for the bit-for-bit check."""
    embed = model.spring_embed(torch.cat([sample["spring_x"][index], node[sample["spring_joint"][index]],
                                          node[sample["spring_far"][index]]], dim=-1))
    rows, count = frame.shape[0], embed.shape[0]
    static = embed.unsqueeze(1).expand(count, rows, -1)
    start = torch.tanh(model.hinge_start(embed)).unsqueeze(0).contiguous()
    if model.hinge_cell == "lstm":
        cell = (model.hinge_cell_start(embed).unsqueeze(0).contiguous() if model.hinge_cell_start is not None
                else torch.zeros_like(start))
        start = (start, cell)
    state, _ = model.hinge(torch.cat([frame.unsqueeze(0).expand(count, rows, -1), static], dim=-1), start)
    out = model.head(torch.cat([state, static], dim=-1))
    out = out - out[:, :1]
    bound = model.moment_bound
    gravity = (sample["spring_gravity_ratio"][index] / bound).clamp(-0.999, 0.999)
    ratio = bound * torch.tanh(torch.atanh(gravity).unsqueeze(1) + out[..., 0])
    return ratio.transpose(0, 1), out[..., 1].transpose(0, 1)


def unloading(ratio):
    """(rows - 1, n) of a (rows, n) moment ratio: the gate's unloading test."""
    return (ratio[1:] * ratio[:-1] > 0) & (ratio[1:].abs() < ratio[:-1].abs() - hm.GATE_FALL)


def assert_rules(case, ratio, plastic, label=""):
    """R1 and R2 exactly, and p = 0 at row 0, on (rows, n) histories."""
    d = plastic[1:] - plastic[:-1]
    case.assertEqual(float(plastic[0].abs().max()), 0.0, label)
    case.assertTrue(bool((ratio[1:] * d >= 0).all()), label)
    case.assertEqual(float(d[unloading(ratio)].abs().max()) if unloading(ratio).any() else 0.0, 0.0, label)


def small_model(sample, **options):
    return hm.HingeModel(node_dim=sample["node_x"].shape[1], edge_dim=sample["edge_attr"].shape[1],
                         spring_dim=sample["spring_x"].shape[1], global_dim=sample["global_x"].shape[0],
                         motion_dim=sample["ground_motion"].shape[1], hidden=16, graph_layers=1, frame_hidden=16,
                         frame_layers=1, frame_out=8, hinge_embed=8, hinge_hidden=8, **options)


class Increments(unittest.TestCase):
    def test_the_rules_hold_exactly_on_random_histories(self):
        generator = torch.Generator().manual_seed(0)
        for dtype in (torch.float32, torch.float64):
            for trial in range(50):
                rows, n = 200, 7
                walk = torch.cumsum(0.3 * torch.randn(rows, n, generator=generator, dtype=dtype), dim=0)
                ratio = 1.1 * torch.tanh(walk)                          # moment ratios that load, unload and reverse
                raw = 2.0 * torch.randn(rows, n, generator=generator, dtype=dtype)
                plastic = hm.gated_plastic(ratio.T, raw.T).T
                assert_rules(self, ratio, plastic, (dtype, trial))
                self.assertGreater(float(plastic.abs().max()), 0.0)
                self.assertTrue(bool(unloading(ratio).any()))

    def test_the_increment_value_is_relu_and_its_gradient_softplus(self):
        x = torch.linspace(-4.0, 4.0, 81, dtype=torch.float64, requires_grad=True)
        y = hm._relu_softplus_gradient(x)
        self.assertTrue(torch.equal(y.detach(), torch.relu(x.detach())))
        y.sum().backward()
        self.assertTrue(torch.allclose(x.grad, torch.sigmoid(x.detach())))

    def test_the_sign_and_the_gate_pass_no_gradient_and_every_raw_step_after_the_first_learns(self):
        generator = torch.Generator().manual_seed(1)
        ratio = (1.1 * torch.tanh(torch.cumsum(0.3 * torch.randn(3, 50, generator=generator), dim=1))).requires_grad_(True)
        raw = torch.full((3, 50), -3.0, requires_grad=True)             # every increment is zero in value
        plastic = hm.gated_plastic(ratio, raw)
        self.assertEqual(float(plastic.detach().abs().max()), 0.0)
        (plastic * torch.randn(plastic.shape, generator=generator)).sum().backward()
        self.assertIsNone(ratio.grad)
        open_steps = ~unloading(ratio.detach().T).T
        self.assertTrue(bool((raw.grad[:, 1:][open_steps & (ratio.detach()[:, 1:] != 0)] != 0).all()))
        self.assertEqual(float(raw.grad[:, 0].abs().max()), 0.0)
        self.assertEqual(float(raw.grad[:, 1:][~open_steps].abs().max()), 0.0)

    def test_the_gate_uses_the_unloading_test_of_the_loss_and_the_scores(self):
        self.assertEqual(hm.GATE_FALL, ht.IMK_FALL)
        self.assertEqual(hm.PLASTIC_HEADS, ("level", "gated"))


class LocalGradient(unittest.TestCase):
    """gate_gradient "local" (2026-11-17): the same values as "full"; each increment receives only its own step's error."""

    def histories(self, seed=4):
        generator = torch.Generator().manual_seed(seed)
        ratio = 1.1 * torch.tanh(torch.cumsum(0.3 * torch.randn(5, 120, generator=generator), dim=1))
        raw = 2.0 * torch.randn(5, 120, generator=generator)
        return ratio, raw

    def test_the_values_are_those_of_the_full_running_sum(self):
        ratio, raw = self.histories()
        full = hm.gated_plastic(ratio, raw, gradient="full")
        local = hm.gated_plastic(ratio, raw, gradient="local")
        self.assertTrue(torch.equal(full, local))
        assert_rules(self, ratio.T, local.T)

    def test_the_error_at_one_step_reaches_only_that_steps_increment(self):
        ratio, raw = self.histories()
        grads = {}
        for gradient in hm.GATE_GRADIENTS:
            leaf = raw.clone().requires_grad_(True)
            hm.gated_plastic(ratio, leaf, gradient=gradient)[:, -1].sum().backward()
            grads[gradient] = leaf.grad
        open_last = ~unloading(ratio.T).T[:, -1]
        self.assertTrue(bool((grads["local"][:, -1][open_last] != 0).all()))
        self.assertEqual(float(grads["local"][:, :-1].abs().max()), 0.0)
        self.assertGreater(int((grads["full"][:, :-1] != 0).sum()), 50)       # the full form reaches every earlier step

    def test_the_option_is_in_the_config_and_a_checkpoint_without_it_is_full(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture.write_design(root, "two", stories=2, seed=4)
        samples = hs.discover(root)
        sample = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))[0]
        model = small_model(sample, plastic_head="gated", gate_gradient="local")
        self.assertEqual(model.config["gate_gradient"], "local")
        earlier = {k: v for k, v in model.config.items() if k != "gate_gradient"}
        self.assertEqual(hm.HingeModel(**earlier).gate_gradient, "full")
        with self.assertRaises(ValueError):
            small_model(sample, plastic_head="gated", gate_gradient="partial")


class Model(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture.write_design(self.root, "two", stories=2, seed=4, intensity=1.6)
        samples = hs.discover(self.root)
        self.sample = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))[0]

    def test_the_level_head_is_the_head_of_2026_11_16_bit_for_bit(self):
        for cell in ("gru", "lstm"):
            model = small_model(self.sample, hinge_cell=cell).initialize(3)
            index = torch.tensor([0, 4, 9, 17])
            with torch.no_grad():
                node, frame = model.frame_state(self.sample)
                for chosen in (index, torch.arange(self.sample["spring_x"].shape[0])):
                    now = model.springs(self.sample, node, frame, chosen)
                    before = springs_of_2026_11_16(model, self.sample, node, frame, chosen)
                    self.assertTrue(torch.equal(now[0], before[0]) and torch.equal(now[1], before[1]), cell)
            self.assertEqual(model.config["plastic_head"], "level")

    def test_the_gated_model_starts_from_the_level_models_weights_and_shares_its_moment(self):
        level = small_model(self.sample).initialize(5)
        gated = small_model(self.sample, plastic_head="gated").initialize(5)
        a, b = level.state_dict(), gated.state_dict()
        self.assertEqual(list(a), list(b))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        with torch.no_grad():
            self.assertTrue(torch.equal(level(self.sample)["moment_ratio"], gated(self.sample)["moment_ratio"]))
            # at initialisation the head's channel sits below the offset: every increment is zero
            self.assertEqual(float(gated(self.sample)["plastic"].abs().max()), 0.0)
        self.assertEqual(hm.HingeModel(**gated.config).config, gated.config)

    def test_the_gated_model_obeys_the_rules_on_its_own_moment(self):
        model = small_model(self.sample, plastic_head="gated").initialize(5)
        with torch.no_grad():
            model.head[-1].bias[1] += 1.0                               # open the increments for this check
            out = model(self.sample)
            full = model.predict(self.sample, chunk=10_000)
            chunked = model.predict(self.sample, chunk=7)
        self.assertGreater(float(out["plastic"].abs().max()), 0.0)
        assert_rules(self, out["moment_ratio"], out["plastic"])
        self.assertTrue(torch.allclose(full["plastic"], chunked["plastic"], atol=1e-6))
        self.assertTrue(torch.allclose(full["moment_ratio"], chunked["moment_ratio"], atol=1e-6))
        index = torch.tensor([3, 11, 1])
        with torch.no_grad():
            part = model(self.sample, index)
        self.assertTrue(torch.allclose(part["plastic"], out["plastic"][:, index], atol=1e-6))

    def test_a_gated_model_learns_its_plastic_channel_from_the_first_step(self):
        model = small_model(self.sample, plastic_head="gated").initialize(5)
        index = torch.tensor([0, 5, 11, 30])
        loss, _parts = ht.hinge_loss(model(self.sample, index), self.sample, index)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(float(model.head[-1].weight.grad[1].abs().max()), 0.0)
        self.assertGreater(float(model.head[-1].bias.grad[1].abs()), 0.0)

    def test_an_unknown_head_is_refused(self):
        with self.assertRaises(ValueError):
            small_model(self.sample, plastic_head="increment")


class Scores(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.design = hs.load_design(fixture.write_design(self.root, "two", stories=2, seed=4, intensity=1.6))
        self.reference = hs.targets(self.design, hs.load_run(self.design, "r1"))
        self.classes = hd.build_graph(self.design).spring_class

    def summary(self, prediction):
        return he.record_summary(he.spring_metrics(prediction, self.reference, self.design), self.classes)["all"]

    def test_a_gated_history_scores_zero_flow_against_the_rules_and_the_reference_nearly_zero(self):
        m, p = self.reference
        reference = self.summary(self.reference)
        for who in ("pred", "true"):
            self.assertLess(reference[f"imk_sign_flow_share_{who}"] or 0.0, 1e-6)
            self.assertLess(reference[f"imk_unload_flow_share_{who}"] or 0.0, 1e-2)
        # the moment matches the reference: the gate conflict is the reference's own flow on unloading steps
        self.assertAlmostEqual(reference["gate_conflict_share"], reference["imk_unload_flow_share_true"], places=12)
        raw = torch.from_numpy(np.abs(p).astype(np.float32)).T * 40.0
        gated = hm.gated_plastic(torch.from_numpy(m.astype(np.float32)).T, raw).T.numpy()
        scores = self.summary((m, gated))
        self.assertGreater(float(np.abs(gated).max()), 0.0)
        self.assertEqual((scores["imk_sign_flow_share_pred"], scores["imk_unload_flow_share_pred"]), (0.0, 0.0))

    def test_the_scores_judge_unloading_as_the_gate_does_on_boundary_steps(self):
        # moments that fall by almost exactly GATE_FALL: float32 and float64 tests disagree on some of these steps
        generator = np.random.default_rng(3)
        prev = generator.uniform(0.2, 1.0, size=(400, 30))
        ratio = np.empty((800, 30))
        ratio[0::2], ratio[1::2] = prev, prev - hm.GATE_FALL
        ratio = ratio.astype(np.float32)
        raw = torch.full((30, 800), 2.0)
        plastic = hm.gated_plastic(torch.from_numpy(ratio).T, raw).T.numpy()
        backbone = np.tile(np.array([[0.01, 0.01, 1.1, 1.1, 5.0, 5.0]], dtype=np.float32), (30, 1))
        amounts = he.imk_amounts(ratio, plastic, backbone)
        self.assertGreater(float(amounts["flow_path"].sum()), 0.0)
        self.assertEqual(float(amounts["unload_flow_path"].sum()), 0.0)
        m64 = ratio.astype(np.float64)
        float64_test = (m64[1:] * m64[:-1] > 0) & (np.abs(m64[1:]) < np.abs(m64[:-1]) - ht.IMK_FALL)
        self.assertTrue(bool((float64_test != he.unloading_steps(ratio)).any()))   # the case the float32 test exists for

    def test_a_lagging_moment_shows_as_gate_conflict(self):
        m, p = self.reference
        lagging = np.vstack([m[:1].repeat(5, axis=0), m[:-5]])          # the predicted moment five steps late
        scores = self.summary((lagging, p))
        self.assertGreater(scores["gate_conflict_share"], self.summary(self.reference)["gate_conflict_share"])
        self.assertGreater(scores["sign_conflict_share"], 0.0)


class Trainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory, _ = study_tests.write_cohort(self.root, study_tests.COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return trainer.main([str(a) for a in argv])

    def base(self, output, epochs=2):
        return ["--inventory", self.inventory, "--output", output, "--hinge-cell", "gru", "--seed", 2, "--epochs", epochs,
                "--device", "cpu", "--springs-per-step", 6, "--hidden", 16, "--graph-layers", 1, "--frame-hidden", 16,
                "--frame-out", 8, "--hinge-embed", 8, "--hinge-hidden", 8, "--checkpoint-every", 1, "--no-evaluate-train"]

    def test_a_gated_run_records_its_head_trains_and_is_evaluated(self):
        output = self.root / "gated"
        self.run_main(*self.base(output), "--plastic-head", "gated")
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["settings"]["plastic_head"], "gated")
        self.assertEqual(config["model"]["plastic_head"], "gated")
        self.assertEqual(config["settings"]["selection_rule"], trainer.SELECTION_RULE)
        best = st.load_checkpoint(output / "best.pt")
        self.assertEqual(best["model_config"]["plastic_head"], "gated")
        summary = json.loads((output / "evaluation" / "validation_summary.json").read_text(encoding="utf-8"))
        overall = summary["overall_buildings_weighted_equally"]["all"]
        self.assertEqual(overall["imk_unload_flow_share_pred"] or 0.0, 0.0)
        self.assertEqual(overall["imk_sign_flow_share_pred"] or 0.0, 0.0)
        self.assertIn("gate_conflict_share", overall)
        self.assertEqual((config["settings"]["gate_gradient"], config["model"]["gate_gradient"]), ("full", "full"))
        default = self.root / "default"
        self.run_main(*self.base(default, epochs=1))
        self.assertEqual(json.loads((default / "config.json").read_text(encoding="utf-8"))["settings"]["plastic_head"], "level")

    def test_a_local_gradient_run_records_it_and_resume_refuses_a_change(self):
        output = self.root / "local"
        self.run_main(*self.base(output, epochs=1), "--plastic-head", "gated", "--gate-gradient", "local")
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        self.assertEqual((config["settings"]["gate_gradient"], config["model"]["gate_gradient"]), ("local", "local"))
        self.assertEqual(st.load_checkpoint(output / "best.pt")["model_config"]["gate_gradient"], "local")
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1), "--plastic-head", "gated", "--resume")

    def test_resume_refuses_another_head_and_reads_an_earlier_run_as_level(self):
        output = self.root / "gated_resume"
        self.run_main(*self.base(output, epochs=1), "--plastic-head", "gated")
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1), "--resume")
        earlier = self.root / "earlier"
        self.run_main(*self.base(earlier, epochs=2))
        (earlier / "evaluation").rename(earlier / "evaluation_first")
        (earlier / "resources.json").unlink()
        state = st.load_checkpoint(earlier / "checkpoints" / "epoch_0001.pt")
        state["settings"].pop("plastic_head")
        state["settings"].pop("gate_gradient")
        st.save_checkpoint(earlier / "last.pt", **{k: v for k, v in state.items() if k != "schema"})
        self.run_main(*self.base(earlier, epochs=2), "--resume")
        self.assertTrue((earlier / "resources.json").is_file())
        with self.assertRaises(SystemExit):
            st.save_checkpoint(earlier / "last.pt", **{k: v for k, v in state.items() if k != "schema"})
            self.run_main(*self.base(earlier, epochs=2), "--plastic-head", "gated", "--resume")


if __name__ == "__main__":
    unittest.main()
