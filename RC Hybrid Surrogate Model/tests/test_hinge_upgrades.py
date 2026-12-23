"""Hinge ablations on a short two-story record with the epoch-498 input widths."""

import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture as fixture  # noqa: E402
from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate.hinge_model import HingeModel  # noqa: E402
from rc_hybrid_surrogate.hinge_training import hinge_loss  # noqa: E402


INPUTS = dict(node_dim=11, edge_dim=21, spring_dim=64, global_dim=11, motion_dim=8)
REBALANCED = dict(graph_layers=3, hinge_hidden=80)
UPGRADES = dict(role_split=True, film=True, story_context=True)


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class HingeUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            samples = [(fixture.write_design(tmp, "two", stories=2, rows=12, modal=True), "r1")]
            blocks = ("base", "members", "modal")
            stats = hd.fit_statistics(hd.graphs_of(samples, blocks, modal_slots=11).values())
            cls.sample = hd.HingeDataset(samples, stats, blocks, modal_slots=11)[0]
        # Frame beam, gravity column, gravity beam, frame column, repeated beam.
        cls.index = torch.tensor([32, 12, 44, 16, 32])

    def test_raw_roles_and_story_at_both_member_ends(self):
        sample = self.sample
        z = sample["node_x"][:, hd.NODE_FEATURES.index("z_over_height")]
        joint, far = z[sample["spring_joint"]], z[sample["spring_far"]]
        upper = (len(sample["floor_node"]) * torch.maximum(joint, far)).long()
        torch.testing.assert_close(sample["spring_story"], upper - 1)
        torch.testing.assert_close(sample["spring_class"] >= 2, joint != far)
        self.assertEqual(sample["spring_class"][self.index].tolist(), [0, 3, 1, 2, 0])

    @torch.no_grad()
    def test_baseline_and_eight_rebalanced_ablations(self):
        baseline = HingeModel(**INPUTS)
        self.assertEqual((count(baseline.encoder), count(baseline)), (499_200, 1_016_964))
        old_sample = {k: v for k, v in self.sample.items() if k not in ("spring_class", "spring_story")}
        torch.testing.assert_close(baseline(old_sample)["plastic"], baseline(self.sample)["plastic"])
        for flags in itertools.product((False, True), repeat=3):
            options = dict(zip(UPGRADES, flags))
            with self.subTest(**options):
                model = HingeModel(**INPUTS, **REBALANCED, **options).eval()
                self.assertEqual(count(model.encoder), 383_744)
                self.assertLessEqual(count(model), 1_000_000)
                if all(flags):
                    self.assertEqual(count(model), 988_918)
                twin = HingeModel(**model.config).eval()
                twin.load_state_dict(model.state_dict(), strict=True)
                out = model(self.sample, self.index)
                self.assertEqual(out["moment_ratio"].shape, (12, 5))
                self.assertEqual(out["plastic"].shape, (12, 5))
                torch.testing.assert_close(twin(self.sample, self.index)["plastic"], out["plastic"])

    @torch.no_grad()
    def test_duplicate_indices_single_role_chunks_and_gravity_state(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES).initialize(1).eval()
        sample = self.sample
        node, frame = model.frame_state(sample)
        full = model.spring_outputs(sample, node, frame)
        self.assertEqual(full.shape, (48, 12, 2))
        torch.testing.assert_close(full[:, 0, 0], sample["spring_gravity_ratio"])
        self.assertTrue(torch.equal(full[:, 0, 1], torch.zeros(48)))
        for index in (self.index, self.index[:1], self.index[[1, 3]], self.index[:0]):
            selected = model.spring_outputs(sample, node, frame, index)
            torch.testing.assert_close(selected, full[index])
        chunked = model.predict(sample, chunk=7)
        torch.testing.assert_close(chunked["moment_ratio"], full[..., 0].T)
        torch.testing.assert_close(chunked["plastic"], full[..., 1].T)

    @torch.no_grad()
    def test_beam_head_controls_both_beam_classes_only(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES).initialize(1).eval()
        sample = self.sample
        before = model(sample)["plastic"]
        for parameter in model.beam_head.parameters():
            parameter.zero_()
        after = model(sample)["plastic"]
        beams = sample["spring_class"] < 2
        self.assertTrue(torch.equal(after[:, beams], torch.zeros_like(after[:, beams])))
        torch.testing.assert_close(after[:, ~beams], before[:, ~beams])
        self.assertGreater(before[:, beams].abs().sum().item(), 0)

    @torch.no_grad()
    def test_film_applies_per_hinge_gain_and_offset_at_every_step(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES).initialize(1)
        embed = torch.zeros(2, 64)
        embed[1, 0] = 1.0
        for generator, width in ((model.film_in, 96), (model.film_out, 80)):
            x = torch.randn(2, 3, width)
            torch.testing.assert_close(generator.modulate(x, embed), x)
            generator.weight[:width, 0] = 0.5
            generator.weight[width:, 0] = -0.25
            expected = torch.stack([x[0], 1.5 * x[1] - 0.25])
            torch.testing.assert_close(generator.modulate(x, embed), expected)

    def test_identity_film_and_gradients_from_hinge_loss_alone(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES)
        for seed in (None, 1):
            if seed is not None:
                model.initialize(seed)
            for module in (model.film_in, model.film_out):
                for parameter in module.parameters():
                    self.assertEqual(torch.count_nonzero(parameter).item(), 0)
        out = model(self.sample, self.index)
        (out["moment_ratio"].square().mean() + out["plastic"].square().mean()).backward()
        for name in ("beam_gru", "beam_head", "col_gru", "col_head", "film_in", "film_out",
                     "story_proj", "floor_head", "hinge_start", "spring_embed"):
            grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0, name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads), name)

    @torch.no_grad()
    def test_prediction_needs_no_targets_and_selection_excludes_story_and_imk_losses(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES).initialize(1).eval()
        inputs = {k: v for k, v in self.sample.items()
                  if k not in ("floor_drift", "moment_ratio", "plastic", "spring_backbone")}
        out = model(inputs, self.index)
        torch.testing.assert_close(out, model(self.sample, self.index))
        base, _ = hinge_loss(out, self.sample, self.index)
        total, parts = hinge_loss(out, self.sample, self.index, {"story": 0.25}, {"weights": {"imk_preyield": 0.1}})
        self.assertAlmostEqual(parts["data_total"], base.item())
        self.assertAlmostEqual(total.item(), base.item() + 0.25 * parts["story"] + 0.1 * parts["imk_preyield"], places=6)

    @torch.no_grad()
    def test_causal_story_features_and_local_routing(self):
        model = HingeModel(**INPUTS, **REBALANCED, **UPGRADES).initialize(1).eval()
        # The second story drifts by twice the second floor ratio less the first.
        floor = torch.tensor([[[0., 0.], [0., 0.]], [[1., 2.], [2., 1.]], [[1., 3.], [3., 2.]]])
        inputs = torch.tensor([[[0., 0., 0., 0.], [1., 2., 1., 2.], [1., 3., 0., 1.]],
                               [[0., 0., 0., 0.], [3., 0., 3., 0.], [5., 1., 2., 1.]]])
        torch.testing.assert_close(model.story_features(floor), torch.nn.functional.silu(model.story_proj(inputs)))
        sample = self.sample
        node, frame = model.frame_state(sample)
        story = model.story_features(model.floors(sample, node, frame))
        self.assertEqual(story.shape, (2, 12, 32))
        before = model.spring_outputs(sample, node, frame, story=story)
        story[1, 6:] += 1.0
        after = model.spring_outputs(sample, node, frame, story=story)
        second = sample["spring_story"] == 1
        torch.testing.assert_close(after[~second], before[~second])
        torch.testing.assert_close(after[:, :6], before[:, :6])
        self.assertFalse(torch.allclose(after[second, 6:], before[second, 6:]))


if __name__ == "__main__":
    unittest.main()
