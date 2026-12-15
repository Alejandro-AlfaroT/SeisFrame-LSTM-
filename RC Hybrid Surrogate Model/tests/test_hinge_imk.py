"""The optional IMK consistency terms of the hinge loss (2026-11-17): the spring backbone, the four terms, the claim that
the "both" form never pulls an output past its reference value, the unchanged default loss, the scores, and the
trainer's options, ramp, selection and resume. Runs on the CPU, on hand-made histories and the hinge_fixture designs.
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
from torch.nn import functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture as fixture  # noqa: E402  (puts the model root on the path)
import test_hinge_study as study_tests  # noqa: E402  (module import only: its test cases are not collected twice)
from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate import hinge_evaluation as he  # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
from rc_hybrid_surrogate import hinge_training as ht  # noqa: E402
from rc_hybrid_surrogate.hinge_model import HingeModel  # noqa: E402
import train_hinge_study as trainer  # noqa: E402

TERMS = ("imk_sign", "imk_unload", "imk_preyield", "imk_backbone")


def loss_of_2026_11_12(output, sample, index=None, weights=None):
    """hinge_training.hinge_loss as it was before the IMK terms (copied verbatim), for the bit-for-bit check."""
    weights = {**ht.LOSS_WEIGHTS, **(weights or {})}
    target_m, target_p = sample["moment_ratio"], sample["plastic"]
    if index is not None:
        target_m, target_p = target_m[:, index], target_p[:, index]
    yielded = (target_p.abs().amax(dim=0) > hd.YIELD_THRESHOLD).to(target_p.dtype)
    spring_weight = 1.0 + weights["yielded"] * yielded
    spring_weight = spring_weight / spring_weight.sum()
    moment = (F.huber_loss(output["moment_ratio"], target_m, delta=ht.MOMENT_DELTA, reduction="none").mean(dim=0) * spring_weight).sum()
    plastic = (F.huber_loss(output["plastic"], target_p, delta=ht.PLASTIC_DELTA, reduction="none").mean(dim=0) * spring_weight).sum()
    peak = 0.5 * (F.huber_loss(output["plastic"].amax(dim=0), target_p.amax(dim=0), delta=ht.PLASTIC_DELTA, reduction="none")
                  + F.huber_loss(output["plastic"].amin(dim=0), target_p.amin(dim=0), delta=ht.PLASTIC_DELTA, reduction="none"))
    peak = (peak * spring_weight).sum()
    known = torch.isfinite(sample["floor_drift"])
    if known.any():
        floor = F.huber_loss(output["floor_drift"][known], sample["floor_drift"][known], delta=ht.FLOOR_DELTA)
    else:
        floor = output["floor_drift"].sum() * 0.0
    total = moment + weights["plastic"] * plastic + weights["peak"] * peak + weights["floor"] * floor
    parts = {"moment": moment, "plastic": plastic, "peak": peak, "floor": floor, "total": total}
    return total, {name: float(value.detach()) for name, value in parts.items()}


def hand_made():
    """Eight clock steps of four springs that follow the IMK rules (moment ratio m, plastic rotation p in 0.01 rad):
    0 elastic; 1 yields positive, unloads at constant p, reloads negative below the surface; 2 elastic with a gravity
    moment; 3 yields negative, unloads, reloads positive. Backbone: theta_y 0.01, Fmax/Fy 1.1, theta_p,cap 5 (0.05 rad)."""
    m = torch.tensor([[0.0, 0.0, 0.5, 0.0], [0.2, 0.5, 0.6, -0.5], [0.5, 1.0, 0.7, -1.0], [0.8, 1.0, 0.6, -1.0],
                      [0.5, 0.6, 0.5, -1.0], [0.2, 0.2, 0.4, -0.5], [-0.3, -0.4, 0.3, 0.1], [-0.6, -0.8, 0.2, 0.5]])
    p = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.3, 0.0, -0.2],
                      [0.0, 0.3, 0.0, -0.4], [0.0, 0.3, 0.0, -0.4], [0.0, 0.1, 0.0, -0.3], [0.0, -0.1, 0.0, -0.1]])
    backbone = torch.tensor([[0.01, 0.01, 1.1, 1.1, 5.0, 5.0]] * 4)
    return {"moment_ratio": m, "plastic": p, "spring_backbone": backbone}


def terms(output, sample, indicator="both"):
    return {k: float(v) for k, v in ht.imk_penalties(output, sample, indicator=indicator).items()}


class Backbone(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = fixture.write_design(self.root, "two", stories=2, seed=4)
        self.design = hs.load_design(self.folder)

    def test_the_backbone_is_read_from_the_installed_command_and_reaches_the_items(self):
        b = hs.spring_backbone(self.design)
        command = self.design.arrays["spring_command"]
        field = {name: command[:, k] for k, name in enumerate(hs.COMMAND_FIELDS)}
        self.assertEqual(b.shape, (self.design.springs, len(hs.BACKBONE_FIELDS)))
        self.assertTrue(np.allclose(b[:, 0], field["fy_pos"] / field["ke"] / hs.ROTATION_UNIT, rtol=1e-6))
        self.assertTrue(np.allclose(b[:, 1], field["fy_neg"] / field["ke"] / hs.ROTATION_UNIT, rtol=1e-6))
        self.assertTrue(np.allclose(b[:, 2:4], np.column_stack([field["fmax_fy_pos"], field["fmax_fy_neg"]])))
        self.assertTrue(np.allclose(b[:, 4], field["dp_pos"] / hs.ROTATION_UNIT))
        samples = hs.discover(self.root)
        item = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))[0]
        self.assertTrue(np.array_equal(item["spring_backbone"].numpy(), b))

    def test_the_bound_follows_the_hardening_line_to_the_cap_in_both_directions(self):
        backbone = np.array([[0.01, 0.02, 1.1, 1.2, 5.0, 4.0]])
        ratio = np.array([[1.0], [1.0], [1.0], [-1.0], [-1.0], [0.3]])
        plastic = np.array([[0.0], [2.5], [100.0], [0.0], [-2.0], [-3.0]])
        expected = [1.0, 1.0 + 0.1 * 2.5 / 5.0, 1.1, 1.0, 1.0 + 0.2 * 2.0 / 4.0, 1.0 + 0.1 * (-3.0 + 0.003 - 0.01) / 5.0]
        bound = hs.backbone_bound(ratio, plastic, backbone)[:, 0]
        self.assertTrue(np.allclose(bound, expected), (bound, expected))
        torch_bound = ht.backbone_bound(torch.tensor(ratio), torch.tensor(plastic), torch.tensor(backbone))
        self.assertTrue(np.allclose(torch_bound.numpy()[:, 0], bound))

    def test_the_fixture_reference_never_exceeds_its_backbone(self):
        ratio, plastic = hs.targets(self.design, hs.load_run(self.design, "r1"))
        excess = np.abs(ratio) - hs.backbone_bound(ratio, plastic, hs.spring_backbone(self.design))
        self.assertLess(float(excess.max()), 1e-6)


class Terms(unittest.TestCase):
    def setUp(self):
        self.ref = hand_made()

    def predicted(self, **changes):
        out = {"moment_ratio": self.ref["moment_ratio"].clone(), "plastic": self.ref["plastic"].clone()}
        for (name, row, spring), value in changes.items():
            out[name][row, spring] = value
        return out

    def with_columns(self, moment=None, plastic=None):
        out = {"moment_ratio": self.ref["moment_ratio"].clone(), "plastic": self.ref["plastic"].clone()}
        for spring, values in (moment or {}).items():
            out["moment_ratio"][:, spring] = torch.tensor(values)
        for spring, values in (plastic or {}).items():
            out["plastic"][:, spring] = torch.tensor(values)
        return out

    def test_every_term_is_zero_on_the_reference_with_either_indicator(self):
        for indicator in ht.IMK_INDICATORS:
            self.assertEqual(terms(self.ref, self.ref, indicator), dict.fromkeys(TERMS, 0.0), indicator)

    def test_each_rule_is_seen_by_its_own_term(self):
        cases = {
            "imk_sign": self.with_columns(plastic={1: [0, 0, 0, -0.3, -0.3, -0.3, -0.5, -0.7]}),   # flows against m = +1
            "imk_unload": self.with_columns(plastic={1: [0, 0, 0, 0.3, 0.4, 0.5, 0.3, 0.1]}),       # creeps while unloading
            "imk_preyield": self.with_columns(plastic={0: [0, 0, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1]}),  # before first yield
            "imk_backbone": self.with_columns(moment={2: [0.5, 0.6, 0.7, 1.2, 0.5, 0.4, 0.3, 0.2]}),  # above the backbone
        }
        for rule, output in cases.items():
            seen = terms(output, self.ref)
            self.assertGreater(seen[rule], 0.0, rule)
            self.assertEqual({k: v for k, v in seen.items() if k != rule}, dict.fromkeys(set(TERMS) - {rule}, 0.0), rule)

    def test_the_predicted_indicator_also_sees_where_the_reference_disagrees(self):
        # the prediction's moment falls at step 3 while the reference spring still flows there: "both" leaves it alone
        lag = self.with_columns(moment={1: [0, 0.5, 1.0, 0.9, 0.6, 0.2, -0.4, -0.8]})
        self.assertEqual(terms(lag, self.ref)["imk_unload"], 0.0)
        self.assertGreater(terms(lag, self.ref, "predicted")["imk_unload"], 0.0)
        # the prediction's moment stays below yield while the reference spring yields
        hedge = self.with_columns(moment={1: [0, 0.5, 0.9, 0.9, 0.6, 0.2, -0.4, -0.8]})
        self.assertEqual(terms(hedge, self.ref)["imk_preyield"], 0.0)
        self.assertGreater(terms(hedge, self.ref, "predicted")["imk_preyield"], 0.0)

    def test_the_pull_of_the_both_form_points_at_the_reference_and_stops_there(self):
        generator = torch.Generator().manual_seed(0)
        m, p = self.ref["moment_ratio"].double(), self.ref["plastic"].double()
        sample = {"moment_ratio": m, "plastic": p, "spring_backbone": self.ref["spring_backbone"].double()}
        d = p[1:] - p[:-1]
        for trial in range(200):
            m_hat = (m + 0.4 * torch.randn(m.shape, generator=generator, dtype=m.dtype)).requires_grad_(True)
            d_hat = (d + 0.3 * torch.randn(d.shape, generator=generator, dtype=d.dtype)).requires_grad_(True)
            p_hat = torch.cat([p[:1], p[:1] + torch.cumsum(d_hat, dim=0)])
            p_leaf = p_hat.detach().clone().requires_grad_(True)
            for name, wrt, reference in (("imk_sign", d_hat, d), ("imk_unload", d_hat, d), ("imk_preyield", p_leaf, p),
                                         ("imk_backbone", m_hat, m)):
                plastic = p_leaf if name == "imk_preyield" else p_hat
                value = ht.imk_penalties({"moment_ratio": m_hat, "plastic": plastic}, sample)[name]
                (grad,) = torch.autograd.grad(value, wrt, allow_unused=True)
                if grad is None:
                    continue
                toward = -grad * (reference - wrt.detach())
                self.assertGreaterEqual(float(toward.min()), -1e-15, (name, trial))
        exact = {"moment_ratio": m.clone().requires_grad_(True), "plastic": p.clone().requires_grad_(True)}
        total = sum(ht.imk_penalties(exact, sample).values())
        total.backward()
        self.assertEqual(float(exact["moment_ratio"].grad.abs().max()), 0.0)
        self.assertEqual(float(exact["plastic"].grad.abs().max()), 0.0)

    def test_sign_unload_and_preyield_move_the_plastic_rotation_only_and_backbone_the_moment_only(self):
        out = self.with_columns(moment={1: [0, 0.5, 1.0, 1.3, 0.6, 0.2, -0.4, -0.8]},
                                plastic={1: [0, 0, 0.1, -0.3, -0.2, -0.1, -0.3, -0.5], 0: [0, 0.1, 0.1, 0, 0, 0, 0, 0]})
        for indicator in ht.IMK_INDICATORS:
            for name in TERMS:
                m_hat = out["moment_ratio"].clone().requires_grad_(True)
                p_hat = out["plastic"].clone().requires_grad_(True)
                value = ht.imk_penalties({"moment_ratio": m_hat, "plastic": p_hat}, self.ref, indicator=indicator)[name]
                self.assertGreater(float(value), 0.0, (indicator, name))
                grad_m, grad_p = torch.autograd.grad(value, (m_hat, p_hat), allow_unused=True)
                moved = (grad_m is not None and float(grad_m.abs().max()) > 0, grad_p is not None and float(grad_p.abs().max()) > 0)
                self.assertEqual(moved, (True, False) if name == "imk_backbone" else (False, True), (indicator, name))

    def test_a_subset_of_springs_uses_its_own_reference_and_backbone(self):
        out = self.with_columns(plastic={0: [0, 0, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1]})
        index = torch.tensor([0, 2])
        part = {"moment_ratio": out["moment_ratio"][:, index], "plastic": out["plastic"][:, index]}
        sub = {k: float(v) for k, v in ht.imk_penalties(part, self.ref, index).items()}
        self.assertGreater(sub["imk_preyield"], 0.0)
        part[("plastic")] = self.ref["plastic"][:, index]
        self.assertEqual({k: float(v) for k, v in ht.imk_penalties(part, self.ref, index).items()}, dict.fromkeys(TERMS, 0.0))
        with self.assertRaises(ValueError):
            ht.imk_penalties(out, self.ref, indicator="reference")


class Loss(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fixture.write_design(self.root, "two", stories=2, seed=4)
        samples = hs.discover(self.root)
        self.data = hd.HingeDataset(samples, hd.fit_statistics(hd.graphs_of(samples).values()))
        self.sample = self.data[0]
        generator = torch.Generator().manual_seed(1)
        noise = lambda x, s: x + s * torch.randn(x.shape, generator=generator)
        self.output = {"moment_ratio": noise(self.sample["moment_ratio"], 0.2), "plastic": noise(self.sample["plastic"], 0.05),
                       "floor_drift": noise(torch.nan_to_num(self.sample["floor_drift"]), 0.1)}

    def test_the_default_loss_is_the_loss_of_2026_11_12_bit_for_bit(self):
        for index in (None, torch.tensor([3, 20, 41, 7])):
            output = self.output if index is None else {**self.output, "moment_ratio": self.output["moment_ratio"][:, index],
                                                        "plastic": self.output["plastic"][:, index]}
            old_total, old_parts = loss_of_2026_11_12(output, self.sample, index)
            for imk in (None, {"weights": dict.fromkeys(TERMS, 0.0)}, {"weights": {}}):
                total, parts = ht.hinge_loss(output, self.sample, index, None, imk)
                self.assertTrue(torch.equal(total, old_total))
                self.assertEqual(parts, old_parts)

    def test_the_terms_add_to_the_data_loss_with_their_weights_and_the_ramp(self):
        weights = {"imk_sign": 0.05, "imk_unload": 0.05, "imk_preyield": 0.05, "imk_backbone": 0.1}
        data_total, _ = ht.hinge_loss(self.output, self.sample)
        found = {k: float(v) for k, v in ht.imk_penalties(self.output, self.sample).items()}
        self.assertTrue(all(found[name] > 0.0 for name in TERMS), found)
        for scale in (0.0, 0.5, 1.0):
            total, parts = ht.hinge_loss(self.output, self.sample, imk={"weights": weights, "scale": scale})
            self.assertEqual(parts["data_total"], float(data_total))
            self.assertAlmostEqual(parts["total"], float(data_total) + scale * sum(weights[n] * found[n] for n in TERMS), places=7)
            self.assertEqual({n: parts[n] for n in TERMS}, found)
        with self.assertRaises(ValueError):
            ht.hinge_loss(self.output, self.sample, imk={"weights": {"imk_flow": 1.0}})
        with self.assertRaises(ValueError):
            ht.hinge_loss(self.output, self.sample, imk={"weights": weights, "indicator": "reference"})

    def test_the_reference_has_no_loss_with_the_terms_on(self):
        exact = {"moment_ratio": self.sample["moment_ratio"].clone(), "plastic": self.sample["plastic"].clone(),
                 "floor_drift": torch.nan_to_num(self.sample["floor_drift"])}
        weights = dict.fromkeys(TERMS, 1.0)
        # the stored reference carries rounding-level plastic rotation (about 1e-9 of 0.01 rad) on elastic steps:
        # the self-consistency form sees it, the "both" form measures beyond it and is exactly zero
        total, parts = ht.hinge_loss(exact, self.sample, imk={"weights": weights, "indicator": "predicted"})
        self.assertLess(float(total), 1e-7, parts)
        self.assertEqual(float(ht.hinge_loss(exact, self.sample, imk={"weights": weights})[0]), 0.0)

    def test_a_model_trains_with_the_terms(self):
        torch.manual_seed(0)
        s = self.sample
        model = HingeModel(node_dim=s["node_x"].shape[1], edge_dim=s["edge_attr"].shape[1], spring_dim=s["spring_x"].shape[1],
                           global_dim=s["global_x"].shape[0], motion_dim=s["ground_motion"].shape[1], hidden=16,
                           graph_layers=1, frame_hidden=16, frame_layers=1, frame_out=8, hinge_embed=8, hinge_hidden=8)
        index = torch.tensor([0, 5, 11, 30])
        loss, parts = ht.hinge_loss(model(s, index), s, index, imk={"weights": dict.fromkeys(TERMS, 0.05)})
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(set(TERMS) | {"data_total"} <= set(parts))


class Scores(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.design = hs.load_design(fixture.write_design(self.root, "two", stories=2, seed=4, intensity=1.6))
        self.reference = hs.targets(self.design, hs.load_run(self.design, "r1"))

    def test_the_reference_is_consistent_and_a_creeping_prediction_is_not(self):
        m, p = self.reference
        classes = hd.build_graph(self.design).spring_class
        summary = he.record_summary(he.spring_metrics(self.reference, self.reference, self.design), classes)["all"]
        for who in ("pred", "true"):                        # zero to the rounding of the stored float32 histories
            self.assertLess(summary[f"imk_sign_share_{who}"], 1e-6)
            self.assertLess(summary[f"imk_unload_share_{who}"], 1e-6)
            self.assertLess(summary[f"imk_preyield_mean_{who}"], 1e-6)
            self.assertLess(summary[f"imk_backbone_excess_mean_{who}"], 1e-6)
        for limit in he.PHYSICAL_YIELD_RAD:
            if summary[f"yield_recall_{limit:g}rad"] is not None:
                self.assertEqual((summary[f"yield_precision_{limit:g}rad"], summary[f"yield_recall_{limit:g}rad"],
                                  summary[f"yield_f1_{limit:g}rad"]), (1.0, 1.0, 1.0))
        self.assertIsNotNone(summary["yield_recall_0.0005rad"])            # the fixture at this intensity yields
        creep = p + 0.01 * np.arange(len(p))[:, None]                        # plastic rotation grows at every step
        late = he.record_summary(he.spring_metrics((m, creep), self.reference, self.design), classes)["all"]
        self.assertGreater(late["imk_unload_share_pred"], 0.0)
        self.assertGreater(late["imk_preyield_mean_pred"], 0.0)
        self.assertGreater(late["imk_sign_share_pred"], 0.0)
        self.assertEqual(late["imk_unload_share_true"], summary["imk_unload_share_true"])
        self.assertGreater(late["imk_elastic_path_median_pred"], late["imk_elastic_path_median_true"])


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

    def base(self, output, epochs=3):
        return ["--inventory", self.inventory, "--output", output, "--hinge-cell", "gru", "--seed", 2, "--epochs", epochs,
                "--device", "cpu", "--springs-per-step", 6, "--hidden", 16, "--graph-layers", 1, "--frame-hidden", 16,
                "--frame-out", 8, "--hinge-embed", 8, "--hinge-hidden", 8, "--checkpoint-every", 1, "--no-evaluate-train"]

    IMK = ["--imk-sign-weight", 0.05, "--imk-unload-weight", 0.05, "--imk-preyield-weight", 0.05,
           "--imk-backbone-weight", 0.1, "--imk-ramp-epochs", 2]

    def test_the_ramp_the_logged_terms_and_selection_on_the_data_loss(self):
        output = self.root / "imk"
        self.run_main(*self.base(output), *self.IMK)
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(config["imk_weights"], {"imk_sign": 0.05, "imk_unload": 0.05, "imk_preyield": 0.05, "imk_backbone": 0.1})
        self.assertEqual((config["imk_indicator"], config["imk_ramp_epochs"]), ("both", 2))
        self.assertEqual(config["selection_rule"], trainer.IMK_SELECTION_RULE)
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        self.assertEqual([row["imk_scale"] for row in history], [0.0, 0.5, 1.0])
        for row in history:
            self.assertTrue(set(TERMS) | {"data_total"} <= set(row["train"]) and set(TERMS) <= set(row["validation"]))
        expected = min(range(len(history)), key=lambda k: history[k]["validation"]["data_total"]) + 1
        self.assertEqual(history[-1]["best_epoch"], expected)
        self.assertTrue((output / "evaluation" / "validation_summary.json").is_file())
        summary = json.loads((output / "evaluation" / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertIn("imk_unload_share_pred", summary["overall_buildings_weighted_equally"]["all"])

    def test_the_default_run_keeps_the_selection_rule_and_logs_no_terms(self):
        output = self.root / "default"
        self.run_main(*self.base(output, epochs=1))
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(config["selection_rule"], trainer.SELECTION_RULE)
        self.assertEqual(config["imk_weights"], dict.fromkeys(TERMS, 0.0))
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        self.assertEqual(set(history[0]["train"]), {"moment", "plastic", "peak", "floor", "total"})
        self.assertNotIn("imk_scale", history[0])

    def test_resume_refuses_other_imk_settings_and_reads_an_earlier_run_as_imk_off(self):
        output = self.root / "imk_resume"
        self.run_main(*self.base(output, epochs=1), *self.IMK)
        changed = [("0.2" if a == 0.05 and k == 1 else a) for k, a in enumerate(self.IMK)]
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1), *changed, "--resume")
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1), *self.IMK, "--imk-indicator", "predicted", "--resume")
        # a run started before the IMK options existed: its settings have no IMK keys; it resumes with them off
        earlier = self.root / "earlier"
        self.run_main(*self.base(earlier, epochs=2))
        (earlier / "evaluation").rename(earlier / "evaluation_first")
        (earlier / "resources.json").unlink()
        state = st.load_checkpoint(earlier / "checkpoints" / "epoch_0001.pt")
        for key in ("imk_weights", "imk_indicator", "imk_ramp_epochs"):
            state["settings"].pop(key)
        st.save_checkpoint(earlier / "last.pt", **{k: v for k, v in state.items() if k != "schema"})
        self.run_main(*self.base(earlier, epochs=2), "--resume")
        self.assertTrue((earlier / "resources.json").is_file())
        with self.assertRaises(SystemExit):
            st.save_checkpoint(earlier / "last.pt", **{k: v for k, v in state.items() if k != "schema"})
            self.run_main(*self.base(earlier, epochs=2), *self.IMK, "--resume")

    def test_the_ramp_factor(self):
        self.assertEqual([trainer.imk_scale(e, 10) for e in (1, 2, 11, 40)], [0.0, 0.1, 1.0, 1.0])
        self.assertEqual(trainer.imk_scale(1, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
