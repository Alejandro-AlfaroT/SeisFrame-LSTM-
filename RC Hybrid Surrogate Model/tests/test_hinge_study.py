"""The 75-building hinge study pipeline (2026-11-16): fixed modal slots with presence flags, the frozen inventory and its
split isolation, the GRU and LSTM hinge cells with paired initialisation, the bounded run cache, and resumable
training. Every case runs on the small consistent fixture of hinge_fixture.py, on the CPU.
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
import hinge_fixture as fx  # noqa: E402  (puts the model root on the path)
from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate import hinge_evaluation as he  # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
from rc_hybrid_surrogate.hinge_model import HingeModel  # noqa: E402
import train_hinge_study as trainer  # noqa: E402
import compare_hinge_study as compare  # noqa: E402

SMALL = dict(hidden=16, graph_layers=1, frame_hidden=16, frame_layers=2, frame_out=8, hinge_embed=8, hinge_hidden=8)


def with_modes(folder, modes, seed=0):
    """Rewrites the modal block of a fixture design to hold ``modes`` modes."""
    path = folder / hs.DESIGN_NPZ
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    rng = np.random.default_rng(seed)
    n, stories = len(arrays["spring_material_tag"]), len(arrays["floor_level"])
    arrays.update({"modal_period_sec": np.linspace(1.0, 0.1, modes),
                   "modal_mass_ratio": np.column_stack([np.linspace(0.8, 0.01, modes), np.linspace(0.7, 0.02, modes), np.full(modes, np.nan)]),
                   "modal_gamma": np.ones((modes, 2)), "modal_floor_shape": np.zeros((modes, stories, 3)),
                   "spring_modal_share": rng.normal(size=(n, modes, 2)) * arrays["spring_command"][:, hs.FY_POS][:, None, None]})
    np.savez(path, **arrays)
    return folder


def write_cohort(root, designs):
    """designs: [(design_id, split, stories, modes, events)] -> (inventory path, {design_id: folder})."""
    samples, design_sha, folders = [], {}, {}
    for number, (design_id, split, stories, modes, events) in enumerate(designs):
        runs = [(f"r{k}_{event.replace(' ', '')}", event) for k, event in enumerate(events)]
        folder = with_modes(fx.write_design(root / "samples", design_id, stories=stories, runs=runs, rows=30, seed=number,
                                            modal=True), modes, seed=number)
        folders[design_id] = folder
        design_sha[design_id] = {"design_npz": st.file_sha256(folder / hs.DESIGN_NPZ),
                                 "design_json": st.file_sha256(folder / hs.DESIGN_JSON)}
        for run_id, event in runs:
            samples.append({"design_id": design_id, "run_id": run_id, "job_id": f"{design_id}__{run_id}", "split": split,
                            "event": event, "intensity": "dbe", "scale_factor": 1.0, "design_folder": str(folder),
                            "run_npz_sha256": st.file_sha256(folder / hs.RUNS_DIR / f"{run_id}.npz"),
                            "run_json_sha256": st.file_sha256(folder / hs.RUNS_DIR / f"{run_id}.json"), "review_flags": []})
    inventory = {"schema": st.INVENTORY_SCHEMA, "train_designs": [d[0] for d in designs if d[1] == "train"],
                 "validation_designs": [d[0] for d in designs if d[1] == "validation"],
                 "modal_slots": max(d[3] for d in designs), "samples": samples, "design_sha256": design_sha}
    path = root / "inventory.json"
    path.write_text(json.dumps(inventory, indent=1), encoding="utf-8")
    return path, folders


COHORT = [("d_train_a", "train", 2, 3, ("Landers", "Northridge")), ("d_train_b", "train", 3, 5, ("Landers", "Northridge")),
          ("d_valid", "validation", 2, 4, ("San Fernando",))]


class ModalSlots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory_path, self.folders = write_cohort(self.root, COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def graphs(self, slots):
        return {d: hd.build_graph(hs.load_design(f), ("base", "members", "modal"), slots) for d, f in self.folders.items()}

    def test_designs_of_different_mode_counts_get_the_same_columns_and_presence(self):
        graphs = self.graphs(5)
        widths = {g.spring_x.shape[1] for g in graphs.values()}
        self.assertEqual(len(widths), 1)
        names = graphs["d_train_a"].spring_names
        self.assertEqual(sum(n.endswith("_present") for n in names), 5)
        a = graphs["d_train_a"]
        for k in range(1, 6):
            share = [names.index(f"mode_{k}_share_x_over_my"), names.index(f"mode_{k}_share_y_over_my")]
            flag = names.index(f"mode_{k}_present")
            self.assertEqual(bool(a.spring_present[share[0]]), k <= 3)
            self.assertTrue(np.all(a.spring_x[:, flag] == float(k <= 3)))
            if k > 3:
                self.assertTrue(np.all(a.spring_x[:, share] == 0.0))

    def test_statistics_use_present_values_only_and_absent_values_standardise_to_zero(self):
        graphs = self.graphs(5)
        train = [graphs["d_train_a"], graphs["d_train_b"]]
        stats = hd.fit_statistics(train)
        names = train[0].spring_names
        k4 = names.index("mode_4_share_x_over_my")
        only_b = graphs["d_train_b"].spring_x[:, k4].astype(np.float64)
        self.assertAlmostEqual(float(stats["spring_mean"][k4]), float(only_b.mean()), places=4)
        self.assertAlmostEqual(float(stats["spring_std"][k4]), float(only_b.std()), places=3)
        spring, _edge, _global = hd.standardise(graphs["d_train_a"], stats)
        self.assertTrue(np.all(spring[:, k4] == 0.0))
        self.assertTrue(np.all(np.isfinite(spring)))

    def test_widths_that_differ_are_refused_and_too_many_modes_are_refused(self):
        graphs = self.graphs(None)
        with self.assertRaises(hd.DataError):
            hd.fit_statistics([graphs["d_train_a"], graphs["d_train_b"]])
        with self.assertRaises(hs.SampleError):
            hd.build_graph(hs.load_design(self.folders["d_train_b"]), ("base", "members", "modal"), 4)


class Inventory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path, self.folders = write_cohort(self.root, COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def test_splits_are_whole_buildings(self):
        inventory = st.load_inventory(self.path)
        train = {inventory.info[k]["design_id"] for k in inventory.samples["train"]}
        validation = {inventory.info[k]["design_id"] for k in inventory.samples["validation"]}
        self.assertEqual(train, {"d_train_a", "d_train_b"})
        self.assertEqual(validation, {"d_valid"})
        self.assertFalse(train & validation)
        self.assertEqual(inventory.modal_slots, 5)

    def test_a_building_in_both_splits_or_on_the_wrong_side_is_refused(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        both = dict(data, validation_designs=data["validation_designs"] + ["d_train_a"])
        self.path.write_text(json.dumps(both), encoding="utf-8")
        with self.assertRaises(st.InventoryError):
            st.load_inventory(self.path)
        wrong = json.loads(json.dumps(data))
        wrong["samples"][0]["split"] = "validation"
        self.path.write_text(json.dumps(wrong), encoding="utf-8")
        with self.assertRaises(st.InventoryError):
            st.load_inventory(self.path)

    def test_a_design_without_its_digests_is_refused(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        del data["design_sha256"]["d_train_a"]
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(st.InventoryError):
            st.load_inventory(self.path)

    def test_a_changed_file_is_refused(self):
        run = next((self.folders["d_valid"] / hs.RUNS_DIR).glob("*.json"))
        run.write_text(run.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaises(st.InventoryError):
            st.load_inventory(self.path)


class HingeCells(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        path, folders = write_cohort(root, COHORT)
        inventory = st.load_inventory(path)
        stats = hd.fit_statistics(hd.graphs_of(inventory.samples["train"], ("base", "members", "modal"), 5).values())
        cls.dataset = hd.HingeDataset(inventory.samples["train"], stats, ("base", "members", "modal"), modal_slots=5)
        cls.sample = cls.dataset[0]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, cell, seed=7, **extra):
        s = self.sample
        return HingeModel(node_dim=s["node_x"].shape[1], edge_dim=s["edge_attr"].shape[1], spring_dim=s["spring_x"].shape[1],
                          global_dim=s["global_x"].shape[0], motion_dim=s["ground_motion"].shape[1], hinge_cell=cell,
                          **SMALL, **extra).initialize(seed)

    def test_shared_modules_start_identical_whatever_the_cell(self):
        gru, lstm = self.model("gru"), self.model("lstm")
        g, l = gru.state_dict(), lstm.state_dict()
        shared = [k for k in g if not k.startswith("hinge.")]
        self.assertTrue(shared)
        for key in shared:
            self.assertTrue(torch.equal(g[key], l[key]), key)
        self.assertNotEqual(g["hinge.weight_ih_l0"].shape, l["hinge.weight_ih_l0"].shape)
        other = self.model("gru", seed=8).state_dict()
        self.assertFalse(torch.equal(g["head.0.weight"], other["head.0.weight"]))

    def test_initialize_leaves_the_global_random_state_alone(self):
        model = self.model("lstm")                 # building the layers draws from the global generator; initialize must not
        before = torch.get_rng_state()
        model.initialize(11)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_lstm_keeps_the_gravity_state_and_the_moment_bound(self):
        for cell in ("gru", "lstm"):
            out = self.model(cell)(self.sample)
            ratio = out["moment_ratio"]
            gravity = self.sample["spring_gravity_ratio"].clamp(-0.999 * 1.15, 0.999 * 1.15)
            self.assertTrue(torch.allclose(ratio[0], gravity, atol=1e-5), cell)
            self.assertTrue(torch.all(out["plastic"][0] == 0), cell)
            self.assertLess(float(ratio.abs().max()), 1.15)

    def test_lstm_subsets_and_chunks_equal_the_full_set(self):
        model = self.model("lstm").eval()
        with torch.no_grad():
            full = model(self.sample)
            index = torch.tensor([5, 1, 3])
            subset = model(self.sample, index)
            chunked = model.predict(self.sample, chunk=4)
        self.assertTrue(torch.allclose(subset["moment_ratio"], full["moment_ratio"][:, index], atol=1e-6))
        self.assertTrue(torch.allclose(chunked["plastic"], full["plastic"], atol=1e-6))

    def test_learned_cell_initializer_adds_counted_parameters(self):
        zero, learned = self.model("lstm"), self.model("lstm", lstm_cell_init="learned")
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(learned) - count(zero), 8 * 8 + 8)
        self.assertIsNone(zero.hinge_cell_start)
        for model in (zero, learned):
            out = model(self.sample)
            (out["moment_ratio"].sum() + out["plastic"].sum() + out["floor_drift"].sum()).backward()
            missing = [name for name, p in model.named_parameters() if p.grad is None]
            self.assertEqual(missing, [])

    def test_bounded_run_cache(self):
        dataset = hd.HingeDataset(self.dataset.samples, self.dataset.statistics, ("base", "members", "modal"),
                                  cache_runs=2, modal_slots=5)
        for item in range(len(dataset)):
            dataset[item]
        self.assertEqual(len(dataset._runs), 2)
        off = hd.HingeDataset(self.dataset.samples, self.dataset.statistics, ("base", "members", "modal"),
                              cache_runs=0, modal_slots=5)
        off[0]
        self.assertEqual(len(off._runs), 0)

    def test_evaluation_of_a_perfect_prediction(self):
        design = self.dataset.design(self.dataset.samples[0][0])[0]
        reference = (self.sample["moment_ratio"].numpy(), self.sample["plastic"].numpy())
        metrics = he.spring_metrics(reference, reference, design)
        summary = he.record_summary(metrics, self.sample["spring_class"].numpy())["all"]
        self.assertEqual(summary["moment_rmse"], 0.0)
        self.assertEqual(summary["plastic_rmse"], 0.0)
        if summary["yielded"]:
            self.assertEqual(summary["yield_recall"], 1.0)
            self.assertEqual(summary["first_yield_abs_error_sec_median"], 0.0)
        self.assertEqual(summary["plastic_peak_pos_signed_error_median"], 0.0)
        overall = he.aggregate([{"design_id": "a", "run_id": "r", "event": "e", "intensity": "dbe", "summary": {"all": summary}},
                                {"design_id": "b", "run_id": "r", "event": "e", "intensity": "dbe", "summary": {"all": summary}}])
        self.assertEqual(overall["buildings"], 2)

    def test_the_overall_spread_is_across_buildings(self):
        rec = lambda d, value: {"design_id": d, "run_id": "r" + str(value), "event": "e", "intensity": "dbe",
                                "summary": {"all": {"moment_rmse": value}}}
        # building a: records 1 and 3 (mean 2); building b: records 6 and 6 (mean 6)
        out = he.aggregate([rec("a", 1.0), rec("a", 3.0), rec("b", 6.0), rec("b", 6.0)])
        overall = out["overall_buildings_weighted_equally"]["all"]
        self.assertEqual(overall["moment_rmse"], 4.0)
        self.assertAlmostEqual(overall["moment_rmse_sd"], float(np.std([2.0, 6.0], ddof=1)))
        self.assertEqual(overall["moment_rmse_n"], 2)
        self.assertAlmostEqual(out["by_building"]["a"]["all"]["moment_rmse_sd"], float(np.std([1.0, 3.0], ddof=1)))


class ResumableTraining(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory, _ = write_cohort(self.root, COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return trainer.main([str(a) for a in argv])

    def base(self, output, cell="lstm", epochs=2):
        return ["--inventory", self.inventory, "--output", output, "--hinge-cell", cell, "--seed", 3, "--epochs", epochs,
                "--device", "cpu", "--springs-per-step", 6, "--hidden", 16, "--graph-layers", 1, "--frame-hidden", 16,
                "--frame-out", 8, "--hinge-embed", 8, "--hinge-hidden", 8, "--checkpoint-every", 1, "--no-evaluate-train"]

    def test_comparison_uses_full_inventory_identity_before_writing(self):
        gru, lstm = self.root / "gru", self.root / "lstm"
        for run in (gru, lstm):
            self.run_main(*self.base(run, cell=run.name, epochs=1))
        with contextlib.redirect_stdout(io.StringIO()):
            compare.main([str(self.root / "paired"), str(gru), str(lstm)])
        self.assertIn("1 pair(s)", (self.root / "paired.md").read_text(encoding="utf-8"))

        config_path = lstm / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        digest = config["settings"]["inventory_sha256"]
        # Different inventory with the same twelve characters shown in the report.
        config["settings"]["inventory_sha256"] = digest[:-1] + ("0" if digest[-1] != "0" else "1")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "different inventories"):
            compare.main([str(self.root / "mixed"), str(gru), str(lstm)])
        self.assertFalse(list(self.root.glob("mixed.*")))

    def test_stopping_and_resuming_gives_the_uninterrupted_result(self):
        straight, split = self.root / "straight", self.root / "split"
        self.run_main(*self.base(straight))
        self.run_main(*self.base(split))
        # the same run stopped after epoch 1: put last.pt back to its epoch-1 state, then resume
        (split / "evaluation").rename(split / "evaluation_first")
        (split / "resources.json").rename(split / "resources_first.json")
        epoch1 = st.load_checkpoint(split / "checkpoints" / "epoch_0001.pt")
        st.save_checkpoint(split / "last.pt", **{k: v for k, v in epoch1.items() if k != "schema"})
        self.run_main(*self.base(split), "--resume")
        a = st.load_checkpoint(straight / "last.pt")["model"]
        b = st.load_checkpoint(split / "last.pt")["model"]
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        history = json.loads((split / "history.json").read_text(encoding="utf-8"))
        self.assertEqual([row["epoch"] for row in history], [1, 2])
        self.assertTrue((split / "resume_log.json").is_file())
        self.assertTrue((split / "evaluation" / "validation_summary.json").is_file())

    def test_resume_refuses_other_settings_or_inventory_and_a_new_run_refuses_an_existing_folder(self):
        output = self.root / "run"
        self.run_main(*self.base(output, epochs=1))
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1))
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, cell="gru", epochs=1), "--resume")
        with self.assertRaises(SystemExit):
            self.run_main(*[("--lr" if a == "--seed" else a) for a in self.base(output, epochs=1)][:0],
                          *self.base(output, epochs=1), "--lr", "0.01", "--resume")
        data = json.loads(self.inventory.read_text(encoding="utf-8"))
        data["phase"] = "edited"
        self.inventory.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=1), "--resume")

    def test_the_history_records_the_rate_each_epoch_used(self):
        output = self.root / "lr"
        self.run_main(*self.base(output, epochs=2), "--lr", "0.002")
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(history[0]["lr"], 0.002)
        self.assertLess(history[1]["lr"], 0.002)

    def test_an_interrupted_final_evaluation_is_moved_aside_and_run_again(self):
        output = self.root / "eval"
        self.run_main(*self.base(output, epochs=1))
        (output / "resources.json").unlink()                       # stopped during the final evaluation
        (output / "evaluation" / "validation_summary.json").unlink()
        self.run_main(*self.base(output, epochs=1), "--resume")
        self.assertTrue((output / "resources.json").is_file())
        self.assertTrue((output / "evaluation" / "validation_summary.json").is_file())
        self.assertTrue(any(p.name.startswith("evaluation.incomplete_") for p in output.iterdir()))
        last = st.load_checkpoint(output / "last.pt")
        self.assertEqual(last["best_epoch"], 1)
        self.assertIsNotNone(last["best_model"])
        self.assertEqual(len(last["history"]), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_random_state_restores_from_a_checkpoint_read_onto_the_gpu(self):
        generator = torch.Generator().manual_seed(5)
        torch.randperm(10, generator=generator)
        path = self.root / "state.pt"
        st.save_checkpoint(path, random_state=st.capture_random_state(generator))
        expected = torch.randperm(10, generator=generator)
        state = st.load_checkpoint(path, "cuda")
        fresh = torch.Generator()
        st.restore_random_state(state["random_state"], fresh)
        self.assertTrue(torch.equal(torch.randperm(10, generator=fresh), expected))

    def test_smoke_runs_take_training_buildings_only(self):
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(self.root / "smoke", epochs=1), "--smoke-designs", "d_valid")
        self.run_main(*self.base(self.root / "smoke2", epochs=1), "--smoke-designs", "d_train_a")
        config = json.loads((self.root / "smoke2" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["samples"], {"train": 2, "validation": 0})


if __name__ == "__main__":
    unittest.main()
