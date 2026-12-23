"""Concrete edition boundaries at the CLI and controller. All evaluators are test doubles."""
import importlib.util
import json
from pathlib import Path

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Genetic_Generation as gen
from Design import Genetic_Search as ga
from Design import Grouped_Design as gd
from Model import Member_Groups as mg


@pytest.fixture
def runner(tmp_path_factory):
    from test_risk_category_option import CASE, V2
    # Generation reserves room for a 64-character topology digest under Windows MAX_PATH.
    tmp_path = tmp_path_factory.mktemp("ga")
    path = Path(gen.__file__).resolve().parents[1] / "tools" / "genetic_design_search" / "run.py"
    spec = importlib.util.spec_from_file_location("aci_runner_under_test", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    case = tmp_path / "case.json"
    case.write_text(json.dumps(CASE), encoding="utf-8")
    snapshot = dict(vars(sp))
    mg.clear()
    try:
        def arguments(engine, *extra):
            return cli.parser().parse_args([
                "--engine", engine, "--case-file", str(case), "--profile", V2,
                "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6",
                "--seed-beam", "16", "30", "5", "--output-dir", str(tmp_path / "out"), *extra])
        yield cli, arguments
    finally:
        mg.clear()
        for key in set(vars(sp)) - set(snapshot):
            delattr(sp, key)
        vars(sp).update(snapshot)


@pytest.mark.parametrize("edition", [aci.LEGACY, aci.REDESIGN])
def test_prepare_then_direct_heuristic_run_respects_edition(runner, monkeypatch, edition):
    cli, arguments = runner
    args = arguments("heuristic_v2", "--aci-edition", edition)
    seen = []

    def search(*args, **kwargs):
        seen.append(aci.basis())
        return {"stop": "stub"}

    monkeypatch.setattr(ga, "search", search)
    with aci.use(aci.LEGACY if edition == aci.REDESIGN else aci.REDESIGN):
        previous = aci.basis()
        prepared = cli.prepare(args)
        assert aci.basis() == previous
        assert cli.run_v2(args, *prepared) == 0
        assert aci.basis() == previous
    assert len(seen) == 1
    if edition == aci.REDESIGN:
        assert seen[0] == prepared[-1]["design_basis"] == prepared[-1]["evaluation_identity"]["policy"]["design_basis"]
    else:
        assert seen[0]["concrete"] == "ACI 318-19" and "design_basis" not in prepared[-1]


def test_supplemental_placement_is_explicit_in_grouped_request(runner):
    cli, arguments = runner
    opt = ("--slab-placement", aci.LOCAL_PLACEMENT)
    with pytest.raises(ValueError, match="318-25"):
        cli.prepare(arguments("heuristic_v2", *opt))
    def request(*flags):
        _, cfg, _, item = cli.prepare(arguments("heuristic_v2", "--aci-edition", aci.REDESIGN, *flags))
        policy = item["evaluation_identity"]["policy"]["floor_analysis"]
        assert cfg.floor_analysis.slab_placement == policy.get("slab_placement")
        return policy
    assert "slab_placement" not in request()
    assert request(*opt)["slab_placement"] == aci.LOCAL_PLACEMENT


def test_plan_only_calls_public_prepare_without_running_search(runner, monkeypatch):
    cli, arguments = runner
    args = arguments("heuristic_v2", "--aci-edition", aci.REDESIGN, "--plan-only")
    seen = []
    def prepare(args):
        seen.append(aci.is_2025())
        return None, None, None, {}

    monkeypatch.setattr(cli, "prepare", prepare)
    monkeypatch.setattr(ga, "search", lambda *a, **k: pytest.fail("plan-only launched a search"))
    assert cli.run(args) == 0 and seen == [True]
    assert not args.output_dir.exists() and not aci.is_2025()


def test_controller_rejects_a_changed_basis_before_acquiring_lease(runner):
    cli, arguments = runner
    args = arguments("generation_v3", "--aci-edition", aci.REDESIGN)
    seed, cfg, config, request = cli.prepare(args)
    with aci.use(aci.REDESIGN):
        controller = gen.GenerationRun(seed, cfg, config, args.output_dir, case_id="fixture", basis=request["basis"])
        controller.basis["design_basis"]["errata_through"] = "changed"
        with pytest.raises(ValueError, match="after the search basis was frozen"):
            controller.start()
    assert not args.output_dir.exists()


@pytest.mark.parametrize("engine", ["heuristic_v2", "generation_v3"])
def test_mismatched_edition_is_refused_before_creating_output(runner, engine):
    cli, arguments = runner
    args = arguments(engine, "--aci-edition", aci.REDESIGN)
    prepared = cli.prepare(args)
    run = cli.run_v2 if engine == "heuristic_v2" else cli.run_v3
    args.aci_edition = aci.LEGACY
    with pytest.raises(ValueError, match="ACI edition"):
        run(args, *prepared)
    args.aci_edition = aci.REDESIGN
    if engine == "generation_v3":
        prepared[-1]["basis"]["contract_version"] = "older-contract"
    else:
        prepared[-1]["evaluation_identity"]["policy"].pop("design_basis")
    with pytest.raises(ValueError, match="ACI edition"):
        run(args, *prepared)
    assert not args.output_dir.exists() and not aci.is_2025()


@pytest.mark.parametrize("nested", [False, True])
def test_generation_counts_raising_evaluator_work_and_detects_edited_resume(runner, monkeypatch, nested):
    cli, arguments = runner
    args = arguments("generation_v3", "--aci-edition", aci.REDESIGN, "--evaluation-error-limit", "1")
    prepared = cli.prepare(args)
    calls = []

    def synthetic_error(state, cfg, context, **kwargs):
        calls.append(aci.basis())
        cache = context.setdefault(aci.REDESIGN_ID, {}) if nested else context
        cache["floor_solves"] = cache.get("floor_solves", 0) + 3
        raise RuntimeError("synthetic evaluator raised after spending three units")

    monkeypatch.setattr(gd, "evaluate_candidate", synthetic_error)
    assert cli.run_v3(args, *prepared) == cli.EXIT_ERROR_BOUND
    assert calls == [prepared[-1]["design_basis"]] and not aci.is_2025()
    result = json.loads((args.output_dir / "result.json").read_text(encoding="utf-8"))
    assert result["counts"]["solves"]["floor"] == 3
    request_path = args.output_dir / "request.json"
    saved = json.loads(request_path.read_text(encoding="utf-8"))
    with aci.use(aci.REDESIGN):
        assert gen.request_refusal(args.output_dir, saved["sha256"]) is None
    saved["basis"]["design_basis"]["errata_through"] = "unverified"
    request_path.write_text(cli.dump(saved), encoding="utf-8")
    args.resume = True
    with pytest.raises(ValueError, match="saved request differs"):
        cli.run_v3(args, *prepared)
    assert len(calls) == 1 and not aci.is_2025()
