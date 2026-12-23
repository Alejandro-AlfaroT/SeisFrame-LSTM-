# SeisFrame

SeisFrame predicts how reinforced concrete buildings respond to earthquakes. The
current model predicts member-end moment and plastic rotation histories together
with story drift. Its training samples come from nonlinear time-history analysis
(NTHA) of three-dimensional frames in OpenSeesPy.

## From a building to a trained model

| Stage | Where to start | What to keep |
| --- | --- | --- |
| Sample building geometries | [build_lhs_pilot.py](RC%20Structure/tools/build_lhs_pilot.py) | Screening manifest, sampling seed and shard assignments |
| Design grouped members | [Genetic design search](RC%20Structure/tools/genetic_design_search/README.md) | Request, candidate records, check results and selected record |
| Prepare earthquake inputs | [Ground motion catalog](RC%20Structure/Ground_Motions/README.md) | PEER record IDs, component files, time steps and scales |
| Build and run a saved design | [export_design.py](RC%20Structure/tools/hinge_samples/export_design.py) | Design, gravity state, modes, paired motion, solver status and hinge histories |
| Check the samples | [Hinge sample format](RC%20Structure/Data_Generation/Hinge_Sample.py) and [force screen](RC%20Structure/tools/hinge_samples/screen_summary.py) | Design and run files, flags, and a reviewed training inventory |
| Train and evaluate | [ML guide](RC%20Hybrid%20Surrogate%20Model/README.md) | Inventory, split, configuration, checkpoints and validation results |

The frame model uses a graph encoder and an LSTM. The hinge model uses the frame
history to update each hinge's state. The capstone used a GRU for that step.
Use `train_hinge_study.py` for an inventory-based study and `train_hinges.py` for
a pilot with explicit holdouts. The earlier roof-displacement model has its own
data format and trainer, `train.py`.

## Check the setup without launching a design or simulation

Run these PowerShell commands from the repository root. Create the environment
once, then activate it in each new shell.

```powershell
conda env create -f "RC Structure/environment-generation.yml"
conda activate OpPy
python "RC Structure/Main.py" --plan-only
python "RC Structure/Ground_Motion_Main.py" --catalog-summary
python "RC Structure/tools/hinge_samples/export_design.py" run --help
```

On Windows, `./run_rc_structure.ps1 --plan-only` also previews a single grouped
building. Without the flag, the launcher starts the grouped design and its
gravity and modal checks. Use the saved-design exporter for earthquake analysis.

## Preview a redesign

This example creates a one-case roster in a fresh directory, then checks the
genetic search request. Choose another name if the directory already exists.
The seed dimensions are example inputs in inches and the strengths are in ksi.

```powershell
$roster = 'RC Structure/outputs/preview'
python "RC Structure/tools/build_lhs_pilot.py" --count 1 --shards 1 --seed 42 --name preview --out $roster
python "RC Structure/tools/genetic_design_search/run.py" --engine generation_v3 `
  --manifest "$roster/screening_plan.json" --case-id case_0001 --grouping system_three_story_v1 `
  --seed-column 30 30 6 --seed-beam 16 30 5 --aci-edition 318-25 `
  --max-evaluations 128 --max-generations 42 --max-wall-seconds 86400 --plan-only
```

The example supplies the redesign limits explicitly. The controller checks
elapsed time between steps, so an evaluation in progress may finish after the
limit. The default concrete basis remains ACI 318-19. The 318-25 option covers
the conventional grouped design path. A passing search candidate still needs
engineering review before release for generation.

## Reproducing a run

- Use the analysis profile, risk category, grouping, lateral design basis,
  damping policy and force screen saved for that run. The defaults differ from
  the capstone settings. The capstone used Risk Category II,
  `perimeter_leaning_gravity_v1`, `initial_modal_damping_cap_025_v1` and
  `sample_peak_over_phi_vn_v1`. A force flag stays with the sample.
- The exporter's `design` command builds a saved grouped record and writes its
  design files. Its `run` command adds one scaled pair of horizontal components.
  Diagnostic runs on unreleased designs retain that status. Keep the raw records,
  outputs, checkpoints and inventories separately from Git.
- Saved designs and calibration plans check source versions. Use
  [source_fingerprint.py](RC%20Structure/tools/source_fingerprint.py) to compare
  machines. Keep the original checkout and inputs for a frozen run.

## Other supported workflows

- [Grouped batches](RC%20Structure/tools/run_grouped_batch.py) and
  [uniform verification](RC%20Structure/Design/Verify_Designs.py) use the
  matching screening manifest. The checked-in pilot is historical. Generate a
  new manifest when the population changes.
- [Weighted intensity calibration](RC%20Structure/tools/multi_device_calibration/README.txt)
  selects scales for saved designs. [Fixed-design diagnostics](RC%20Structure/Analysis/Fixed_Design_Diagnostics.py)
  support directional pushovers and individual earthquake records.
- [Parameterized generation](RC%20Structure/Data_Generation/MULTI_DEVICE_SETUP.md)
  and the hybrid exporter support the earlier roof model.
- [SeisFrame Studio](SeisFrame%20Studio/README.md) runs inference and displays
  results. The [analysis kit](structural-analysis-kit/README.md) inspects saved
  datasets. [CORTEX](cortex/README.md) manages research notes.

## Development

With the ML dependencies installed, run tests from the repository root.
The structural suite uses pytest in addition to the generation dependencies.
Some integration tests require local records or solver fixtures.

```powershell
Push-Location "RC Structure"
try { python -m pytest tests } finally { Pop-Location }
python -m unittest discover -s "RC Hybrid Surrogate Model/tests"
```

Run `python code_map/build_code_map.py` to write `code_map/CODE_MAP.md`. The output
is generated on your computer and is not stored in Git.
It indexes imports and script references in both Python trees. Command-line
tools can have no incoming imports and still be part of a workflow.
