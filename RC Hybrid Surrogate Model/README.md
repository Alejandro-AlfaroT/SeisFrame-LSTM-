# RC Hybrid Surrogate Model

Run these PowerShell examples from the repository root with the OpPy environment
active. Install the additional packages from `RC Hybrid Surrogate Model/requirements.txt`.
The examples use local datasets and run folders that are excluded from Git.

| Task | Script | Input |
|---|---|---|
| Train or resume the capstone hinge model | `train_hinge_study.py` | Frozen training and validation inventory |
| Train a pilot with explicit event and building holdouts | `train_hinges.py` | Folder of hinge samples |
| Compare GRU and LSTM runs with paired seeds | `compare_hinge_study.py` | Finished study directories from one inventory |
| Build roof features | `build_engineered_features.py` | Parameterized samples and modal diagnostics |
| Train and test the earlier roof model | `train.py`, `evaluate.py` | Hybrid samples, engineered features and saved split |
| Export parameter embeddings | `export_raw_embeddings.py` | Parameterized samples |

```powershell
$ml = 'RC Hybrid Surrogate Model'
python -m unittest discover -s "$ml/tests"
```

The tests use small fixtures. To inspect training options without starting a run,
use `python "$ml/train_hinge_study.py" --help`.

## Hinge training and evaluation

[`export_design.py`](../RC%20Structure/tools/hinge_samples/export_design.py) writes
the design and run files for `seisframe_hinge_sample_v1`. Each building has
`design.json` and `design.npz`, with paired JSON and NPZ files per record in
`runs/`. The reader converts moment and rotation into a signed moment ratio
and plastic rotation. A frame LSTM provides the history used by the hinge cells.

The study trainer checks the frozen inventory
(`seisframe_hinge_training_inventory_v1`) and file digests before fitting
statistics on the training buildings. Every record from a given building stays
in one split. The capstone inventory contains 2,531 training records from 511
buildings and 315 validation records from 63 buildings. The held-out test buildings are scored separately.

The following command starts a **new full training run** with the capstone
settings. Set `$inventory` to the local inventory with valid design folder paths.
Use a fresh output directory for each run.

```powershell
$inventory = 'research/ntha1000b_combined_run_20261124/inventory/inventory_ntha1000b_ext1_no_extreme.json'
python "$ml/train_hinge_study.py" --inventory $inventory --output "$ml/outputs/hinge_gru_new" `
  --hinge-cell gru --seed 1 --epochs 500 --weight-decay 0.03 --springs-per-step 80 `
  --story-weight 0.25 --early-stop-patience 80 --checkpoint-every 5 --eval-chunk 96
```

- To resume an interrupted run, repeat its settings and output path with
  `--resume`. The trainer loads `last.pt` after checking the inventory and settings.
- `best.pt` holds the checkpoint with the lowest validation data loss. Scores
  are averaged across records within each building, then across buildings.
  The story-drift and optional IMK loss terms are excluded from selection.
  The original 500-epoch run selected epoch 498.
- The trainer writes validation summaries, per-record and per-building
  metrics, and example plots under `evaluation/`. OpenSeesPy also enables
  the IMK replay figures. `resources.json` records completion.
- For inference, [SeisFrame Studio](../SeisFrame%20Studio/README.md) uses the
  checkpoint, its sibling `config.json`, and the corresponding inventory.
  The trainer records source digests for each run. The ablations change the
  training sources, and the original checkpoint still loads with its saved configuration.

For samples without a frozen inventory, `train_hinges.py --samples ROOT
--output NEW_DIR` accepts `--validation-designs`, `--validation-events`,
`--test-designs` and `--test-events`. Specify the intended holdouts explicitly.
With no validation records the pilot selects on training loss.

### Local hinge ablations

Both hinge trainers default to the original shared cell. To compare against
epoch 498, use the same inventory, seed, loss weights and schedule as above.
Use a fresh output directory per variant. With `$ml` and `$inventory` set as
above, this command starts a full training run with all three switches enabled.

```powershell
python "$ml/train_hinge_study.py" --inventory $inventory --output "$ml/outputs/hinge_split_film_story" `
  --hinge-cell gru --seed 1 --epochs 500 --weight-decay 0.03 --springs-per-step 80 `
  --story-weight 0.25 --early-stop-patience 80 --checkpoint-every 5 --eval-chunk 96 `
  --graph-layers 3 --hinge-hidden 80 --role-split --film --story-context
```

Keep graph depth and hinge width fixed when comparing the three switches.
Counts below use the original 64 spring inputs, including 11 modal slots.
Each message-passing layer accounts for 115,456 parameters. Removing one
reduces the graph encoder from 499,200 to 383,744.

| Graph layers / hinge width | Role split | FiLM | Story context | Trainable parameters |
|---|---|---|---|---:|
| 4 / 64 (epoch 498) | Off | Off | Off | 1,016,964 |
| 3 / 64 | Off | Off | Off | 901,508 |
| 3 / 64 | On | On | On | 955,814 |
| 3 / 80 | Off | Off | Off | 919,076 |
| 3 / 80 | On | Off | Off | 981,238 |
| 3 / 80 | Off | On | Off | 922,436 |
| 3 / 80 | Off | Off | On | 926,916 |
| 3 / 80 | On | On | Off | 969,238 |
| 3 / 80 | On | Off | On | 996,758 |
| 3 / 80 | Off | On | On | 934,436 |
| **3 / 80** | **On** | **On** | **On** | **988,918** |

- `--role-split` routes raw classes 0/1 to the beam GRU and head, and 2/3 to
  the column GRU and head. Each hinge has its own hidden state. Both roles use
  the same static encoder and initial-state map. The column branch still sees
  only the static axial ratio. A time-varying axial force would require another input.
- `--story-context` uses the floor head's predictions. For equal story heights,
  story drift is `i*f[i] - (i-1)*f[i-1]` with zero ground displacement.
  The X/Y drifts and their backward changes per step map to 32 channels.
  Both ends of a column use the story between their two floors. A beam uses
  the story below its floor. The separate `--story-weight` controls the loss.
- `--film` uses the static embedding to scale and shift the dynamic input and
  the GRU output. Both transforms start at identity. With story context enabled,
  FiLM replaces the repeated static input, reducing the recurrent input width
  from 160 to 96. The embedding still initializes the state and enters the head.
  The GRU's internal recurrence stays fused.

For a sample from `HingeDataset`, use a one-dimensional index of K springs.
The returned channels are signed moment ratio and plastic rotation in units
of 0.01 rad. The existing `model(sample, index)` and `model.predict(sample)`
interfaces keep separate `[T,K]` histories and a `[T,F,2]` floor prediction.

```python
node, frame = model.frame_state(sample)
y = model.spring_outputs(sample, node, frame, index)
assert y.shape == (len(index), len(frame), 2)
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

Run the short fixture checks without a training inventory.

```powershell
python -m unittest discover -s "$ml/tests" -p "test_hinge_upgrades.py"
python -m unittest discover -s "$ml/tests" -p "test_hinge_ablation_cli.py"
```

## Roof displacement baseline

The earlier model encodes the structural graph once. A unidirectional LSTM
predicts global X and Y roof displacement histories from that embedding, 43
global features, 12 record features, both acceleration components and the
configured engineered features. Resultant displacement is calculated from X
and Y.

### Prepare data and train

The default training configuration is
`configs/full_3800_physics10_stratified_lstm256.json`. It uses two roots,
a stride of four, four modal features and six structure-spectrum interaction
features. The full cache also contains 42 motion descriptors. The cache
builder and evaluator default to the older 2,500-case root, so pass both
roots explicitly when working with the expanded data.

```powershell
$roots = @('--dataset-root', 'RC Structure/outputs/parameterized_2500',
           '--dataset-root', 'RC Structure/outputs/parameterized_expansion_2501_3800')
$run = "$ml/outputs/roof_3800_new"
python "$ml/build_engineered_features.py" @roots
python "$ml/train.py" @roots --smoke-test
python "$ml/train.py" @roots --output-dir $run
```

Building the cache reads existing histories and modal diagnostics without
running another analysis. The smoke test loads up to two samples, runs a
forward and backward pass and exits. Use a fresh run folder to avoid
reusing normalization statistics from another split. The trainer saves
checkpoints, normalization, split assignments, history and a live
`loss_curves.html` dashboard there.

### Split stratification

Both roof split methods keep each ordered X/Y record pair together.
Normalization uses the training split only. Duplicate case/run identities
across roots are rejected.

The 1,899-case interim experiment contained 54 distinct record pairs.
With seed `20260809`, plain group shuffling assigned validation a mean
intensity score of 0.679, compared with 0.467 for training. The score
averages percentile ranks of Arias intensity, one-second spectral
acceleration and peak ground velocity for both components.
`"stratify_split": true` distributes groups across the intensity range,
bringing the validation and training means to 0.477 and 0.514 in that
experiment. The single held-out group cannot represent the full range.
The interim and 2,500-case configurations remain in `configs/` for replay.

### Held-out evaluation

After model selection, use the same roots and run folder. The evaluator
loads `best.pt`, `splits.json` and `normalization.json` and resolves the
original held-out cases. It writes the HTML report, JSON, CSV and figures
under `test_evaluation/`.

```powershell
python "$ml/evaluate.py" @roots --run-dir $run
```

### Parameter embeddings

```powershell
python "$ml/export_raw_embeddings.py" @roots
```

The exporter writes `vectors.tsv` and `metadata.tsv` for the TensorBoard
Embedding Projector, raw vectors, feature names, standardization values
and three-component PCA coordinates. The visualization uses all discovered
cases to show dataset coverage. Training computes its own statistics.
