**SeisFrame Studio**

A program for the SeisFrame-LSTM surrogate in the define, assign, analyze, display way of working: open a reinforced concrete moment frame building, choose a two-component ground motion, predict the nonlinear response with SeisFrame-LSTM on the processor, and look at it in 3D with hinge, drift and hysteresis panels. Where the building and motion have a stored OpenSees response history (the model's own training and validation samples, and since 2026-11-29 the records of the 64 held-out test buildings), the prediction is shown beside it.

**Start**

From PowerShell in this folder, or by running `studio.py` in PyCharm with the OpPy interpreter:

```powershell
& "$env:USERPROFILE\anaconda3\envs\OpPy\python.exe" -X utf8 -B studio.py
```

The program opens in its own window (Microsoft Edge in app mode). `--checkpoint PATH` uses another SeisFrame-LSTM checkpoint, `--port N` another port, `--no-window` starts the server only. three.js r128 and Plotly 2.27.0 are kept with the page in web\vendor (since 2026-11-30; before that they came from public CDNs), so the program needs no internet access.

**Model (since 2026-11-29)**: the final model, research\final_model_run_20261125\runs\gru_seed1_e500_wd03_story025\best.pt (500 epochs, weights of epoch 498). It was trained on the same 511 training buildings and selected on the same 63 validation buildings as the earlier full-set model (epoch 93, research\ntha1000b_combined_run_20261124\runs\gru_seed1_e100_wd03_full\best.pt, still usable with `--checkpoint`). Its inventory (inventory_ntha1000b_ext1_no_extreme.json) leaves out 23 near-collapse training records, so the motion list and the stored OpenSees runs are those of that inventory; the catalog is catalog\8115b6f0fffc\. Predictions saved earlier keep the name and epoch of the model that made them. Help > What the surrogate gives shows the measured accuracy of the model in use (final model: plastic rotation NRMSE median 9.6 % validation / 9.5 % test for frame beams, 13.1 % / 12.4 % for frame columns).

**Milestone 1 (2026-11-25): what works**

| Step | What the program does |
|---|---|
| Define | Opens one of the model's accepted designs (its 511 training and 63 validation buildings; since 2026-11-29 also the 64 held-out test buildings, below). The saved design is built by the structural code in a worker process: OpenSees model, gravity, modes (about 1 s to 1 min). |
| Assign | Shows the section groups (three-story band x system: frame or gravity column or beam) with section, f'c, bars and ties; editing since milestone 2. |
| Ground motion | The 79 record pairs of the model's training and validation runs, with a scale factor, the scaled time histories, both 5 % spectra with the building's periods, and range warnings. |
| Analyze | Runs SeisFrame-LSTM in a worker process on the processor (2 threads, below-normal priority): a few seconds to half a minute. |
| Display | Deformed shape over time, hinges coloured by peak plastic rotation so far, plastic rotation now or M / My now, story drift profiles and roof displacement, the most plastic member ends (moment frame first), and for a clicked hinge the IMK hysteresis of the predicted rotation and the predicted histories. |

**Milestone 2 (2026-11-25): Assign**

Assign > Sections and reinforcement edits the design of each three-story band and system tie (frame columns, frame beams, gravity columns, gravity beams): b, h, f'c, longitudinal bar size and counts, tie size, legs and spacing, and the hoop legs across each face of a column. Applying builds a NEW project; the open one is kept.

| Rule | Where it is enforced |
|---|---|
| Bar sizes of the rebar table, whole bar counts, positive sizes | the program, before any build |
| All beams of a band keep one f'c (the structural code keeps one beam grade per floor) | the program (the editor changes both beam ties together) |
| No upward section growth, columns at most 36 in, valid member designs | the structural code (Model/Member_Groups), when the edited design is installed; a refusal is shown and nothing is built |
| Floor transfer solved again when beam lines or supports change | the structural code (Design/SMRF_Floor_Transfer.build_floor_transfers_by_floor) |

Checked on 2026-11-25: the edited route with a no-change edit gives the stored sample's inputs (case_0413: every graph array identical, other spring inputs to 9e-7), and a floor transfer solved afresh for an unchanged floor gives the saved one (case_0037: every graph array identical). An edited design is not checked against ACI 318 or ASCE 7; the prediction says so, and every value outside the training buildings is flagged. A prediction of an edited building is compared with the original building's prediction under the same motion and scales (summary table and dashed drift lines).

**Milestone 3 (2026-11-25): Define a new building on a grid**

Define > New building on a grid takes bays in X and Y, stories, one story height, one bay length per direction (half-foot steps) and the site (the five site entries of the structural code; the training buildings use the first three). Sections start from the nearest training building with the same number of stories, so the same three-story bands and design ties; they are edited in the same table as Assign.

The building is set up by the design generator's own code, as every training building was: tools/genetic_design_search/run.py prepare() with the generator's arguments and a case file and design-evidence profile written for the typed geometry (the profile is the template building's with its scope replaced; the scope is the only part that differs between cases). The typed ties replace the seed's, and Design/Grouped_Design.slab_stage() chooses the slab thickness, solves the floor transfer and selects the slab bar layout. The beam bar rows must fit at the joints. Then the OpenSees model is built, loaded with gravity and its modes found.

Checked on 2026-11-25: typed with the values of an accepted design, the route gives that design's stored sample. Slab thickness, slab bar layout and floor sections are the same, and every graph array is identical (case_0037: slab stage 24 s; case_0524, the largest training building: slab stage 148 s, build 47 s). A new building (4 x 3 bays of 29.5 x 21.5 ft, 5 stories of 14 ft, sdc_c) built in 39 s with an 8 in slab.

A typed building is not checked against ACI 318 or ASCE 7: the prediction says so, and geometry, site and sections outside the training buildings are flagged before it is built.

**Simulation view and recordings (2026-11-25)**

Display plays the prediction as the building under the ground motion, with nothing added to make it look better (Andro, 2026-11-25):

| Shown | What it is |
|---|---|
| Building motion | The model's predicted floor displacements at every 0.02 s step: at time t the last step at or before t, with no thinning, interpolation or smoothing. Members are straight lines between their displaced ends: the model predicts floor displacements only, so no shape is assumed between floors. Floors do not twist: floor rotation is not predicted. |
| Hinge colour and size | The predicted plastic rotation (or M / My) of each member end, from the 0.1 s frames of the hinge arrays (the last frame at or before t). Hinges below 1 mrad are hidden in the plastic views. |
| Exaggeration (Deformation x 1 to 50) | A display factor on all motion; x 1 is true scale. The factor is written on the view and on every video. |
| Moving ground ("Ground moves", can be switched off) | Not a model output: the applied acceleration record high-pass filtered at 0.1 Hz and integrated twice (without the filter, double integration drifts). Drawn with the same factor as the building. |
| Record (the navy band under the view) | Four rows on one time axis: the applied ground acceleration X and Y and the roof displacement X and Y. Every recorded acceleration sample and every predicted roof step is drawn; within each pixel column the line spans the smallest and largest sample, so no peak is hidden. The band is also the time control: click or drag on it, or use the arrow keys. The values at the time line are listed at its right end. |

| Live hysteresis (a clicked hinge) | The selected hinge's loop drawn up to the current time while the simulation plays: the predicted total rotation run through the hinge's own IMKPeakOriented material, plastic rotation against M / My, at every 0.02 s step up to the last step at or before t; the axes are fixed to the whole record; a dot marks the current state. A column end shows both of its springs (bending about local y and local z), one loop under the other, each on its own axes. It is in recordings too. A click on empty space lets the hinge go. Results lists the most plastic ends of frame beams, frame columns, gravity beams and gravity columns separately; a row selects that end. |

Playback runs at 0.25x to 4x of real time.

**OpenSees comparison (2026-11-25)**

Every training and validation building has stored OpenSees response histories: its samples, two to five per building, on the model's own 0.02 s clock (moment and rotation of every hinge spring, floor displacement X and Y). The program reads them as stored; it runs no analysis and writes nothing to the sample folders (seisframe_studio/recorded.py).

A prediction is compared with a stored run only when all of these hold; otherwise the Results tab says which one failed:

| Condition | Checked by |
|---|---|
| The building is an accepted design opened as designed (not edited, not typed) | the project record |
| It is a training or validation building of the checkpoint's inventory, or a held-out test building of the scored test inventory, and the run is one of that inventory's records | the inventories |
| Same two records, same scale factors (to round-off) | the stored run's json |
| The scaled accelerations the prediction was given are bit-identical to the stored ones | both arrays |
| Same number of 0.02 s steps; the springs (member tag, end, axis) and floors in the same order | the stored design and run |

To get one: Ground motion > the table "Recorded OpenSees cases of this building" lists the building's stored runs (earthquake, intensity, exact scale factors, length); a row sets the record pair and its exact scales, and Run predicts under them. The tree says when the chosen motion has a stored run on file.

| Shown | What it is |
|---|---|
| Response (three-way switch on the 3D view, Display menu) | SeisFrame-LSTM, OpenSees (recorded), or Side by side: a second building drawn from the OpenSees run beside the prediction, with the same camera, exaggeration and hinge colour scale, each labelled. Side by side is the default when a stored run exists. The two buildings stand apart along X only so both can be seen at once (a display choice). |
| Hinge colours | One plastic-rotation scale for both (the larger peak), so colours compare across the two buildings |
| Record | The OpenSees roof displacement (solid blue) drawn with the predicted one (dashed orange) in the same two roof rows, on one vertical scale; the values at the time line and the count of member ends past 1 mrad for both |
| Live hysteresis | The OpenSees loop as recorded (solid blue) under the IMK replay of the predicted rotation (dashed orange), both to the current step |
| Results | Peak story drift, governing story, peak roof displacement, largest plastic rotation and springs past 1 mrad, predicted against OpenSees; R2 of the story drift and roof histories and roof NRMSE; per class (frame beams, frame columns, gravity beams, gravity columns) the springs past 1 mrad and the plastic rotation NRMSE (median, 90th percentile), plastic R2 and M / My R2; story drift profiles (X and Y side by side) and roof histories (X above Y) with both; the most plastic ends with their OpenSees peaks |
| Hinge | The OpenSees peak and residual plastic rotation, the plastic NRMSE and R2 of the spring, the loop and both histories with OpenSees |

Plastic rotation NRMSE is Andro's measure of 2026-11-24: the RMSE of the predicted plastic rotation history over the spring's largest recorded |plastic rotation|, over the springs past 1 mrad in OpenSees (the same function as research/model_status_20261124/hysteresis/draw_imk_hysteresis.nrmse_peak). R2 by class is pooled over the springs of the class. Colours follow the figure bank: OpenSees solid blue (#1565C0), SeisFrame-LSTM dashed orange (#EF6C00); the dark interface and the navy band use lighter shades of the same two colours.

Of the stored arrays, the floor displacement is blank at the gravity row (t = 0) in every stored run: drift and roof are compared over the recorded steps, and the OpenSees building is drawn at rest at that one step. Floor rotation about Z was not recorded, so neither building twists.

Checked on 2026-11-25: case_0413 under Spitak at the stored scale 1.1600578680571032 was predicted in 6.2 s and matched to stored run c2_peer151 (1002 steps); the drawn OpenSees roof at t = 10.00 s equals the stored step (-2.788, 0.009 in). Tests (tests/test_recorded.py): a prediction equal to the stored run is matched and scores zero error; a scale off by 1e-6, an edited or typed building, one changed acceleration sample and a step count off by one are each refused.

**Held-out test buildings (2026-11-29)**

Andro, 2026-11-29: "Add test buildings". The 64 held-out test buildings open like any other accepted design, and their stored OpenSees runs are compared with the prediction in the same way. They were never used in training or to choose the model, so they show the model on buildings it has not seen.

| Rule | How |
|---|---|
| Listed only after the test set was scored | the test inventory written by the one scoring (research\test_scoring_20261129\test_inventory.json) is read only when OPENED.json beside it says the scoring is complete (seisframe_studio/surrogate.attach_test); before that, or without the file, no test building is listed, read or built |
| Never a training or validation building | checked against both splits of the checkpoint's inventory; an overlap stops the program |
| Their stored runs | the 319 records the scoring kept; the 3 failed analyses and the 1 near-collapse record (case_0106 / c2_peer6) are left out, as in the scores |
| Motions | the test buildings were run under the validation earthquakes (14 record pairs, all in the list already); those pairs are labelled "validation and test" |
| Ranges | still those of the 511 training buildings; the test buildings are flagged where they fall outside them, like any building |
| Catalog | catalog\8115b6f0fffc_test_4da858fff4d6\ (the inventory's digest and the test inventory's); 638 buildings: 511 training, 63 validation, 64 test |

Define > Accepted design lists them with a TEST tag and a "test" choice in the split filter; Help > Model in use names the test inventory. Checks (tests/test_test_split.py, 7 tests): attached only when the scoring is complete, an overlap or an entry of another split is refused, 64 buildings and 319 records with none in training or validation, the four left-out records are not offered, and a test building's stored cases are listed.

Checked on 2026-11-29 with the final model: the acceptance check passes on test building case_0699_o0001 / c1_peer22 (Kobe, MCER; report acceptance\20261129_sfp1000b_case_0699_o0001_c1_peer22): every graph array as stored, prediction to 1.4e-6 with the three noise columns as stored, 0.49 % (moment) / 0.39 % (plastic) as rebuilt. Predicted in the program under the stored scale (9.4 s) and matched to the stored run: peak story drift 0.97 / 1.69 % predicted against 0.97 / 1.89 % (X / Y), largest plastic rotation 14.2 against 15.7 mrad, frame-beam plastic NRMSE median 6.9 %, roof R2 0.94 / 0.90.

**Look (2026-12-22)**

The page was redrawn; what the program computes, reads and saves did not change. Every colour, the typeface and the spacing are set at the top of web/style.css.

| Part | How it looks and why |
|---|---|
| Layout | The building stands on its record: the 3D view fills the middle and the ground motion and roof response run under it in a navy band, on the clock that plays the building. The five steps are on the left, the results on the right. |
| Typeface | Franklin Gothic (Andro, 2026-12-21), which comes with Microsoft Office. A computer without it shows Segoe UI. |
| Meaning of colour | Orange, dashed: SeisFrame-LSTM. Blue, solid: OpenSees. White or navy: the applied motion. The colour ramp: hinges only. Amber boxes: values outside the training data, and designs not checked. |
| 3D view | Outlined members, shadows on the floor (off in plan view), and a floor with a mark every 10 ft for scale. The floor is a drawing aid, not part of the model. |
| Results | One table, Peak response, lists prediction, OpenSees and difference; the charts come before the detailed tables. |
| Range warnings | Values are shown to four significant digits; resting the mouse on one shows every digit. |

**Cross sections (2026-12-22)**

The sections of the members are drawn to scale with their bars, hoop and crossties. The drawings are for looking only: no model input or prediction uses them.

| Where | What it shows |
|---|---|
| Properties | The section of the selected member with its dimensions, the depth of each beam bar row and the clear cover |
| Hinge | A small section beside the name of the hinge; a click opens the large one |
| Assign > Cross sections of the members | Every section of the building at one scale, by story band |
| Assign > Sections and reinforcement, Define > New building on a grid | The section of the row in use, drawn again as values are typed |

| Part of the drawing | Where its position comes from |
|---|---|
| Column bars, hoop and crossties | the structural code (Design/SMRF_Cage_Layout.column_cage) |
| Beam bars per row and depth of each row | the saved record of an accepted design, or design/sections.json, which every build writes since 2026-12-22 |
| Beam rows of a section being typed, and of edited or typed projects built before that date | the design code's lanes between the column bars and the least depth it allows; a note beside the drawing says so. A build can only move a row deeper. |
| Beam crossties | bars of the outer row where it has enough of them, else the positions of the design's hoop table. A crosstie that meets no bar is dashed and a note says so. |

Slab bars are not drawn, because their sideways position is not stored. For a column, h lies along X and b along Y. Code: seisframe_studio/sections.py; tests: tests/test_sections.py.

**Side columns**

The left column (the steps) and the right column (properties, results, hinge) fold away with the small handles on the left and right edges of the 3D view, with Display > Left panel / Right panel, or with the [ and ] keys; the view takes the room and the charts are fitted again when the right column comes back. Remembered in this browser.

**Dark interface**

Display > Dark interface, or the Dark / Light button at the right end of the top bar, switches the whole page and recordings between light and dark; the choice is remembered in this browser. The hinge colour ramps are the same in both, and the band with the record is navy in both.

Record plays the whole record at the chosen speed and records it at 1920 x 1080 with a title bar, the 3D view, the hinge colour scale, the plot of a selected hinge and the navy band with the record. Record is greyed while no prediction is open. When it ends, a preview opens: nothing is written to disk unless Save MP4 is pressed. Save keeps ONE MP4 (H.264, made with the ffmpeg of imageio-ffmpeg) in the prediction's folder, about 4 MB for a 10 s video; Discard throws the recording away.

**What the surrogate gives**

| Kind | Results |
|---|---|
| Predicted | Hinge moment (M / My) and plastic rotation of every member-end spring at every 0.02 s; floor displacement in X and Y; story drift from it |
| Recorded (OpenSees, when on file) | The same quantities from the stored response history of the same building and motion, as recorded |
| Derived | Total spring rotation; IMK hysteresis = the predicted total rotation run through the hinge's own installed IMKPeakOriented material |
| Not given | Base shear, member axial and shear force, joint shear, floor velocity and acceleration, floor rotation about Z |

Every building and motion is compared with the ranges of the model's training buildings and motions (catalog/<inventory>/ranges.json); a value outside them is predicted and flagged.

**Acceptance check**

```powershell
& "$env:USERPROFILE\anaconda3\envs\OpPy\python.exe" -X utf8 -B -m seisframe_studio.acceptance --design sfp1000b_case_0413_o0030 --run c2_peer151
```

A building rebuilt by the program must give the stored sample's model inputs and prediction. Rule and reports: seisframe_studio/acceptance.py and acceptance/. Passed on 2026-11-25 for a training building (case_0413, Spitak) and a validation building (case_0707, Tabas). Three spring inputs (the mode-3 X and Y shares and the mode-9 X share) are eigen-solver rounding in every training building; they differ from build to build, so the prediction of a rebuilt building matches to round-off only when those three are taken from the stored sample. The difference they make is reported in each acceptance report.

**Portable copy (2026-11-30)**

Andro: "For whatever device I want to have seisframe studio on, do i need to have the data set on that device", then "Yes, make it portable". The program does not need the whole dataset: it rebuilds each building from its saved design record and runs the model on the processor. It needs the code, the checkpoint (whose input statistics are inside it), the inventories, the catalog, each building's design record folder from the design library and its sample design.json (about 13 GB in all). The stored OpenSees response histories (about 83 GB) are only for the OpenSees comparison.

```powershell
& "$env:USERPROFILE\anaconda3\envs\OpPy\python.exe" -X utf8 -B make_portable.py --out <new folder>
```

Options: `--with-opensees` (also the stored histories), `--with-projects` (also this computer's projects), `--dry-run`. The copy holds SeisFrame Studio, RC Structure and RC Hybrid Surrogate Model (code only), the model files at their research\ places, and data\ (samples, design library, the extension record catalog), with Start SeisFrame.cmd, SETUP.md (steps for the other computer), environment_OpPy.yml and PORTABLE_MANIFEST.json. The inventories are copied byte for byte (their SHA-256 is the checkpoint's) and keep the full paths of this computer; the copy's settings.json holds a `path_map` (list of [from, to]; `to` relative to the folder that holds SeisFrame Studio) and paths.local moves every path taken from the inventories and settings by it. Settings locations may now be relative to that folder too. Without the stored histories, a prediction of a recorded case says the history is not on the computer instead of failing (recorded.find, condition 6). `verify_portable.py`, run in a copy, starts the program with a file-open recorder, builds the smallest training building, predicts a recorded case and a record of each record catalog, builds a typed building, and reports every file read below a path-map origin (FAIL) and the packages used (requirements_portable.txt). Tests: tests/test_portable.py.

**Folders**

| Folder | Holds |
|---|---|
| seisframe_studio/ | the program: paths, checkpoint loader, catalogs, building build, motions, inference, results, stored OpenSees runs (recorded), section layouts (sections), worker, server |
| web/ | the page (index.html, app.js, style.css) and its two libraries (vendor/) |
| tests/ | unit tests: `python -X utf8 -B -m unittest discover -s tests` |
| acceptance/ | acceptance reports (kept) |
| catalog/ | buildings, motions and training ranges of an inventory (made on first start; not in git) |
| projects/ | one folder per opened building with its predictions (not in git) |

Read only, never written: RC Structure (the structural code and its record catalog), RC Hybrid Surrogate Model (the model code), the checkpoint's run folder and inventory, the test inventory and OPENED.json of research\test_scoring_20261129, the design library in Documents\SeisFrame_Data\SFP1000B\library, the sample folders of the inventories, and the extension campaign's record catalog C:\NTHA1000B_EXT1\runtime\RC Structure\Ground_Motions (the only place that lists the peer_extension_v1 records). Locations can be changed in an optional settings.json (keys of seisframe_studio/paths.py DEFAULTS).

**Next milestones**

| Milestone | Content |
|---|---|
| 2 | Done 2026-11-25 (above) |
| 3 | Done 2026-11-25 (above) |
| 4 | An OpenSees analysis run by the program in the background, for what has no stored run: another scale or motion, an edited or a typed building (stored runs are already shown, above) |
