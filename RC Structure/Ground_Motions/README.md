# Ground Motion Database

The nonlinear time-history and dataset generation workflows share this catalog.
Run the examples from the repository root in the `OpPy` environment.

## Folder Layout

- `metadata/record_manifest.csv`: one row per horizontal component, including
  records excluded by the `usable` flag.
- `metadata/record_sets.csv`: named subsets for training, validation, testing,
  or scenario studies.
- `raw/`: original downloaded files, kept out of git.
- `processed/`: acceleration histories in `in/sec^2`, kept out of git.
- `scaled/`: analysis-ready scaled acceleration histories, kept out of git.

## Recommended Sources

1. PEER Ground Motion Database, especially NGA-West2 for shallow crustal
   active-tectonic records. PEER downloads are unscaled and unrotated, so store
   any scale factors separately in the manifest rather than overwriting raw
   records.
2. CESMD for U.S. and worldwide strong-motion records, especially if you want
   COSMOS-format data or structural/ground response stations.
3. USGS/ANSS strong-motion products for event/station discovery and U.S. event
   context.

## Initial Selection Targets

Start with a balanced pilot set before going large:

- 20 to 40 records, two horizontal components when available.
- Moment magnitude bins: 5.5-6.0, 6.0-6.5, 6.5-7.0, 7.0+.
- Distance bins: 0-10 km, 10-30 km, 30-60 km.
- Site bins by `vs30_m_per_s`: soft/stiff soil and rock.
- Include metadata for fault type, event name, station, component angle, PGA,
  PGV, significant duration, and scale factor.

## Units

The model uses kip-inch-second units. Store raw accelerations in their source
units, but convert analysis input to `in/sec^2` before creating an OpenSees
`Path` time series. For accelerations in `g`, multiply by `386.4`.

## Record ID Convention

The PEER importer uses the filename stem as the component ID, for example
`RSN15_KERN_TAF021`. The two components of a pair share a numeric `result_id`.
Saved generation plans refer to that ID. Keep it stable across devices.

## Imported PEER MLE Catalog

The checked-in catalog originated from `MLEarthquakeRecords.zip`. On a new
device, copy the matching `raw/` and `processed/` directories from the source
machine. A Git checkout contains the catalog metadata only. Inspect it without
launching a simulation using the following command.

```powershell
python -B ".\RC Structure\Ground_Motion_Main.py" --catalog-summary
```

The checked-in manifest has 164 components. The default `peer_mle_all` set
has 54 usable pairs after the 15,000-point filter. The summary reads metadata
only, so it cannot verify that trace files are present.

### Previewing another PEER download

Use a ZIP with `_SearchResults.csv` and both horizontal AT2 files for each pair
at the archive root. Vertical components are recorded in metadata only.

```powershell
python -B ".\RC Structure\Ground_Motions\import_peer_zip.py" `
  ".\new_records.zip" --merge --set-name additional_records --dry-run
```

Remove `--dry-run` to import. A merge skips existing record sequence numbers
(RSNs), assigns new IDs above the existing maximum and preserves the current
sets and usability flags. It cannot restore missing traces for existing RSNs.
Check the point limit and usability of new pairs before using them in a plan.
Use `--overwrite` only to intentionally replace **both** the manifest and
the record sets. Reimporting the original ZIP alone loses custom subsets
and exclusions.

**Scaling.** New imports convert the processed samples to `in/sec^2` without
applying the PEER factor. The manifest records the factor and the corresponding
scaled PGA. At run time the loader applies the manifest factor once, or uses
`--scale-factor` in its place. This works the same for raw and processed data.

Older processed files imported with a factor other than 1.0 may already
include that multiplier. Check those files against the raw AT2 traces before
using them. The importer leaves existing traces untouched during a merge of
the same RSNs. All 164 components in the checked-in manifest use 1.0.

## Running Nonlinear Time-History Analysis

With the matching trace files and a released design configuration, run one
bidirectional record pair.

```powershell
python -B ".\RC Structure\Ground_Motion_Main.py" --result-id 1
```

Use `--limit` to run the first three pairs in the default set.

```powershell
python -B ".\RC Structure\Ground_Motion_Main.py" --limit 3
```

For X-only excitation, specify a single component.

```powershell
python -B ".\RC Structure\Ground_Motion_Main.py" `
  --record-id-x RSN15_KERN_TAF021 --x-only
```

Outputs are written under `RC Structure/outputs/ntha/`. Each run stores status, record
summaries, gravity and modal results, time history, story-drift peaks, node
displacement envelopes, and element end-force envelopes.

Run-specific factors are applied in memory. Keep the catalog files unchanged
across analyses.
