Weighted seismic intensity calibration

Use this workflow to search for ground-motion scales on saved verification
designs. For the grouped hinge training samples use tools/hinge_samples instead.
Run the commands below from RC Structure with the generation environment active.

Start with the current Python commands

    python Data_Generation/Inspect_Calibration_Designs.py --help
    python Data_Generation/Build_Weighted_Seismic_Calibration_Plan.py --help
    python Data_Generation/Run_Weighted_Seismic_Calibration.py --help
    python Data_Generation/Collect_Weighted_Seismic_Calibration.py --help
    python tools/multi_device_calibration/plot_peak_hinges.py --help

1. Inspect the saved results. Pass --design-root for each complete verification
   folder, --case-manifest for the requested roster and --output for the
   inventory directory. Review design_inventory.json and any exclusions before
   using eligible_cases.json. Keep the original case IDs. The optional
   --allow-open-m1-diagnostic mode leaves torsional irregularity unresolved.

2. Build a single plan with the same roots, eligibility mode and analysis
   profile. Supply the eligible roster, record set, pair selection, assignment,
   number of shards, output root and plan file. Use a fresh directory under
   RC Structure. Copy the plan and its frozen inputs unchanged to each machine.
   Give each shard a separate local output folder. Compare source versions
   with tools/source_fingerprint.py before starting.

3. Validate one shard without launching any analyses. Substitute the path to
   your plan and the shard number assigned to that machine.

    python Data_Generation/Run_Weighted_Seismic_Calibration.py --plan PLAN --shard 1 --preflight-only

   Replace --preflight-only with --first-job-only for one real search. Review
   the result before continuing with --resume. The runner returns 0 for target
   reached, 1 for errors or unusable trials, 2 for unmet targets and 130 for
   a requested stop. Use --summarize-only to read progress. A changed source,
   plan, design or motion needs a fresh run. Preserve incomplete evidence.

4. Collect against the original plan using --device-root once per returned
   directory and --output for a separate collection. The collector verifies
   identities, artifact hashes and recorded scores. Use --allow-partial to
   report missing searches explicitly. Run plot_peak_hinges.py separately
   to export beam-hinge plots from saved results. The default selects the
   highest damage ratio among beam ends. --member-scope all also considers
   columns. The calibration score always uses the structure-wide peak.

How to interpret the score

Metric                                  Reference       Weight
Fraction of hinge ends yielded          10%             45%
Peak plastic rotation / theta_p         0.25            35%
Peak resultant interstory drift         1.25%           15%
Peak resultant roof drift               1.5%             5%

The score sums each measured value divided by its reference and multiplied
by its weight. At a target of 1.0, a high value in one metric can offset a
low one in another. The ratios are uncapped. The drift references serve as
normalizers. The collapse and solver checks still apply independently.

The reported scale is the smallest passing multiplier actually tested on both
horizontal components. A completed collection may include unmet targets.
Calibration alone does not qualify designs or authorize training.

Historical school package

school.py, verify_setup.py and school_setup_identity.json preserve the October
workflow and its verification rules. Its setup requires the matching original
source, pilot folders, verification roster and motions. The old PowerShell
wrappers referenced pilots/v2WeightedCalibrationV3, which is absent here.
Use the original package for exact replay and keep its hashes intact.
