# MATH evidence report

Open `prlm_math_report.html` for the complete offline report. The HTML embeds
both SVG figures and exact downloadable source bytes. The SVG files are
standalone vector figures suitable for export. CSVs and `report_data.json`
retain machine-readable values; `RENDER_MANIFEST.json` binds sources and outputs.

Regenerate from the repository root with Python's standard library:

```sh
python harness/render_math_report.py
# Optional, only after retaining a GPU value_math MATH summary:
python harness/render_math_report.py --gpu-summary path/to/MATH.json
```

The original primary accuracy panel uses the original 250-problem holdout.
Selective replay uses separate 125-problem calibration and evaluation subsets
of that holdout. Display filters cannot select a policy. Billing reservations,
recorded actual charges, and replayed generated-token costs remain distinct.
The report adds no model runs, new mathematical judgments, or new policy choice.
When present, `CAMPAIGN_PLAN.json` and the retained provider snapshot are also
hashed and embedded. The renderer prefers `PROVIDER_FINAL.json`, then
`PROVIDER_STATE.json`, then `PROVIDER_INITIAL.json`; `--provider-state PATH`
overrides discovery. Canceled production jobs remain explicitly canceled.
Provider stage, artifact receipt, and actual billing are separate observations;
the renderer infers neither a cancellation cause nor an account balance.
