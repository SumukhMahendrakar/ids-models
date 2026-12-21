# Phase 8 progress

The approved first deliverable is a recorded-results export. Open **Research lab → Reports** and
select all completed records or one type. The CSV contains full experiment IDs and unrounded values.
The PDF groups rows by source, target, experiment type, protocol, task and operating point. It
abbreviates IDs and formats rates as percentages. Missing metrics stay blank in CSV and appear as
dashes in PDF. Both formats use the same row selection.

For trained cross-dataset experiments, the export reads the target metrics from the cross-dataset
block. For hybrid transfer records, the saved headline metrics already describe the target. The
existing summary.csv format retains both the source F1 and a separate cross_f1 column for trained
transfer runs. Hybrid records reuse two fitted components and add no trained model.

The read-only API offers GET /api/research/reports for counts, plus /api/research/reports/csv and
/api/research/reports/pdf for downloads. The optional kind filter accepts closed_set, loaco,
cross_dataset, hybrid or ablation. Feature ablation records use the default threshold in these exports.
The Benchmarking page offers separate CSV downloads for all three thresholds and the paired tests. The renderer builds downloads in memory.

The complete submission report and final validation remain open. Obtain the required list of fifteen
sections from the owners before drafting the submission. The list is absent from this repository.
