# KEF Model & Embedding Info

Connect **MODEL** and optionally a **stack**, positive and negative conditioning.
Run this node to inspect the detected family, compatibility checks, effective
weights/gain and prediction count without sampling. Match its controls to your
Guidance node if you want to inspect the same plan.

The report appears on the node after execution and is also available as the
**diagnostic_report** STRING output. Connect positive conditioning to check its
shape and metadata; without it, the encoder contract is not checked.

“Unknown” variant means the loader did not identify Base/Turbo/distilled
provenance. Architecture checks do not certify checkpoint identity or image
quality. Known provenance mismatches are rejected; absent provenance is reported
as unverified. No tensors or prompt text are included in the report.
