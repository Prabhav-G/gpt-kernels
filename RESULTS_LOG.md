# Results log (append-only)

Rules:
- Every number that may appear in the README, the docs or a resume gets a row here **when it is measured**.
- Never edit a row. If a result is superseded (bug found, harness changed), add a new row that cites the old one, and mark the old one `SUPERSEDED by R-xxx`; that marker is the only edit allowed.
- Every row has the date, milestone, the exact command, the commit, the hardware ID (see `docs/HARDWARE.md`) and the path to the raw output under `results/`.
- Timings give the number of runs as median [min, max].
- Record negative results and failed hypotheses too.

| ID | Date | Milestone | Metric | Value | Units | Runs (median [min, max]) | Commit | Hardware | Command | Raw output | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
