# Deferred work for a development version

These are proposals, not release guarantees or instructions to alter a paper
run. The three cases intentionally retain their historical differences.

| Topic | Behavior retained here | Check before changing a development version |
|---|---|---|
| Result eligibility | Task 2 uses raw DFT bandgap. Task 3b calibrates its ledger and filters on the calibrated mean. Its final extractor checks MD return code when that column exists; presence of a numeric field is not a uniform quality certificate across legacy ledgers. | Test missing status fields, non-finite values, stale calibrated fields and failed geometry or MD before making stricter predicates mandatory. Keep rejected rows and reasons available for audit. |
| Exceptional routing | The batch controllers use deterministic counts when available, retain the Reviewer fallback and handle some tool failures by routing to the summarizer. Incomplete extraction, too few qualifying rows and successful completion are different outcomes. | Exercise missing counts, malformed summaries, tool exceptions and mixed-success arrays before introducing new termination or retry states. |
| Reuse of existing ledgers | Task 3b looks for the stage-local ledger, merges eligible records by canonical structure and rejects conflicting labels. A clean initial fit has no ledger. Later rounds intentionally have one. | Consider explicit fresh/resume modes and a manifest of included labels; test PID/structure mismatches and repeated structures across independent runs. Do not silently discard or add archived labels. |
| Thresholds and ranking | The paper requests are expressed with strict inequalities; historical min/max comparisons in the batch tools include equality (`>=`, `<=`). Final ranking and truncation follow each task's existing code. | Test values exactly on either bound, ties and rounded presentation values before proposing different operator or tie semantics. |

Relevant code: `Task2_DirectScreening/{test,tools}.py` and
`Task3_AdaptedScreening/02_finetune_and_screen/{test,tools,ml_workflow}.py`.
Comparisons of future versions should identify changes in membership or counts
separately from changes in language-model output.
