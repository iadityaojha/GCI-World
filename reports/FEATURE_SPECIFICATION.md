# Features and development validation

The baseline set uses documented candidates from the development feature audit and excludes the key, target, undocumented inputs, sensitive fields and proxies, and source order. Candidates are interpretable as historical or current service/account summaries under the dictionary. Actual extraction cutoffs require future source confirmation.

| Feature | Formula | Rationale |
|---|---|---|
| Combined failure per attempt | drop_blk_Mean / attempt_Mean | Normalize disruptions by activity. |
| Voice drops per attempt | drop_vce_Mean / plcd_vce_Mean | Distinguish failed voice calls conditional on approximate voice activity. |
| Voice blocks per attempt | blck_vce_Mean / plcd_vce_Mean | Separate access failures from drops. |
| Usage ratios | mou_Mean / avg3mou and mou_Mean / avg6mou | Summarize usage relative to historical values. |
| Revenue ratio | rev_Mean / avg3rev | Contrast mean monthly revenue with historical mean. |
| Long-tenure older equipment | months > 24 and eqpdays > 365 | Represent the observed tenure–equipment interaction. |

Ratios require finite nonnegative numerators and strictly positive denominators. Failure ratios outside [0,1] become missing. Call windows and count populations require deployment checks, so these are approximate intensity diagnostics. Historical averages may overlap the current measurement window. Missing inputs propagate through the engineering step. Negative equipment ages were treated as missing. No encoding of reported change magnitude was assumed.

Three shuffled stratified folds use seed 42 and identical development membership for all candidates. One row per customer and lack of reliable timestamps support this design. Feature choices informed by development EDA make cross-validation exploratory. Preserve the untouched holdout for later confirmation. Fit median imputation with missing indicators, logistic scaling, categorical missing tokens and one-hot categories independently within each training fold. Unknown categories are handled without fitting on validation data.
