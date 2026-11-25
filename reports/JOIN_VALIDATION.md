# Join validation

Both source keys are present and unique. All 100,000 customers match in both directions with zero unmatched records. A checked one-to-one inner join yields 100,000 rows and 100 columns. The validated join preserves Record source order for reproducible positional membership. Source hashes bind that membership to these bytes. Tests reject null, duplicate and unmatched synthetic keys.
