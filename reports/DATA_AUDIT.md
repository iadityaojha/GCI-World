# Data audit

| Source | Rows | Columns | Duplicate rows | Missing or duplicate IDs |
|---|---:|---:|---:|---:|
| Client | 100,000 | 50 | 0 | 0 |
| Record | 100,000 | 51 | 0 | 0 |
| Joined | 100,000 | 100 | — | 0 |

The official label denotes churn 31–60 days after observation. Record contains 49,562 positive and 50,438 negative labels, with no missing labels. Development has 39,650 positives and 40,350 negatives. Capture and censoring rules are undisclosed.

The [feature audit code](../src/data/audit.py) writes the ignored aggregate feature audit table and JSON summary under outputs. The 80,000-row development profile found zero numeric infinities, 113 negative equipment ages (masked in development), and zero exact feature-vector duplicates. Missingness was 0.366% for mean monthly revenue, 0.898% for reported change measures, 2.838% for six-month summaries, and 49.388% for vehicle count. Credit class had 53 observed levels and is excluded as a sensitive proxy. The feature audit reports constant and near-constant status, and the summary lists 12 numeric pairs with absolute Pearson correlation at least 0.98. Correlation alone does not imply interchangeability.

Validation and consistency tests cover key integrity and deterministic development membership. Invalid signs are checked where nonnegative semantics are defensible. Currency, coding of change fields, population sampling and observation-date provenance remain open.
