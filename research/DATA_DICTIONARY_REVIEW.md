# Data dictionary and tutorial review

The Company A Dataset Overview, §3, defines churn as occurring 31–60 days after observation. The tutorial identifies 1 as churn and 0 as stayed for the label window. The ID appears in both sources. The dictionary leaves its definition blank, and tutorial §2.3 supplies the intended one-customer grain and inner join. Check that claim against both source tables.

The dictionary defines rev_Mean as mean monthly revenue, totmrc_Mean as mean monthly recurring charges, mou_Mean as mean monthly minutes, and avg3/avg6 fields as historical window averages. Currency and precise snapshot dates are undisclosed. It describes change_mou and change_rev as percentage changes against a prior three-month average, but the numeric encoding requires verification. recv_sms_Mean and iwylis_vce_Mean have no usable definitions. Exclude them from primary modeling and examine other metadata gaps in the audit.

Reviewed tutorial notebook source sections 1–9 without executing cells or using saved outputs. It demonstrates an inner join, missingness and tenure/equipment EDA, XGBoost, a stratified split, accuracy/confusion matrix and gain importance. Use fold-local preprocessing, broader evaluation and a protected holdout for this project. The example fits encoders before its split, and its prevalence and equipment examples need independent development-set verification.
