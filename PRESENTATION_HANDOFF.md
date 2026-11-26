# Presentation handoff | Company A telecommunications
AI-Powered Customer Churn Intelligence and Revenue Protection System · GCI World 2026 final assignment

**Executive decision.** Retain frozen sigmoid LightGBM (holdout ROC-AUC 0.6876528118337484) and pilot risk × revenue against revenue-only. At 20% reach, matched historical coverage is 44.144714% vs 41.432282%, a 2.712432 pp gain (95% paired interval 2.055186–3.361957). All explicitly priced central offers lose value versus business as usual under their hypothetical assumptions. Measure realized contribution in separate targeting and offer trials before rollout. MU denotes unspecified monetary units and pp means percentage points.

## 1. Course requirements and submission

Official source is `05. Final Assignment (due Nov 28)/Final Assignment/README.docx` §§1–7. Cross-check: `research/ASSIGNMENT_REQUIREMENTS.md` and tutorial pp. 5, 12–17. The seven criteria cover a data-driven business proposal, Company A EDA, an appropriate model with named metric and score in slide text plus decision rationale, cited market analysis, executive accessibility, multiple visuals, and logical continuity. The analytical evidence is ready. Rendered-slide compliance requires student review.

At [Omnicampus](https://edu.omnicamp.us/en/courses/170/reports/125/), submit a PDF ≤15 slides including front matter and references, ≤10 MB, reproducible analysis (.ipynb/.py/.zip), and matched portal references. Use the verified account name for both filename stems. Deadline **2026-11-28 11:30 UTC / 17:00 IST**. Resubmit the full package before the deadline. Late additions are prohibited.

Cite borrowed data, methods, visuals and language, including adaptations. The direct-quotation guideline is under 40%. The student should review and author original synthesis, disclose ChatGPT/Codex use, and supply a safe chat-history URL via the course-approved procedure. Only the supplied CSVs inform predictions. The sample decks are communication references. Rank 1/top 1% are aspirations.

## 2. Project and hypotheses
Company A is an anonymous telecom provider with a retention team whose contact capacity, costs and intervention response are unknown. Build one workflow that estimates historical-sample churn risk, applies documented billing to size exposure, then prioritizes a feasible retention queue. Compare against random, churn-only and revenue-only, then validate incremental contribution experimentally. The source does not identify Company A’s geography, pricing currency, scale or representative churn base rate.

Development hypotheses covered tenure (shorter may churn more), concentration of monthly revenue, high recurring charge, low usage or decreases relative to historical windows, reported usage and revenue change, service disruption conditional on call volume, frequency of care calls, equipment age within tenure, and billing gaps. Some directions reversed or were weak. Use the observed device–tenure differences, usage and billing patterns as investigation prompts for specific interventions. See `research/BUSINESS_HYPOTHESES.md`, `PROJECT_CONTEXT.md` and EDA below.

## 3. Sources, preprocessing and split
Source directory `05. Final Assignment (due Nov 28)/Final Assignment/telecom/` contains `Client.csv` (100,000 × 50) and `Record.csv` (100,000 × 51). The parent `Final Assignment/` contains `ENG_Company _A_ Dataset Overview.docx` (§3 is the dictionary) and `tutorial.ipynb`. The checked one-to-one join preserves Record source order for reconstructing split membership. Joined dimensions 100,000 × 100, with zero unmatched records, duplicate source rows or missing/duplicate keys. The customer key is used for joining and then removed from features. Binary churn marks days 31–60 after observation. Full sample 49,562 positive and 50,438 negative. Timing of extraction, censoring and sample selection are unknown.

Shared seeded (42) shuffled stratified split. Development 80,000 (39,650 positives, 40,350 negatives, prevalence 0.495625) with three common validation folds (26,667/26,667/26,666). Final holdout 20,000 (9,912 positive), protected until configuration, calibrator, threshold, business endpoint and policy freeze. There is one row per customer, with no verified observation timestamps or household links. Reproducible source-byte and split fingerprints are checked. Development EDA and model selection reuse the development sample. Scope of holdout inference is this historical sample.

The 70 documented base predictors include billing/revenue and allowances, call volume and disruptions, care, usage, tenure, lifetime/adjusted and recent 3/6-month windows and equipment snapshots. Remove ID, target, source order, 26 sensitive demographic/socioeconomic fields or proxies, and two undocumented fields (`recv_sms_Mean`, `iwylis_vce_Mean`). Audit: 12 development pairs with |Pearson| ≥.98, zero infinite values and zero exact development feature duplicates. Missingness in development includes monthly revenue 293, reported change fields 718, and six-month summaries about 2.838%. Mask invalid signs for fields that must be nonnegative, including 113 negative development equipment ages. Treat current revenue as financial eligibility only if finite and positive. Development 79,692 eligible (293 missing plus 15 nonpositive excluded). Holdout 19,934 eligible (64 missing plus two nonpositive excluded). Preserve valid billing credits in the relevant descriptive distributions.

Add seven features. Combined drops/blocks divided by mean attempts, voice drops and voice blocks separately divided by mean placed voice calls, recent usage divided by each of 3- and 6-month mean usage, monthly revenue divided by 3-month mean revenue, and indicator for tenure >24 months with equipment age >365 days. Ratios need finite nonnegative numerator and strictly positive denominator. Failure ratios outside [0,1] become missing. Missing inputs propagate. In each fitting partition use numeric median imputation and missingness indicators, categorical missing token with nominal one-hot and unknown categories ignored, and scaling for logistic regression. No preprocessing or calibrator is fitted on evaluation rows. See `reports/DATA_AUDIT.md`, `reports/JOIN_VALIDATION.md`, `reports/FEATURE_SPECIFICATION.md`, `research/DATA_DICTIONARY_REVIEW.md`, `outputs/metrics/data_audit.json`, and `outputs/tables/notebook_feature_audit.csv`.

## 4. Market evidence and references
- Federal Communications Commission, **2024 Communications Marketplace Report**, FCC 24-136, released December 31, 2024, §II.B ¶¶55–56. About **371 million** U.S. connections across the three nationwide mobile wireless providers (combined prepaid/postpaid). The report treats churn and pricing as competition indicators. This is a dated U.S. benchmark for commercial context. Company A’s geography, market share and prevalence are unknown. [FCC report](https://docs.fcc.gov/public/attachments/FCC-24-136A1.pdf)
- Wouter Verbeke, Karel Dejaeger, David Martens, Joon Hur and Bart Baesens (2012), **New insights into churn prediction in the telecommunication sector: A profit driven data mining approach**, European Journal of Operational Research 218(1), 211–229. Supports capacity-matched economic evaluation in addition to discrimination. Published economics cannot establish Company A unit costs or returns. [DOI](https://doi.org/10.1016/j.ejor.2011.09.031)
- Eva Ascarza (February 1, 2018), **Retention Futility: Targeting High-Risk Customers Might be Ineffective**, Journal of Marketing Research 55(1), 80–98. Two field experiments show high churn risk and response to retention treatment can diverge. Motivates the trial. No treatment-effect estimate was transferred. [DOI](https://doi.org/10.1509/jmr.16.0163)

Market provenance is `research/MARKET_RESEARCH.md` and `notebooks/Final_Analysis.ipynb` §1. Method references used in the notebook §18 and available for slide and portal citations:

- Guolin Ke et al. (2017), **LightGBM: A Highly Efficient Gradient Boosting Decision Tree**, Advances in Neural Information Processing Systems 30. [Proceedings](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- Tianqi Chen and Carlos Guestrin (2016), **XGBoost: A Scalable Tree Boosting System**, KDD ’16, 785–794. [DOI](https://doi.org/10.1145/2939672.2939785)
- Liudmila Prokhorenkova et al. (2018), **CatBoost: Unbiased Boosting with Categorical Features**, Advances in Neural Information Processing Systems 31. [Proceedings](https://papers.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
- Takuya Akiba et al. (2019), **Optuna: A Next-generation Hyperparameter Optimization Framework**, KDD ’19, 2623–2631. [DOI](https://doi.org/10.1145/3292500.3330701)
- John C. Platt (1999), **Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods**, in Advances in Large Margin Classifiers. Sigmoid calibration precedent. [Chapter](https://home.cs.colorado.edu/~mozer/Teaching/syllabi/6622/papers/Platt1999.pdf)
- Scott M. Lundberg et al. (2020), **From local explanations to global understanding with explainable AI for trees**, Nature Machine Intelligence 2, 56–67. TreeSHAP. [DOI](https://doi.org/10.1038/s42256-019-0138-9)

## 5. Development EDA (n = 80,000)
Tenure risk peaks in the 13–24 month band. Within 25+ months, churn increases from 33.22% (n=3,709, equipment ≤180 days) to 55.84% (n=12,704, equipment ≥366 days), a 22.62 pp gap. The corresponding ≤12-month gap is 11.54 pp. Low versus high monthly usage quartiles are 54.39% (n=19,948) versus 45.69% (n=19,924). Below six-month usage average is 52.44% (n=37,638) versus 47.28% at/above it (n=39,839). Reported negative usage change is +4.17 pp, while negative reported revenue change differs only +0.29 pp. Changes are direction contrasts because transformation and windows are unresolved.

Top decile of positive observed mean monthly revenue (n=79,692) accounts for 0.26938560894236574 of its sum. Missing billing is associated with 68.94% churn (293) versus 49.49% with billing (79,707). Lower recurring charge strata show higher churn within each tenure band, reversing the proposed higher-charge hypothesis. Zero care averages have 51.73% churn (44,545) versus 44.88% among >3 (12,866), reversing a simple “more care means more churn” hypothesis. Dropped-call above-median contrasts within volume bands are +1.41 to +5.95 pp, with weaker, varying blocked-call contrasts (−0.23 to +2.51 pp). Treat all associations as descriptive and potentially confounded. Three combined failure ratios exceeded one and 6,596 had zero attempts. EDA plots raw ratios among positive attempts. Engineered ratios mask invalid values.

Exact chart inputs below come from `outputs/metrics/eda.json`, with definitions and interpretation in `reports/EDA_FINDINGS.md` and notebook §5. `rate`, `lower95` and `upper95` are fractions. Multiply by 100 for a percent axis. Pointwise 95% Wilson limits are unadjusted. `stratum` is an outer segment where used. `True` means ratio strictly above the stratum median. Quartiles use data-derived bins with duplicate boundaries dropped and right-closed membership; displayed edges have saved precision. Each row gives group size; the plot suppresses groups under 100. Vertical reference is 49.5625%.

`outputs/metrics/eda.json`

```csv
dataset,stratum,group,n,rate,lower95,upper95
tenure,,≤12 months,26031,0.4661365295224924,0.46008194723983464,0.47220110496201817
tenure,,13–24 months,34145,0.5180553521745497,0.5127536758553378,0.5233529663417874
tenure,,25+ months,19824,0.4957122679580307,0.488753817062735,0.5026723802692811
monthly_revenue,,-6.169 to 33.305,19929,0.5270209242811983,0.5200846752837258,0.5339467583292379
monthly_revenue,,33.305 to 48.258,19925,0.47633626097867,0.46940672027739533,0.4832749244660515
monthly_revenue,,48.258 to 70.682,19927,0.4888844281627942,0.48194675461857195,0.49582638652475175
monthly_revenue,,70.682 to 3843.26,19926,0.487403392552444,0.48046631808933066,0.4943453229848224
recurring_charge,,-26.916 to 30,22955,0.5498148551513832,0.5433710943860761,0.5562419459366248
recurring_charge,,30 to 44.99,23684,0.48019760175646004,0.47383850737174943,0.48656311885364395
recurring_charge,,44.99 to 59.99,18889,0.48864418444597385,0.4815186616457531,0.4957743251749398
recurring_charge,,59.99 to 409.99,14179,0.4389590239085972,0.43080829218162714,0.44714282184401516
usage,,-0.001 to 151.5,19948,0.5439141768598356,0.5369946500660171,0.5508167934849962
usage,,151.5 to 356.25,19915,0.49892041174993723,0.49197701433854374,0.5058642255704693
usage,,356.25 to 704.25,19920,0.4798694779116466,0.4729362368743227,0.48681048156561263
usage,,704.25 to 12206.8,19924,0.45688616743625776,0.449978275744268,0.46381068110035
usage_change,,Negative,42957,0.5123262797681403,0.5075985682658222,0.5170517868957518
usage_change,,Nonnegative,36325,0.47064005505849965,0.4655105010214215,0.475775818212904
revenue_change,,Negative,44978,0.49446396015829963,0.4898441043739163,0.4990847615006411
revenue_change,,Nonnegative,34304,0.4916044776119403,0.48631536282340343,0.4968954724985632
call_quality,,-0.001 to 0.0333,18356,0.4745042492917847,0.46728657069342316,0.48173259692306447
call_quality,,0.0333 to 0.055,18349,0.4713608371028394,0.46414490618662746,0.47858875702524145
call_quality,,0.055 to 0.0894,18350,0.4869209809264305,0.4796925910805186,0.4941548456494463
call_quality,,0.0894 to 2,18349,0.5215543081366832,0.514322720739096,0.5287768724097258
customer_care,,0,44545,0.5172522168593557,0.5126104807858415,0.5218909776060844
customer_care,,>0–1,12850,0.4945525291828794,0.4859109314397044,0.5031973829542057
customer_care,,>1–3,9739,0.4600061607967964,0.45012542015849527,0.4699184393980275
customer_care,,>3,12866,0.4487797295196642,0.4402020857994949,0.45738795023807627
equipment_age,,≤12 months / ≤180,4434,0.45579612088407756,0.44118127441653016,0.47048749436725396
equipment_age,,≤12 months / 181–365,20893,0.4652754511080266,0.45851901041306753,0.4720446586055571
equipment_age,,≤12 months / 366+,667,0.5712143928035982,0.5333538588777947,0.6082593326607922
equipment_age,,13–24 months / ≤180,6472,0.4415945611866502,0.4295346924987146,0.4537237219008136
equipment_age,,13–24 months / 181–365,4814,0.5016618196925634,0.4875419657857961,0.5157790235279364
equipment_age,,13–24 months / 366+,22818,0.5432553247436235,0.5367853770177906,0.549710710669167
equipment_age,,25+ months / ≤180,3709,0.3321650040442168,0.31718787487884037,0.34748943121991027
equipment_age,,25+ months / 181–365,3375,0.44207407407407406,0.425394229817584,0.4588856321512963
equipment_age,,25+ months / 366+,12704,0.5584068010075567,0.5497553917372473,0.5670228986442347
billing_missingness,,Available,79707,0.4949126174614526,0.49144200406006283,0.49838372120945446
billing_missingness,,Missing,293,0.689419795221843,0.6342716062257542,0.7396653783214385
drop_vce_Mean_within_volume,"(0.332, 52.333]",False,9219,0.5038507430306974,0.49364508276492813,0.5140531955061458
drop_vce_Mean_within_volume,"(0.332, 52.333]",True,9201,0.5250516248233887,0.5148396621456078,0.5352426778992866
drop_vce_Mean_within_volume,"(52.333, 113.0]",False,9182,0.469178828142017,0.4589862643785534,0.47939717033046847
drop_vce_Mean_within_volume,"(52.333, 113.0]",True,9168,0.5286867364746946,0.5184588797264186,0.5388905633883158
drop_vce_Mean_within_volume,"(113.0, 212.333]",False,9152,0.45651223776223776,0.4463276513024322,0.46673331599586704
drop_vce_Mean_within_volume,"(113.0, 212.333]",True,9147,0.5002733136547501,0.4900287756266371,0.5105176222125671
drop_vce_Mean_within_volume,"(212.333, 2289.0]",False,9168,0.45538830715532286,0.44521509627361744,0.4655988876278031
drop_vce_Mean_within_volume,"(212.333, 2289.0]",True,9167,0.4695101996291044,0.4593087590043442,0.47973718323442993
blck_vce_Mean_within_volume,"(0.332, 52.333]",False,9222,0.5099761440034699,0.4997713206604152,0.5201726596064556
blck_vce_Mean_within_volume,"(0.332, 52.333]",True,9198,0.5189171559034573,0.5087005737732017,0.5291179434830825
blck_vce_Mean_within_volume,"(52.333, 113.0]",False,9177,0.5000544840361774,0.4898267878945227,0.510282134583279
blck_vce_Mean_within_volume,"(52.333, 113.0]",True,9173,0.4977651804208002,0.4875363158864194,0.5079959159621987
blck_vce_Mean_within_volume,"(113.0, 212.333]",False,9150,0.4734426229508197,0.4632254743538749,0.4836820614401072
blck_vce_Mean_within_volume,"(113.0, 212.333]",True,9149,0.48333151164061644,0.4731008930871116,0.4935761217642635
blck_vce_Mean_within_volume,"(212.333, 2289.0]",False,9169,0.44988548369505943,0.4397258419230976,0.4600870999961938
blck_vce_Mean_within_volume,"(212.333, 2289.0]",True,9166,0.47501636482653287,0.46480580314481335,0.48524785895428013
mou_Mean_vs_avg3mou,,At or above historical mean,36626,0.4723147490853492,0.4672051460036802,0.4774301590035806
mou_Mean_vs_avg3mou,,Below historical mean,43081,0.5141245560688006,0.5094039432537847,0.5188426501835655
rev_Mean_vs_avg3rev,,At or above historical mean,31968,0.4938063063063063,0.48832679316753497,0.499287307805972
rev_Mean_vs_avg3rev,,Below historical mean,47739,0.49565344896206454,0.49116895248637576,0.5001386448974552
mou_Mean_vs_avg6mou,,At or above historical mean,39839,0.47277793117297123,0.46787827266815235,0.47768283892471036
mou_Mean_vs_avg6mou,,Below historical mean,37638,0.5244433816887188,0.5193958643726783,0.5294859099691248
rev_Mean_vs_avg6rev,,At or above historical mean,35862,0.4951480675924377,0.48997422135847574,0.5003229531717925
rev_Mean_vs_avg6rev,,Below historical mean,41615,0.5002282830710081,0.4954245931952019,0.5050319308053233
totmrc_Mean_within_tenure,≤12 months,-11.291 to 39.99,8551,0.5242661676996843,0.5136724789166363,0.5348380635636225
totmrc_Mean_within_tenure,≤12 months,39.99 to 44.99,5930,0.42478920741989884,0.41226070736117093,0.437415087620841
totmrc_Mean_within_tenure,≤12 months,44.99 to 59.99,6311,0.4528600855648867,0.44061156350968217,0.46516596014154227
totmrc_Mean_within_tenure,≤12 months,59.99 to 341.925,5228,0.43286151491966335,0.41948493056732783,0.44633669160425904
totmrc_Mean_within_tenure,13–24 months,-26.916 to 30,10813,0.5531304910755572,0.543742414049582,0.5624808309128407
totmrc_Mean_within_tenure,13–24 months,30 to 42.53,6246,0.505283381364073,0.49288476771303436,0.5176755001649374
totmrc_Mean_within_tenure,13–24 months,42.53 to 59.99,11481,0.5129344133786256,0.503788738292933,0.5220714358387609
totmrc_Mean_within_tenure,13–24 months,59.99 to 359.93,5551,0.47054584759502793,0.4574403516989446,0.4836920816163669
totmrc_Mean_within_tenure,25+ months,-4.841 to 29.99,5820,0.5556701030927835,0.5428717451951207,0.5683950199772984
totmrc_Mean_within_tenure,25+ months,29.99 to 39.99,4197,0.5256135334762926,0.510490009125675,0.5406902132434779
totmrc_Mean_within_tenure,25+ months,39.99 to 54.99,4683,0.4744821695494341,0.46020716491546826,0.48879900435654783
totmrc_Mean_within_tenure,25+ months,54.99 to 409.99,4896,0.41360294117647056,0.39988112860408065,0.427460223741712
mou_Mean_within_tenure,≤12 months,-0.001 to 196.25,6511,0.49546920595914606,0.48333104834267204,0.5076127067167672
mou_Mean_within_tenure,≤12 months,196.25 to 422.625,6499,0.4583782120326204,0.44629242845204303,0.47051317054250613
mou_Mean_within_tenure,≤12 months,422.625 to 802.625,6505,0.44857801691006916,0.436525814453582,0.46069091693670544
mou_Mean_within_tenure,≤12 months,802.625 to 7667.75,6505,0.4611837048424289,0.4490963289973184,0.47331689873376553
mou_Mean_within_tenure,13–24 months,-0.001 to 153.5,8533,0.5559592171569202,0.5453942059654887,0.5664738666239636
mou_Mean_within_tenure,13–24 months,153.5 to 347.25,8513,0.516621637495595,0.5060011244806333,0.5272271563753999
mou_Mean_within_tenure,13–24 months,347.25 to 677.75,8525,0.5097947214076246,0.49918093560612176,0.5203996839664563
mou_Mean_within_tenure,13–24 months,677.75 to 12206.8,8520,0.48708920187793425,0.47648403673314016,0.497706004099642
mou_Mean_within_tenure,25+ months,-0.001 to 104,4900,0.5628571428571428,0.5489245812817957,0.5766912252594173
mou_Mean_within_tenure,25+ months,104 to 285.125,4898,0.5287872601061658,0.5147907873599123,0.5427386130437973
mou_Mean_within_tenure,25+ months,285.125 to 612.562,4899,0.47846499285568483,0.46449915756366805,0.4924645742289661
mou_Mean_within_tenure,25+ months,612.562 to 7359.25,4899,0.40722596448254744,0.39354580948156437,0.42105149952082654
custcare_Mean_within_tenure,≤12 months,-0.001 to 0.333,14528,0.4823100220264317,0.4741904000631981,0.4904389965995347
custcare_Mean_within_tenure,≤12 months,0.333 to 2.667,5349,0.45859039072723873,0.4452716093135582,0.47196860723161876
custcare_Mean_within_tenure,≤12 months,2.667 to 273,6154,0.43451413714657133,0.422174180001388,0.44693579865104077
custcare_Mean_within_tenure,13–24 months,-0.001 to 1.333,25892,0.5305499768268191,0.5244670204103481,0.5366238695117147
custcare_Mean_within_tenure,13–24 months,1.333 to 327.333,8253,0.4788561735126621,0.46809087748944533,0.4896411436786289
custcare_Mean_within_tenure,25+ months,-0.001 to 0.667,15165,0.5155951203428948,0.5076381780734365,0.5235441637872829
custcare_Mean_within_tenure,25+ months,0.667 to 675.333,4659,0.4309937754883022,0.41683649708373677,0.445264754764825
```

## 6. Model development and protected holdout
The fixed comparison used the same development folds for prior dummy, logistic, XGBoost and LightGBM (baseline and engineered as shown) and engineered CatBoost with shared one-hot encoding. Random Forest was considered and omitted to focus the budget. Engineered LightGBM is the fixed ROC-AUC leader. Adding features helped both fixed histogram models. Fold SD describes dispersion across overlapping training sets. Times differ between replays and workstation loads. Compare runtime direction only. Fixed configurations (trees, depth, learning rate) are XGBoost hist (240, 4, .05), LightGBM (240, 6, .05, 24 leaves) and CatBoost (260, 5, .08).

`outputs/tables/notebook_model_comparison.csv`

```csv
model,features,roc_auc_mean,roc_auc_std,average_precision_mean,log_loss_mean,brier_mean,accuracy_mean,precision_mean,recall_mean,f1_mean,fit_s_mean
catboost,engineered,0.6859153987324681,0.001790324817810385,0.6762319963442258,0.6367591482002769,0.22331899863629767,0.6318875061350415,0.628658901669294,0.6286757662023675,0.6286354138700069,11.33777669998623
dummy,baseline,0.5,0.0,0.4956249998423808,0.6931088990174482,0.24998085947299375,0.5043750001576192,0.0,0.0,0.0,0.7978606333296435
lightgbm,baseline,0.6799004302741567,0.0011753221266375023,0.6655254471683566,0.6404226321583274,0.22494682457543777,0.6278125294153091,0.6217333768962936,0.636115893174607,0.6288239194431525,5.5114047666623565
lightgbm,engineered,0.6871306871114116,0.0008151018638958024,0.6767192819534603,0.6355597570480921,0.2228056411830722,0.6336000128544107,0.6295576999718735,0.6335433970716536,0.6315284191318185,6.0019702333277865
logistic,baseline,0.6141814378378786,0.002387241920580353,0.5909719994617554,0.6747668098519535,0.24065357629662176,0.5838000198701859,0.583380890686489,0.560655707885441,0.5717873286351929,6.0263341333290255
logistic,engineered,0.6190108408102587,0.002965048278394279,0.5998587387086034,0.6729164593569243,0.239586839187633,0.5843375497144768,0.5851015968672444,0.5547036704264074,0.5694929618576627,6.672967533328726
xgboost,baseline,0.6771128643404056,0.0011334419328590621,0.6621748594101191,0.6426487763302233,0.2259197125699566,0.6252625289457564,0.6181718085300496,0.6380075186724511,0.627912256721566,6.196682799995567
xgboost,engineered,0.6847491386754343,0.00030498838826577686,0.6750130081059047,0.637284997067646,0.22359015431355192,0.6302375276972955,0.6270504997087679,0.6268346876589038,0.6269077713026077,6.935013233344459
```

Nested tuning used two CPU threads, sequential Optuna TPE, 15 completed trials per family and outer fold (90 total), 500-tree cap and early stopping after 35 rounds without inner AUC gain. Each of three outer development folds held out its full validation rows. Within outer training, reserve a stratified 20% for calibration and 25% of the remaining fit pool for inner model selection. Refit chosen tree count on the fit pool before outer prediction. The fixed/tuned/ablation rows share the smaller fitting partitions. Native CatBoost encoding was tested separately and did not replace the main shared pipeline. Sigmoid preserves discrimination for both tuned families and improves Brier/log loss. It reduces CatBoost ECE. LightGBM ECE is slightly higher after sigmoid (0.007666833059419248 vs 0.007319027388376039), while calibration slope moves toward 1. Isotonic lowers AP and worsens Brier/log loss versus sigmoid for both. The calibration estimates apply to the sampled mix. Logs and reports that name CatBoost as candidate describe the earlier development stage.

`outputs/tables/notebook_nested_comparison.csv`

```csv
family,configuration,train_auc_mean,roc_auc_mean,roc_auc_std,average_precision_mean,log_loss_mean,brier_mean,accuracy_mean,precision_mean,recall_mean,f1_mean,fit_s_mean
catboost,ablation,0.7679447924835549,0.6804969897060117,0.000623393714748477,0.6658578132263889,0.6406304280149493,0.22497845639736078,0.6273875267588931,0.6213499530545207,0.6354602559724638,0.628322931182752,18.82447079999838
catboost,fixed,0.7289903940978358,0.685406901984134,0.0007233361848866785,0.6752764338036652,0.6370393565322497,0.22345184833954868,0.631150006447315,0.6287680077911771,0.6245395834253132,0.6266329023130925,7.396214699993531
catboost,tuned,0.7723687139735901,0.6881172969688665,0.0011215692420205152,0.6786279426720979,0.6351932378010217,0.2226289266436523,0.6328875114479205,0.63074989651367,0.625422422393861,0.628069253143776,24.206748966661205
lightgbm,ablation,0.7604896898973633,0.6797865416308566,0.0009504905413818278,0.6660454707425868,0.6403807146928367,0.2249251572998867,0.6270499958209009,0.6215474318889109,0.6328624615844674,0.6271496024668523,3.737721266671239
lightgbm,fixed,0.769038084517662,0.6865400344052063,0.0005999343676052103,0.6763200708068017,0.6359549033327508,0.22298076844749604,0.6322375298854478,0.6292901704260564,0.6279444020751761,0.6286015694337355,2.897397433349397
lightgbm,tuned,0.7656543218650466,0.68747690361259,0.0018598378155873449,0.6775996926174774,0.6352622948333561,0.2226728278099642,0.6316750036349439,0.629000326149901,0.6262545502945402,0.6276046539037682,3.994891300001958
```

`outputs/tables/notebook_calibration.csv`

```csv
family,method,roc_auc,average_precision,brier,log_loss,ece,intercept,slope
catboost,isotonic,0.6875469836590304,0.6688730965707879,0.22288898164775472,0.6371390828781824,0.011219937052979903,-0.00451158385648207,0.9431071499558894
catboost,raw,0.6881172969688665,0.6786279426720979,0.2226289266436523,0.6351932378010217,0.011037857040143812,0.0029260096179482982,1.089998633422564
catboost,sigmoid,0.6881172969688665,0.6786279426720979,0.22250294033638832,0.6348491637388024,0.006049569113518723,-0.0031247692281838424,0.9926687988273596
lightgbm,isotonic,0.6867921982794593,0.6677794305397908,0.22294202100533367,0.6382311019752877,0.012786704373285204,-0.003694000519445701,0.9364321169563348
lightgbm,raw,0.68747690361259,0.6775996926174774,0.2226728278099642,0.6352622948333561,0.007319027388376039,0.0023854424409995322,1.0683987809601005
lightgbm,sigmoid,0.68747690361259,0.6775996926174774,0.22260260470284035,0.6350657920955348,0.007666833059419248,-0.0028523841820150054,0.9965129063673256
```

`outputs/tables/notebook_nested_search.csv`

```csv
family,fold,trials,inner_auc,trees
lightgbm,0,15,0.6902231608286581,281
catboost,0,15,0.6884356874510882,433
lightgbm,1,15,0.6849842462714535,470
catboost,1,15,0.6878905824274032,472
lightgbm,2,15,0.6913116833532202,86
catboost,2,15,0.6923619553608029,498
```

`outputs/tables/notebook_catboost_encoding_sensitivity.csv`

```csv
fold,roc_auc,average_precision,log_loss,brier,accuracy,precision,recall,f1,fixed_onehot_auc,native_minus_onehot_auc
0,0.6868422919339265,0.6799834991743585,0.6357744794790516,0.22290631796003346,0.6298796265046687,0.6280119329916622,0.6211697056820761,0.6245720806390263,0.6857931586924917,0.001049133241434852
1,0.6849837246331116,0.6734944078120543,0.6373130077427268,0.22356937943498364,0.6298796265046687,0.6262732966120879,0.6279791178028297,0.6271250472232717,0.6858551156235928,-0.000871390990481169
2,0.6841223716662015,0.6717047175856325,0.6383785633483144,0.22398823111301522,0.6333908347708693,0.6317401960784313,0.62409200968523,0.6278928136419001,0.6845724316363178,-0.00045005997011626775
```

`outputs/tables/notebook_development_revenue_capture.csv`

```csv
capacity_pct,contacts,random_pct,risk_pct,revenue_pct,risk_x_revenue_pct
5.0,3984,4.99924710134016,6.609041062562622,17.410236664256253,18.27304361723297
10.0,7969,9.999749033780054,13.89271692678803,27.243965697223437,28.750540591543388
20.0,15938,19.999498067560108,27.146330764738558,42.16334923696146,44.84552905621862
30.0,23907,29.99924710134016,39.08031863682304,54.15774679157862,56.995255697954285
```

`outputs/tables/notebook_nested_revenue_capture.csv`

```csv
family,method,capacity_pct,n_contacts,risk_churn_lift,random_pct,risk_pct,revenue_pct,risk_x_revenue_pct,delta_pp,lower_pp,upper_pp
lightgbm,sigmoid,5.0,3984,1.7132397236002834,4.99924710134016,6.504575252637504,17.410236664256267,18.294210222971685,0.8839735587154174,0.6217510443642928,1.13477342905085
lightgbm,sigmoid,10.0,7969,1.600699401356728,9.999749033780054,13.706683703812175,27.24396569722338,28.89626462441324,1.6522989271898603,1.3709648839774544,1.99520819094491
lightgbm,sigmoid,20.0,15938,1.4668218021303137,19.999498067560108,27.12741795804135,42.1633492369614,44.83434533557275,2.67099609861135,2.323220323408876,2.9947130380620623
lightgbm,sigmoid,30.0,23907,1.3816269662589593,29.99924710134016,39.17445847095465,54.15774679157851,56.99337368011344,2.8356268885349367,2.5369156414478073,3.153817938948205
catboost,sigmoid,5.0,3984,1.7056320871722184,4.99924710134016,6.818737581576268,17.410236664256267,18.348496836019716,0.9382601717634498,0.6564961500565046,1.2580652457818404
catboost,sigmoid,10.0,7969,1.5979102847061777,9.999749033780054,14.099712371836437,27.24396569722338,28.84276471822103,1.5987990209976488,1.3095379514437278,1.94970198711574
catboost,sigmoid,20.0,15938,1.4663146900120319,19.999498067560108,27.471490072420686,42.1633492369614,44.70395442474802,2.540605187786621,2.215989600762699,2.8446405652697777
catboost,sigmoid,30.0,23907,1.3857683818915947,29.99924710134016,39.459473921227264,54.15774679157851,56.8944483266799,2.7367015351013935,2.4659896157727337,3.0458098706816825
```

`outputs/tables/notebook_nested_revenue_capture_by_fold.csv`

```csv
family,fold,capacity_pct,delta_pp
lightgbm,0,5.0,0.9266647251200938
lightgbm,0,10.0,1.5650587230711666
lightgbm,0,20.0,2.8879818515604505
lightgbm,0,30.0,2.966936785056795
lightgbm,1,5.0,0.6844732071238341
lightgbm,1,10.0,1.6781156586753554
lightgbm,1,20.0,2.554736434703231
lightgbm,1,30.0,2.7763434691653543
lightgbm,2,5.0,1.061180567988107
lightgbm,2,10.0,1.5942789686026415
lightgbm,2,20.0,2.5569157272818774
lightgbm,2,30.0,2.783127118907114
catboost,0,5.0,1.1559721752056467
catboost,0,10.0,1.4998593636457225
catboost,0,20.0,2.6422063068080592
catboost,0,30.0,2.9011508323729007
catboost,1,5.0,0.8669317293061696
catboost,1,10.0,1.7243130158547337
catboost,1,20.0,2.5230258949631548
catboost,1,30.0,2.6217080695984385
catboost,2,5.0,0.7822077789506138
catboost,2,10.0,1.5531934499075029
catboost,2,20.0,2.449339232352765
catboost,2,30.0,2.737785669716164
```

**Freeze.** Choose LightGBM with sigmoid for similar probability quality, faster fit and higher development coverage than CatBoost at 10%, 20% and 30% only. CatBoost was not scored on the final holdout. Compare the three former LightGBM winners on a common 48,000 training/16,000 validation selection partition, with AUC, then lower log loss and earlier index as tie-break. Refit winner on 64,000 and fit binomial sigmoid on disjoint 16,000 using clipped probability logits and C=1e6. Classification threshold score ≥0.5. Membership/model seed 42, final fit/inner/bootstrap/budget seeds 142/143/144/145. LightGBM 4.7.0, CPU, two threads. Candidate-pool selection and winner below are from `outputs/models/notebook_final_freeze.json`.

`outputs/models/notebook_final_freeze.json`

```csv
candidate,auc,log_loss,trees,learning_rate,colsample_bytree,subsample,reg_alpha,reg_lambda,max_depth,num_leaves,min_child_samples
1,0.6871833155976004,0.634218520681606,281,0.0272789164934101,0.7906296667201201,0.8253879974101493,0.1204726552225845,0.0103631928196759,8,33,103
2,0.6866793238857349,0.6343302577541403,470,0.0425370997142244,0.9482844717517522,0.982614446298694,0.1119278310389916,0.083248900081131,6,16,110
3,0.68440091507006,0.635525276582367,86,0.0703767225548557,0.9680926657505656,0.8897216011627267,0.4130463558821149,5.000755612011986,8,51,38
```

Frozen holdout comparisons preserve the earlier boundary. Accuracy/precision/recall/F1 and confusion use ≥0.5. ROC-AUC and AP are ranking metrics, with AP the precision–recall summary used here. Lower Brier/log loss is better. ECE is the sample-weighted absolute reliability gap using ten equal-width probability bins; calibration intercept/slope are retrospective diagnostics. Intervals are pointwise fixed-model resampling estimates. Source metrics remain in fraction units.

`outputs/tables/notebook_final_holdout_metrics.csv`

```csv
measure,holdout,lower_95,upper_95,outer_development_mean
roc_auc,0.6876528118337484,0.680671224957333,0.6949218249443915,0.68747690361259
average_precision,0.6794670275254863,0.6702753470013443,0.6900888440118151,0.6775996926174774
log_loss,0.6343786846438184,0.6300716183775099,0.6388528112996698,0.6350657920955348
brier,0.2223842545499907,0.22048943632312057,0.22434593209345316,0.22260260470284035
accuracy,0.6311,,,
precision,0.626750700280112,,,
recall,0.6320621468926554,,,
f1,0.629395218002813,,,
ece,0.0044400209396507585,,,0.007666833059419248
calibration_intercept,-0.0032151359425633894,,,
calibration_slope,0.9932025376140233,,,
observed_prevalence,0.4956,,,
mean_predicted_risk,0.4962834554257055,,,
```

`outputs/tables/notebook_final_confusion.csv`

```csv
measure,Predicted nonchurn,Predicted churn
Observed nonchurn,6357,3731
Observed churn,3647,6265
```

## 7. Leakage, robustness, explainability and subgroup results
No eligible single feature triggered the direction-free AUC ≥0.80 screen (largest ~0.575 for equipment age). This does not rule out multivariate timing leakage. Historical windows may overlap. The dictionary labels both reported changes as percentages against a prior three-month average. Encoding and window alignment remain unresolved (see `research/DATA_DICTIONARY_REVIEW.md`). The full-sample structural audit’s source-decile class-rate range was 37.62–55.11% (`reports/LEAKAGE_REVIEW.md`). Prompt 09D uses a separate development-only tail block, below. Do not interpret source order as time.

**Prompt 09D sensitivity.** Fixed final LightGBM configuration, development folds and disjoint calibration refits; compare pooled OOF probabilities on the same rows and economic eligibility. No change to frozen predictions. Billing indicator suppression retains median imputation, so indirect proxies can remain. The broader family removes related current billing, usage, changes and derivatives. Removing lifetime accumulators, three/six-month windows or equipment snapshots tests distinct timing risks. All-model billing measure remains available to the economic queue even if excluded as a predictor. Dropping reported changes or explicit indicators reduced AUC ~0.0011. Larger reductions for consolidated groups imply dependence and justify timing verification. Combined ablation loses ~0.068 AUC and ~1.59 pp of coverage.

**Source-block stress.** The last 10,000 Record positions were preselected from the observed lower-prevalence cohort pattern. All 8,019 development members of the final source decile enter this strict block evaluation. Fitting and calibration use only development members below source position 90,000. Prompt 10B.1 replayed the retained code and matched the saved block results for both variants. Both the full and combined-removal variants retain positive historical coverage gain over revenue-only. Sample mix and prevalence affect AP and Brier. This reused historical sample offers no temporal/external validation. Exact pooled and per-fold results:

`outputs/tables/notebook_robustness_ablations.csv`

```csv
variant,rows,prevalence,eligible_revenue,contacts,roc_auc,average_precision,brier,coverage_pct,revenue_only_pct,increment_pp,delta_roc_auc,delta_average_precision,delta_brier,delta_coverage_pct,delta_increment_pp
All 77,80000,0.495625,79692,15938,0.6879493086189412,0.6774986103281535,0.2224938818105044,44.85911187595829,42.16334923696147,2.6957626389968183,0.0,0.0,0.0,0.0,0.0
Omit reported changes,80000,0.495625,79692,15938,0.6869003998743654,0.6758212586261962,0.22282413340121915,44.80682323822898,42.16334923696147,2.6434740012675064,-0.0010489087445758605,-0.0016773517019572637,0.0003302515907147585,-0.052288637729311915,-0.052288637729311915
Suppress billing flags,80000,0.495625,79692,15938,0.686819122089035,0.6758521277331954,0.2228075878296946,44.92990419079626,42.16334923696147,2.7665549538347847,-0.001130186529906263,-0.001646482594958143,0.0003137060191902019,0.07079231483796633,0.07079231483796633
Omit billing family,80000,0.495625,79692,15938,0.6580442177604223,0.638944181816175,0.23059531520932233,43.93675646294912,42.16334923696147,1.773407225987647,-0.02990509085851889,-0.038554428511978545,0.008101433398817942,-0.9223554130091713,-0.9223554130091713
Omit lifetime aggregates,80000,0.495625,79692,15938,0.6845082326615631,0.6741129304553792,0.2234242670474479,44.767950602305504,42.16334923696147,2.604601365344031,-0.0034410759573780814,-0.003385679872774272,0.0009303852369434984,-0.09116127365278714,-0.09116127365278714
Omit historical windows,80000,0.495625,79692,15938,0.6702219148028521,0.6506188865924943,0.22755348169041667,44.31021986872377,42.16334923696147,2.1468706317622974,-0.01772739381608912,-0.026879723735659167,0.00505959987991228,-0.5488920072345209,-0.5488920072345209
Omit handset snapshots,80000,0.495625,79692,15938,0.6729602560196014,0.6681735784969332,0.2261578031297282,44.62741324873811,42.16334923696147,2.4640640117766353,-0.014989052599339803,-0.009325031831220354,0.0036639213192238007,-0.23169862722018308,-0.23169862722018308
Omit combined timing groups,80000,0.495625,79692,15938,0.619792906331891,0.5969264851536996,0.2387741224711498,43.266974596034956,42.16334923696147,1.103625359073483,-0.06815640228705022,-0.08057212517445389,0.0162802406606454,-1.5921372799233353,-1.5921372799233353
```

`outputs/tables/notebook_robustness_fold_metrics.csv`

```csv
variant,fold,rows,roc_auc,average_precision,brier,coverage_pct,revenue_only_pct,increment_pp
All 77,0,26667,0.6890871534435346,0.6814804065344908,0.2220313931538765,45.266494834248185,42.378512982687624,2.8879818515605606
All 77,1,26667,0.688544706842292,0.6779028576023681,0.22238374449842255,44.457361629711464,41.781094093581906,2.676267536129558
All 77,2,26666,0.6865812983248873,0.6735539764505858,0.22306652925322493,44.893736109085985,42.32728333903623,2.5664527700497572
Omit reported changes,0,26667,0.6881421077338439,0.6798812902447959,0.22231884586026274,45.177518707220955,42.378512982687624,2.7990057245333304
Omit reported changes,1,26667,0.687381875263158,0.6754076918301561,0.22276444496905357,44.32346974372841,41.781094093581906,2.5423756501465036
Omit reported changes,2,26666,0.6855158105079344,0.6725123723083889,0.2233891305614698,44.929360234195755,42.32728333903623,2.6020768951595272
Suppress billing flags,0,26667,0.6880936064936084,0.679677712248308,0.22232241160526728,45.23720584232608,42.378512982687624,2.8586928596384524
Suppress billing flags,1,26667,0.6869959973257377,0.6753034598011021,0.22282817436461214,44.53488646360459,41.781094093581906,2.753792370022687
Suppress billing flags,2,26666,0.6856509711108311,0.6729271492934663,0.2232721949417532,44.96455222231263,42.32728333903623,2.6372688832764055
Omit billing family,0,26667,0.6587650634687274,0.6411955474502995,0.2303609779444273,43.99591220107011,42.378512982687624,1.617399218382488
Omit billing family,1,26667,0.6548292738905312,0.6343114153911042,0.231436156557345,43.45106729217007,41.781094093581906,1.669973198588167
Omit billing family,2,26666,0.6606916028335599,0.6424554064313519,0.229988788381723,44.23659114352533,42.32728333903623,1.909307804489103
Omit lifetime aggregates,0,26667,0.6848421501766482,0.678260215990721,0.22312065015776686,45.181894738366616,42.378512982687624,2.8033817556789913
Omit lifetime aggregates,1,26667,0.6859429657591483,0.674491868833621,0.22317202198972425,44.387445349393474,41.781094093581906,2.6063512558115676
Omit lifetime aggregates,2,26666,0.6831272699757869,0.670384763226888,0.22398014984019674,44.66126556562184,42.32728333903623,2.3339822265856114
Omit historical windows,0,26667,0.6709265244462395,0.6530650192076491,0.22733042493417618,44.59551705722692,42.378512982687624,2.2170040745392967
Omit historical windows,1,26667,0.667322638159203,0.6471430549410504,0.2283122183134911,43.722987461199686,41.781094093581906,1.94189336761778
Omit historical windows,2,26666,0.6728195490202256,0.653181235451841,0.22701778173508555,44.58347886206809,42.32728333903623,2.256195523031863
Omit handset snapshots,0,26667,0.6729555858133591,0.6708126573119937,0.22597300154989433,45.0924863733425,42.378512982687624,2.7139733906548784
Omit handset snapshots,1,26667,0.6754875086242709,0.6704217468289174,0.22559960043663388,43.98057838246563,41.781094093581906,2.199484288883724
Omit handset snapshots,2,26666,0.6707416294994464,0.663529684811663,0.22690083526601312,44.73940239161699,42.32728333903623,2.4121190525807634
Omit combined timing groups,0,26667,0.6197536882909331,0.5983177875748726,0.2386492073641117,43.615501875289766,42.378512982687624,1.2369888926021417
Omit combined timing groups,1,26667,0.61826131885459,0.5937159381078989,0.23925080545477415,42.766704240486135,41.781094093581906,0.9856101469042287
Omit combined timing groups,2,26666,0.6215983948711485,0.5995862470568136,0.2384223414029384,43.46041810654826,42.32728333903623,1.1331347675120327
```

`outputs/tables/notebook_robustness_source_block.csv`

```csv
variant,rows,prevalence,eligible_revenue,contacts,roc_auc,average_precision,brier,coverage_pct,revenue_only_pct,increment_pp,delta_vs_pooled_roc_auc,delta_vs_pooled_average_precision,delta_vs_pooled_brier,delta_vs_pooled_coverage_pct,delta_vs_pooled_increment_pp
All 77,8019,0.3776031924180072,7833,1566,0.6940484946880607,0.5524444820797141,0.21267622662735305,50.87814779175881,47.883070645531035,2.9950771462277785,0.006099186069119522,-0.12505412824843942,-0.009817655183151336,6.019035915800522,0.2993145072309602
Omit combined timing groups,8019,0.3776031924180072,7833,1566,0.622105059913657,0.4989325548517477,0.2253398776372212,48.69812264321028,47.883070645531035,0.8150519976792481,0.0023121535817660632,-0.09799393030195191,-0.013434244833928605,5.431148047175327,-0.28857336139423495
```

**Frozen model attribution.** Final LightGBM TreeSHAP uses seed 251 and 1,200 sampled development calibration rows held out of booster fitting. Explain raw booster log-odds before sigmoid. Sum one-hot contributions back to source fields; missing flags stay separate. Max additivity error 6.33e−8 (printed precision). Device age ranks first in all three partitions; tenure and 3-month usage ratio swap second/third. High mean absolute attribution measures influence regardless of sign. In the 25+ month stratum, median equipment-age contribution changes from about −0.366 to +0.205 between ≤180 and ≥366 equipment days. The corresponding 13–24 month contrast is smaller. Suppressed medians have fewer than 25 examples. This stratified contribution comparison is descriptive; correlated features or model interactions can contribute, and no causal effect or exact SHAP interaction statistic was estimated.

`outputs/tables/notebook_final_lightgbm_attribution.csv`

```csv
measure,mean_absolute_shap_log_odds,partition_1,partition_2,partition_3,rank_min,rank_max
eqpdays,0.24506152,1.0,1.0,1.0,1.0,1.0
months,0.16123606,3.0,2.0,2.0,2.0,3.0
usage_vs_3m_ratio,0.1519791,2.0,3.0,3.0,2.0,3.0
totmrc_Mean,0.083964586,4.0,5.0,5.0,4.0,5.0
hnd_price,0.08119425,5.0,4.0,4.0,4.0,5.0
avgqty,0.062870175,6.0,6.0,6.0,6.0,6.0
usage_vs_6m_ratio,0.055282187,7.0,7.0,9.0,7.0,9.0
revenue_vs_3m_ratio,0.051830277,8.0,8.0,7.0,7.0,8.0
voice_drops_per_attempt,0.04974466,9.0,9.0,8.0,8.0,9.0
avgrev,0.04412236,10.0,11.0,10.0,10.0,11.0
```

`outputs/tables/notebook_final_lightgbm_equipment_tenure.csv`

```csv
tenure,equipment,n,median_shap
≤12 months,≤180 days,72,-0.33973315
≤12 months,181–365 days,296,-0.23128586
≤12 months,366+ days,9,
13–24 months,≤180 days,94,-0.29345006
13–24 months,181–365 days,75,-0.1778993
13–24 months,366+ days,378,0.17250028
25+ months,≤180 days,48,-0.36585015
25+ months,181–365 days,43,-0.2551678
25+ months,366+ days,184,0.20475014
```

**Subgroups.** Earlier Phase 8 error and SHAP outputs belong to sigmoid-calibrated CatBoost on pooled development OOF, the then-leading candidate. At threshold 0.50 CatBoost had 14,674 false positives and 14,699 false negatives (526 and 481 high-confidence, respectively, defined by scores ≥0.8 for false positives or ≤0.2 for false negatives). For 366+ day equipment, FPR was 0.538914 and FNR 0.274923, versus 0.169802 and 0.615284 at ≤180 days. Differences warrant subgroup calibration and contact monitoring. The saved non-sensitive subgroup aggregates follow. Sensitive audit categories are intentionally excluded from the handoff. No validated frozen-model subgroup error or fairness estimate on a representative population is available. The equipment attribution grid above is a separate final-model diagnostic.

`outputs/tables/notebook_segment_metrics.csv`

```csv
segment,group,n,churn_rate,mean_score,roc_auc,brier,false_positive_rate,false_negative_rate,high_confidence_errors
Tenure,25+ months,19824,0.4957122679580307,0.5019995233252835,0.6827773069887791,0.22410158369045421,0.37751325397619284,0.36582883891319834,222
Tenure,13–24 months,34145,0.5180553521745497,0.5193586973835411,0.6519705144025056,0.23105817817546614,0.4087870685464268,0.37854033580191077,235
Tenure,≤12 months,26031,0.4661365295224924,0.46173634486015114,0.7271964466636436,0.2100635144179669,0.30028063610851263,0.3632767430360969,550
Equipment,181–365 days,29082,0.4686060105907434,0.4615634782462639,0.7199594095378887,0.21268833871004558,0.2858159699754109,0.40035221602582916,538
Equipment,366+ days,36189,0.5490895023349637,0.5575025916042695,0.644952550273569,0.23105310273460333,0.5389140826081628,0.2749232549947159,314
Equipment,≤180 days,14615,0.41813205610673965,0.41420075659277833,0.6738941028723399,0.22073071938724886,0.1698024459078081,0.6152839142529865,153
Monthly revenue,"(-6.1690000000000005, 33.305]",19929,0.5270209242811983,0.5286351657600092,0.6850822774227218,0.22224057456249852,0.4276469340123064,0.31505284204512995,248
Monthly revenue,"(48.258, 70.682]",19927,0.4888844281627942,0.4884993978446688,0.6860649529586453,0.22297650385416098,0.3466863033873343,0.39098747690412644,214
Monthly revenue,"(33.305, 48.258]",19925,0.47633626097867,0.48265633402875474,0.7140158022651404,0.21491359388985742,0.34953038144527504,0.34401011484564326,372
Monthly revenue,"(70.682, 3843.262]",19926,0.487403392552444,0.48242178101047967,0.6586941531134868,0.2306386900610742,0.3327785392598394,0.443163097199341,167
Monthly revenue,Missing,293,0.689419795221843,0.7011552300216065,0.7911543901642911,0.1709540393333697,0.7252747252747253,0.0594059405940594,6
Monthly usage,"(151.5, 356.25]",19915,0.49892041174993723,0.4988649714974885,0.6921389991445805,0.22103772309217903,0.38981861910011023,0.33997584541062803,248
Monthly usage,"(356.25, 704.25]",19920,0.4798694779116466,0.48039873689359497,0.6803025993358555,0.22460285395239848,0.34108676768651675,0.4048540642326603,210
Monthly usage,"(-0.001, 151.5]",19948,0.5439141768598356,0.5460427772163516,0.7056521866860899,0.21551687619881107,0.45284677951198066,0.2644239631336405,422
Monthly usage,"(704.25, 12206.75]",19924,0.45688616743625776,0.45684910244002264,0.6563594455969071,0.22962052532844135,0.28315312817669347,0.5020322970449302,121
Monthly usage,Missing,293,0.689419795221843,0.7011552300216065,0.7911543901642911,0.1709540393333697,0.7252747252747253,0.0594059405940594,6
Monthly billing,Available,79707,0.4949126174614526,0.495554488102923,0.6874386951515907,0.22269242474525797,0.36285054273578576,0.37231291827215574,1001
Monthly billing,Missing,293,0.689419795221843,0.7011552300216065,0.7911543901642911,0.1709540393333697,0.7252747252747253,0.0594059405940594,6
```

## 8. Holdout business targeting
Eligible for the same four policies: finite positive observed mean monthly revenue. Churn metrics on full holdout and coverage on eligible rows have different denominators. Eligible n=19,934 from n=20,000, with 9,869 eligible churners. Holdout aggregate exposure is sum of calibrated p × monthly revenue. Historical churn-associated revenue is sum of observed churn labels × monthly revenue. The former is model-based monthly exposure, and both figures apply to the eligible historical sample only. Neither measures realized savings.

Risk–value matrix uses frozen development 80th percentiles from eligible development OOF scores and revenue: risk q80 0.630493834089857, value q80 78.815 MU, with ≥ at cutoff. Proposed playbook: high/high proactive retention review, high risk/lower value low-cost outreach, lower risk/high value monitor and respond to verified service issues, lower/lower standard service. Matrix rates and eligible shares are fractions.

`outputs/tables/notebook_final_revenue_exposure.csv`

```csv
measure,value
holdout_customers,20000.0
eligible,19934.0
excluded,66.0
churners_eligible,9869.0
monthly_revenue_mu,1166814.4616669419
historical_churn_revenue_mu,570387.2900000289
probability_weighted_exposure_mu,572342.249615059
monthly_revenue_top_decile_share,0.26836130075012726
exposure_top_decile_share,0.2896203205515422
```

`outputs/tables/notebook_final_risk_value_segments.csv`

```csv
high_risk,high_value,customers,mean_probability,observed_churn,mean_monthly_revenue_mu,monthly_revenue_mu,exposure_mu,historical_churn_revenue_mu,eligible_share
False,False,12633,0.4371625958731608,0.4367925275073221,42.723033655240165,539720.084166649,234367.48699842376,234864.369166646,0.6337413464432627
False,True,3289,0.43628715966397225,0.43022195196108237,123.12469950346915,404957.13666691,178206.04097737238,174830.05583333,0.1649944817899067
True,False,3303,0.73251265791076,0.7390251286709052,40.82384473710354,134841.159166653,98015.39576358505,98764.695833323,0.1656967994381459
True,True,709,0.7087099871147919,0.6981664315937941,123.12564409976022,87296.08166673,61753.32587567779,61928.16916673,0.03556737232868466
```

For each cap, take floor(cap × eligible n). Tie-breaking is analytic random expectation within the boundary tie group, permitting fractional counts. Random baseline uses analytical expectation. Sort by calibrated risk, monthly revenue, or calibrated risk × monthly revenue descending. Churn capture denominator is all eligible observed churners. Revenue coverage denominator is all eligible observed churn-associated monthly revenue. Lifts are multiplicative versus random. Absolute billing volumes are MU. Predeclared comparison is only risk × revenue versus revenue-only at 20%. 1,000 paired customer bootstrap draws, with capacities and rankings recalculated, produce pointwise percentile intervals (conditional on frozen model, no refit or campaign effect). All other caps/comparisons are descriptive secondary endpoints. At the primary cap there is a tradeoff: risk-only captures more observed churners, while risk × revenue covers more associated billing. Revenue-only is the active business benchmark.

`outputs/tables/notebook_final_targeting.csv`

```csv
policy,capacity_pct,contacts,historical_churners_captured,churn_capture_pct,historical_churn_revenue_captured_mu,revenue_capture_pct,churn_lift_vs_random,revenue_lift_vs_random,revenue_delta_vs_risk_pp,revenue_delta_vs_revenue_pp
random,5.0,996,493.10344135647637,4.996488411758804,28499.334846996528,4.996488411758804,1.0,1.0,-1.730509747693769,-12.15256248429028
random,10.0,1993,986.701966489415,9.997993378147887,57027.28348400008,9.997993378147887,1.0,1.0,-4.029379584530266,-16.873800609423625
random,20.0,3986,1973.40393297883,19.995986756295775,114054.56696800016,19.995986756295775,1.0,1.0,-8.044456606326555,-21.43629493954068
random,30.0,5980,2960.6009832447075,29.99899668907394,171110.46424200726,29.99899668907394,1.0,1.0,-10.123660146431451,-23.67484262456915
risk only,5.0,996,850.0,8.61282804742122,38369.94250005335,6.726998159452573,1.723776247964805,1.346345193880799,0.0,-10.42205273659651
risk only,10.0,1993,1581.0,16.019860168203465,80010.35250001668,14.027372962678154,1.6023075393525734,1.4030188290919534,0.0,-12.84442102489336
risk only,20.0,3986,2921.0,29.597730266491034,159939.12500005448,28.04044336262233,1.4801835301862327,1.4023035574272793,0.0,-13.391838333214123
risk only,30.0,5980,4091.0,41.453034755294354,228854.53500005056,40.122656835505396,1.3818140381472201,1.3374666243460946,0.0,-13.551182478137697
revenue only,5.0,996,504.00000000000006,5.106900395176817,97816.00666670005,17.149050896049083,1.022097916440308,3.4322206883719124,10.42205273659651,0.0
revenue only,10.0,1993,976.0000000000001,9.889553146215423,153273.29750009987,26.871793987571515,0.9891538003846375,2.687718722269195,12.84442102489336,0.0
revenue only,20.0,3986,1904.5000000000002,19.29780119566319,236324.46875005958,41.43228169583645,0.9650837155904416,2.0720298628319216,13.391838333214123,0.0
revenue only,30.0,5980,2886.5,29.248150775154524,306148.7575000589,53.67383931364309,0.9749709658059036,1.7891878141775275,13.551182478137697,0.0
risk × revenue,5.0,996,583.0,5.9073867666430235,101944.2566667011,17.872813517057143,1.1823077088982132,3.577074946275272,11.14581535760457,0.7237626210080589
risk × revenue,10.0,1993,1170.0,11.855304488803323,163412.87666673172,28.649459679707,1.185768387756174,2.865520969670243,14.622086717028848,1.7776656921354883
risk × revenue,20.0,3986,2290.0,23.203972033640692,251795.8366667319,44.14471379029486,1.1604314563938625,2.2076786871443494,16.104270427672528,2.7124320944584057
risk × revenue,30.0,5980,3412.9999999999995,34.58303779511602,323363.44666671066,56.69190957370286,1.1528064806151217,1.8897935208063426,16.569252738197466,3.0180702600597686
```

`outputs/tables/notebook_final_targeting_intervals.csv`

```csv
capacity_pct,delta_vs_revenue_pp,lower_vs_revenue_pp,upper_vs_revenue_pp,delta_vs_risk_pp,lower_vs_risk_pp,upper_vs_risk_pp
5.0,0.7237626210080589,0.11522939648918394,1.2887537537935927,11.14581535760457,10.122918318219192,12.242383136906948
10.0,1.7776656921354883,1.130973679418655,2.2850071937701157,14.622086717028848,13.453411893888639,15.83515861659667
20.0,2.7124320944584057,2.055185879303445,3.36195735123148,16.104270427672528,14.891131446895029,17.395906729752493
30.0,3.0180702600597686,2.490384693799593,3.617486862156877,16.569252738197466,15.325035452942029,17.756953019680303
```

## 9. Financial model and sensitivity (illustrative)
For selected customer i, let p be calibrated sample risk, R mean monthly revenue (MU), s assumed prevention probability conditional on otherwise churning, H retained months, m contribution margin, c expected cost per contact (MU). w is the membership weight (including expected ties). Expected prevented churn = Σ w p s. Expected retained revenue = Σ w p s R H. Contribution = m × retained revenue. Total cost = kc + F + M with k contacts, shared campaign fixed cost F=2,000 MU and additional ML cost M=1,500 MU on both model-based policies or zero on revenue-only. Net benefit = contribution − total cost. ROI = net / total cost. Expected intervention cost may be contact cost + acceptance probability × accepted-offer cost. Count discounts/offer costs once. All probabilities are historical-sample calibrated. No observed holdout churn label enters the financial calculator or determines queue choice.

Scenarios use (s, m, H, c, capacity): Conservative (0.03, 0.30, 1, 8, 10%); Central (0.10, 0.45, 3, 7, 20%); Optimistic (0.20, 0.60, 6, 6, 30%). All policies lose money under conservative assumptions. Signed savings, ROI and contact counts are available for each policy below. ROI is a fraction. At the central assumptions, risk × revenue beats the revenue-only queue by 2,340.851480914373 MU in extra contribution, which is the maximum additional ML cost at equal reach; after assumed ML cost the net advantage is 840.851480914373 MU. Optimistic results are a sensitivity bound under the stated inputs, with no probability attached.

`outputs/tables/notebook_financial_scenarios.csv`

```csv
scenario,policy,contacts,expected_prevented,retained_revenue_mu,incremental_contribution_mu,variable_cost_mu,campaign_fixed_mu,ml_fixed_mu,net_benefit_mu,roi
Conservative,risk only,1993,47.50437844150005,2387.6812796135546,716.3043838840664,15944.0,2000.0,1500.0,-18727.695616115932,-0.9631606467864602
Conservative,revenue only,1993,29.570650416418253,4643.589195846116,1393.0767587538348,15944.0,2000.0,0.0,-16550.923241246164,-0.9223653166097951
Conservative,risk × revenue,1993,35.57351277882622,4971.243329943079,1491.3729989829235,15944.0,2000.0,1500.0,-17952.627001017077,-0.9232990640309132
Central,risk only,3986,290.556251809894,47674.71083213127,21453.619874459073,27902.0,2000.0,1500.0,-9948.380125540927,-0.31680721372972825
Central,revenue only,3986,193.26405005214136,71874.63923050901,32343.587653729057,27902.0,2000.0,0.0,2441.587653729057,0.08165298821915112
Central,risk × revenue,3986,233.96418616280997,77076.5314103187,34684.43913464341,27902.0,2000.0,1500.0,3282.439134643413,0.10452962023576247
Optimistic,risk only,5980,822.7766930817465,274201.55432963197,164520.93259777917,35880.0,2000.0,1500.0,125140.93259777917,3.1777788877038895
Optimistic,revenue only,5980,582.479806736531,371065.5415759519,222639.32494557113,35880.0,2000.0,0.0,184759.32494557113,4.877490098879914
Optimistic,risk × revenue,5980,688.0901538118139,392555.0766154407,235533.04596926444,35880.0,2000.0,1500.0,196153.04596926444,4.9810321475181425
```

`outputs/tables/notebook_incremental_ml_value.csv`

```csv
scenario,policy,extra_contribution_mu,maximum_additional_ml_cost_mu,net_advantage_after_ml_cost_mu
Conservative,risk only,-676.7723748697684,0.0,-2176.772374869768
Conservative,risk × revenue,98.29624022908865,98.29624022908865,-1401.7037597709132
Central,risk only,-10889.967779269984,0.0,-12389.967779269984
Central,risk × revenue,2340.851480914356,2340.851480914356,840.8514809143562
Optimistic,risk only,-58118.39234779196,0.0,-59618.39234779196
Optimistic,risk × revenue,12893.721023693302,12893.721023693302,11393.721023693302
```

**Break-even on fixed queues.** Let S=Σ w p R. Campaign s*=(kc+F+M)/(S H m); c_max=(s S H m−F−M)/k; H_min=(kc+F+M)/(s S m). A negative c_max means even free variable contacts cannot make the modeled campaign profitable with the remaining assumptions. Extra ML cost ceiling is the contribution difference against revenue-only at matched operating cost. Use max(0, difference) when reporting feasible spend, and preserve the signed contribution difference in comparisons. Break-even fractions are conditional effectiveness, not percentage points of overall churn.

`outputs/tables/notebook_break_even.csv`

```csv
scenario,min_effectiveness,max_contact_cost_mu,min_retained_months
Conservative,0.3911295164910514,-1.00784094381188,13.037650549701715
Central,0.09053627731473143,7.8234920056807375,2.7160883194419427
Optimistic,0.03343904447712942,38.80151270389037,1.0031713343138826
```

**Constrained pilot queue.** With constant assumptions, per-contact variable net is p × s × R × H × m − c. This is monotonic in pR. Rank by pR and select min(floor(variable budget/c), capacity limit, count with positive variable net). Compare campaign net after fixed costs to zero. Central variable budget 20,000 MU, cost 7, slots 2,857 vs 3,986 cap, 2,185 positive variable-net contacts. This trimmed ML queue is a separate simulation from the matched 3,986-contact policy comparison. Variable costs, offer-level response or intervention constraints would require verified inputs and a dedicated optimization.

`outputs/tables/notebook_budget_queue.csv`

```csv
eligible,capacity_limit,budget_limit,positive_variable_net,contacts,expected_prevented,retained_revenue_mu,incremental_contribution_mu,variable_cost_mu,campaign_fixed_mu,ml_fixed_mu,net_benefit_mu,roi
19934,3986,2857,2185,2185,129.90291590427597,52751.82698699608,23738.322144148235,15295.0,2000.0,1500.0,4943.322144148235,0.26301261740613113
```

**One-way sensitivity.** Keep central assumptions except for the parameter varied. In the 1%–50% contact grid, total ML campaign net is positive on 2%–27%, and incremental advantage is positive on 11%–50%, in the saved grid only. For prior shift, odds(p′)=odds(p) × odds(π′)/odds(0.495625); re-evaluate the scenario under the illustrative change. This needs stable class-conditional feature distributions and a representative prevalence, both unverified. The grid’s 10% and 25% values are assumptions. The 49.5625% point is the development sample reference.

`outputs/tables/notebook_one_way_sensitivity.csv`

```csv
input,assumed_value,net_benefit_mu
margin,0.2,-15986.69371793626
margin,0.7,22551.571987223084
months,1.0,-19840.520288452193
months,12.0,107335.75653857365
hypothetical prevalence under prior shift,0.1,-22005.413124467334
hypothetical prevalence under prior shift,0.25,-11331.0076005333
hypothetical prevalence under prior shift,0.495625,3282.439134643413
```

`outputs/tables/notebook_capacity_sensitivity.csv`

```csv
capacity_pct,contacts,model_net_mu,revenue_net_mu,extra_contribution_mu,increment_after_ml_cost_mu,break_even_effectiveness
1.0,199,-373.7794652280154,704.7123420399612,421.50819273202364,-1078.4918072679764,0.10827088349311713
2.0,398,1136.4543427303233,2020.7125936709872,615.7417490593358,-884.2582509406642,0.08468896822729015
3.0,598,2201.522588153999,2966.948019393849,734.5745687601494,-765.4254312398506,0.07773433568898656
4.0,797,2987.5879132112314,3652.331778663527,835.2561345477037,-664.7438654522963,0.07524082255315741
5.0,996,3591.514483157045,4116.258836019937,975.2556471371084,-524.7443528628916,0.0744621837773313
6.000000000000001,1196,4063.6810173935446,4499.055629510334,1064.6253878832108,-435.3746121167892,0.0744994831851987
6.999999999999999,1395,4416.107807086519,4715.88006041987,1200.2277466666487,-299.7722533333513,0.07502357965762442
8.0,1594,4670.019486857247,4889.742452230745,1280.2770346265015,-219.72296537349848,0.075838085790255
9.0,1794,4835.417624529218,4929.313984326993,1406.1036402022235,-93.89635979777654,0.07685674162348455
10.0,1993,4919.594984743853,4945.151381307536,1474.4436034363196,-25.556396563680437,0.07800865382391983
11.0,2192,4943.267440449301,4855.29484239731,1587.9725980519906,87.97259805199064,0.07921885120758566
12.0,2392,4916.663120154251,4784.469919338302,1632.1932008159517,132.19320081595174,0.08045892869883906
13.0,2591,4842.688508442934,4609.540402302315,1733.1481061406173,233.1481061406173,0.08171168627267326
14.000000000000002,2790,4727.612157796044,4387.542744044262,1840.0694137517849,340.06941375178485,0.08296823180999655
15.000000000000002,2990,4571.9810497519575,4095.39761214397,1976.5834376079847,476.5834376079847,0.08423562500124089
16.0,3189,4378.80823488547,3885.4489590372796,1993.3592758481886,493.35927584818864,0.08550150308607153
17.0,3388,4153.626517191988,3557.0791039839314,2096.5474132080562,596.5474132080562,0.08675908202185446
18.000000000000004,3588,3894.1207946768554,3198.8664633956396,2195.2543312812127,695.2543312812127,0.08802181997639803
19.0,3787,3604.427890480678,2825.541334832269,2278.886555648408,778.8865556484079,0.08927682144699843
20.0,3986,3282.4391346434277,2441.5876537290533,2340.851480914369,840.851480914369,0.09053627731473143
21.000000000000004,4186,2930.70867149852,2037.8608510968697,2392.8478204016483,892.8478204016483,0.09179824653529237
22.0,4385,2556.4883524606266,1615.465464409077,2441.0228880515515,941.0228880515515,0.0930438508287258
23.0,4584,2160.7869187629403,1188.6858138814787,2472.1011048814603,972.1011048814603,0.09427587719994011
24.000000000000004,4784,1739.5246784313276,810.5612666855886,2428.9634117457344,928.9634117457344,0.09550829883170892
25.0,4983,1298.8649142123177,377.6843019122971,2421.1806123000174,921.1806123000174,0.0967266397780828
26.0,5182,837.5162316349888,-85.65279049047967,2423.1690221254694,923.1690221254694,0.097937737101816
27.0,5382,354.63907512580045,-534.0208871164141,2388.659962242213,888.6599622422132,0.09914603732984305
28.000000000000004,5581,-144.90108172149485,-1034.8033709086449,2389.902289187146,889.9022891871459,0.10034156980775666
29.000000000000004,5780,-661.9673761058875,-1556.6001744791574,2394.6327983732717,894.6327983732717,0.10152886248171143
30.0,5980,-1197.5538807629127,-2115.1265727054124,2417.5726919424965,917.5726919424965,0.10271170187794755
31.0,6179,-1745.9768002104902,-2715.0508639802865,2469.0740637697954,969.0740637697954,0.10387934299155929
32.0,6378,-2310.7802114780206,-3307.5537019655385,2496.7734904875197,996.7734904875197,0.10504149477659251
33.0,6578,-2892.8265134766843,-3886.7107470436167,2493.884233566934,993.8842335669342,0.10620070682718367
34.0,6777,-3487.7288406235602,-4465.3758779879645,2477.647037364403,977.6470373644029,0.10735012731041324
35.0,6976,-4097.501137785781,-5112.108348424845,2514.6072106390598,1014.6072106390598,0.10849495948841646
36.00000000000001,7176,-4723.779724312255,-5750.215387850287,2526.435663538026,1026.435663538026,0.10963874978062745
37.0,7375,-5359.870497564014,-6404.915800158218,2545.0453025942093,1045.0453025942093,0.1107703336676772
38.0,7574,-6008.859678675493,-7077.140089809807,2568.280411134315,1068.2804111343148,0.11189657879831033
39.0,7774,-6672.886773703161,-7738.028217655919,2565.1414439527625,1065.1414439527625,0.11302150849825604
40.0,7973,-7346.921118119062,-8460.095298038039,2613.1741799189763,1113.1741799189763,0.1141384611758813
41.0,8172,-8033.556180765125,-9116.302321562514,2582.7461407973865,1082.7461407973865,0.1152524938053234
42.00000000000001,8372,-8736.018676399784,-9834.556908334438,2598.538231934653,1098.5382319346531,0.11636940064011113
43.0,8571,-9447.143328987688,-10512.10487776882,2564.961548781134,1064.9615487811338,0.11747857239749969
44.0,8770,-10169.41769720862,-11232.613286475767,2563.1955892671467,1063.1955892671467,0.11858426440153191
45.0,8970,-10905.457166721491,-11978.729667521278,2573.2725007997874,1073.2725007997874,0.11969043456682434
46.0,9169,-11648.231592832686,-12746.537299826094,2598.305706993406,1098.3057069934061,0.12078750733507591
47.0,9368,-12402.062851242139,-13519.77988450654,2617.7170332644037,1117.7170332644037,0.12188318559673945
48.00000000000001,9568,-13169.611071603147,-14248.494539475578,2578.8834678724306,1078.8834678724306,0.12298105205696755
49.0,9767,-13943.815695884143,-14970.26283809307,2526.447142208925,1026.447142208925,0.12407211278375402
50.0,9967,-14733.745658942535,-15719.21649885553,2485.470839912996,985.4708399129959,0.12517072117444972
```

**Prompt 09D joint frontier.** Fix matching 20% queues, k=3,986, m=.45, H=3, c=7, and shared cost B=29,902 MU. Joint axes are s (0–20%, 401 evenly spaced points) and incremental ML implementation cost M (0–5,000 MU, 351 points). Let A_ML=(central_ml_net_mu + B + 1500)/0.10 and A_R=(central_revenue_only_net_mu + B)/0.10, using the frontier table values below. The separate scenario and frontier ledgers differ by about 1e−11 MU at central settings because of floating-point calculation order. Both saved values are retained. Grid cells use net_ML=s A_ML−B−M and net_R=s A_R−B. Plot neither when both ≤0, ML if strictly highest and positive, revenue-only otherwise (including positive ties). Overlay ML campaign break-even M=s A_ML−B and incremental break-even M=s(A_ML−A_R), plus central point (10%,1,500). Revenue-only crosses zero at s=B/A_R. ML can beat revenue-only at ~6.41% effectiveness while the ML campaign itself needs ~9.05% to break even at cost 1,500 MU. The gap is central to the decision. Neither campaign’s returns are verified out of sample.

`outputs/tables/notebook_joint_profitability_frontier.csv`

```csv
measure,value
matched_contacts,3986.0
shared_campaign_cost_mu,29902.0
ml_campaign_break_even_effectiveness_pct,9.053627731473144
revenue_campaign_break_even_effectiveness_pct,9.245109206848442
incremental_ml_break_even_effectiveness_pct,6.407924689925551
incremental_ml_cost_ceiling_at_central_effectiveness_mu,2340.851480914373
central_ml_net_mu,3282.4391346434204
central_revenue_only_net_mu,2441.587653729046
central_net_advantage_mu,840.851480914373
```

## 10. Final retention playbook and experiments

Rank consented contactable customers by frozen risk × monthly billing. Apply eligibility, budget, cooldown, opt-outs, dispute and vulnerability suppression. Investigate historical usage decline, dropped calls, plan fit or old equipment with an agent. Use service repair and plan review for service friction; personalize price outreach after verifying a price issue, a comparable tariff, eligibility, cancellation and renewal terms. Log actual price credits and contact outcomes. Risk, willingness to accept and causal responsiveness are distinct.

**A — Targeting.** Randomize eligible accounts or linked households before ranking, 1:1:1 to frozen AI targeting, revenue-only targeting and BAU. Block by cohort and predefined billing/risk bands. Apply equal contact fractions, offer menu, authorization and outreach conditions in active arms. BAU retains service entitlements. Primary ITT endpoint is 12-month realized contribution net of credits, service, outreach and implementation per randomized eligible account, AI minus revenue-only. Gate on absolute value versus BAU too.

**B — Offers.** On a separate cohort under one locked targeting policy and capacity, randomize selected accounts before outreach, 1:1:1 to standard service, competitive one-month credit or six-month package. Match neutral outreach, agent, timing, eligibility and base service. Compare both offers with standard service on 12-month ITT net contribution per randomized account with Holm adjustment. Head-to-head is secondary unless predeclared. Record acceptance and actual charges without restricting ITT to accepters. Three-month remains a modeled alternative.

Both trials track days 31–60 churn, earlier exits, 3/6/12-month service, post-credit churn, complaints, opt-outs and supported fairness outcomes. Analyze at the randomization unit with clustering when linked. Finance and Analytics lock power, economic hurdle, multiplicity and safeguards before enrollment. Proceed only when the lower confidence bound clears the economic hurdle, absolute value is credible and CX limits pass. Pause for consent or safety failures. Use the lower-cost credible policy or standard care otherwise. Unobserved economics need measurement; no outcomes or uplift scores exist. The 12-month primary trial horizon may truncate the 12 incremental-month scenario after an assumed pre-exit month. Measure only observed contribution within the trial horizon unless longer follow-up is predeclared.

## 11. Visualization inventory and recreation

All filenames are under `outputs/figures/`, in PNG and SVG. Use the exact saved tables linked in each evidence section.

- **EDA** `notebook_eda_{tenure,monthly_revenue,recurring_charge,usage,usage_change,revenue_change,call_quality,customer_care,equipment_age,billing_missingness}`. Horizontal churn % with Wilson intervals at group and n, reference 49.5625%. Tenure is months, equipment days, billing MU, usage minutes, care mean calls.
- **Models** `notebook_models_comparison`, `notebook_phase7_tuned_vs_fixed` show AUC/Brier by candidate and fold. `notebook_phase7_calibration`, `notebook_phase9_final_validation` show observed vs predicted churn, with the latter also ROC (FPR/TPR) and PR (recall/precision). Use exact metric intervals and confusion counts for external recreation.
- **Targeting** `notebook_phase9_exposure_and_segments` shows risk/value cells and cumulative revenue/exposure vs share of customers. Use §8 matrix and top-decile shares. `notebook_phase10_final_targeting` plots contact capacity vs captured churn %, captured billing % or pp gain over revenue-only. Development equivalents are `notebook_revenue_capture` and `notebook_phase8_revenue_stability`.
- **Finance** `notebook_phase11_financial_scenarios` shows net MU by scenario/policy. `notebook_phase11_sensitivity_and_break_even` plots the 20% effectiveness/cost contour (60 × 55 points), capacity vs break-even/economics, and extra ML cost vs net advantage. `notebook_final_joint_profitability_frontier` uses effectiveness vs extra ML cost. Use §9 equations and exact inputs. The new package figure and exact grid are in §14.
- **Explanations** `notebook_final_lightgbm_shap_importance` plots mean absolute log-odds by feature. `notebook_final_lightgbm_equipment_tenure` plots median contribution by device-age band and tenure. Models for earlier `notebook_phase8_shap_*` and `notebook_phase8_segment_errors` are development CatBoost. Use §7 FPR/FNR and subgroup sample sizes.
- Exact ROC/PR, reliability bins, full concentration and SHAP beeswarm/dependence coordinates are absent from saved aggregate tables. Use the exact summary metrics and tables without simulating point-level inputs.

## 12. Prompt 10B.1 controlled development evidence

Five strictly excluded 20,000-position blocks cover all 80,000 development rows. The full configuration had within-block ROC-AUC 0.64585–0.71289 and coverage gains 1.622–3.004 pp versus revenue-only. Removing the combined timing groups weakened both metrics in every block. Source position was used for grouping only; chronology is unknown.

`increment_pp` is historical churn-associated monthly billing coverage minus revenue-only at matched 20% eligible reach. All values below are development diagnostics. Whole-block evaluation is stricter than shuffled validation. Unknown extraction dates and group linkage remain material.

`outputs/tables/notebook_prompt10b1_source_blocks.csv`

```csv
block,variant,rows,eligible,contacts,prevalence,roc_auc,average_precision,brier,coverage_pct,revenue_only_pct,increment_pp
1,Reference,16050,16009,3201,0.506417445482866,0.6714082972117914,0.6720738269319628,0.22771367932872094,42.059706961104546,39.51726913676453,2.5424378243400128
1,Combined timing removal,16050,16009,3201,0.506417445482866,0.5695525685224243,0.5665204596140524,0.24825759152094734,39.62315990689456,39.51726913676453,0.10589077013002424
2,Reference,15956,15919,3183,0.49793181248433194,0.6516208715219216,0.655142035092146,0.23192061945593376,43.972138601117756,41.42433598626113,2.5478026148566286
2,Combined timing removal,15956,15919,3183,0.49793181248433194,0.5666554224253797,0.5575979373176941,0.24698443210920343,42.02736523134376,41.42433598626113,0.6030292450826309
3,Reference,15877,15848,3169,0.5381369276311646,0.6458536675058264,0.6803756930854262,0.2318607635569341,44.035528924764414,42.41382765663034,1.6217012681340748
3,Combined timing removal,15877,15848,3169,0.5381369276311646,0.5727696908209822,0.5992430037156564,0.2450825859131364,42.91145556138677,42.41382765663034,0.4976279047564276
4,Reference,16029,16017,3203,0.5213675213675214,0.6922231841757105,0.7072478720048516,0.22181733101733392,45.14259096894302,43.10706736815005,2.0355236007929705
4,Combined timing removal,16029,16017,3203,0.5213675213675214,0.613743537696009,0.6105146433313594,0.24356112185926643,43.5844111713933,43.10706736815005,0.4773438032432509
5,Reference,16088,15899,3179,0.41496767777225263,0.712885698865617,0.6199182767002624,0.21240183626315826,47.55489504071277,44.55113449329892,3.0037605474138545
5,Combined timing removal,16088,15899,3179,0.41496767777225263,0.6543836689620506,0.567375910858236,0.22711936669045507,46.459156244832364,44.55113449329892,1.9080217515334468
```

### Learning curve

Mean 25%-fit OOF AUC 0.669350 to 0.687949 at 100%. Paired 100% minus 25% AUC +0.018599 (95% CI +0.017152 to +0.019945) and coverage +0.618494 (95% CI +0.447608 to +0.794661) pp. Paired 100% minus 75% AUC +0.003298 (95% CI +0.002485 to +0.004068) and coverage +0.058714 (95% CI -0.053263 to +0.201665) pp. Subset seeds were 1420 and 1421. Training metrics are fold means, and validation metrics pool the fixed out-of-fold scores within each seed. Distinct seed predictions were never averaged into one model. Ranking and Brier improved at each measured size, with diminishing AUC gains. Coverage gains flattened near full size; the 75%→100% coverage interval includes zero. These comparisons do not establish an accuracy ceiling.

Chart `outputs/figures/notebook_prompt10b1_learning_curve.png` (also SVG). X is percent of available fitting rows. Panels show training and OOF AUC, OOF Brier, and 20% coverage gain in pp. The lines average seed-level metrics below full size, with seed-specific points shown for validation; exact plotted metrics follow.

`outputs/tables/notebook_prompt10b1_learning_curve.csv`

```csv
training_fraction,subset_seed,train_auc,roc_auc,auc_gap,average_precision,brier,coverage_pct,increment_pp
0.25,1420,0.8551758028150392,0.6690031749305806,0.18617262788445865,0.6580107068180445,0.22760704281890695,44.27434890508065,2.1109996681191987
0.25,1421,0.8605300304608606,0.6696965986458339,0.19083343181502677,0.6573966925873896,0.22754279064202337,44.206886500806085,2.043537263844634
0.5,1420,0.8036193550685732,0.6797175468121779,0.1239018082563953,0.6684602221740199,0.2247355671989882,44.7235650411917,2.5602158042302463
0.5,1421,0.8034566211707337,0.6794910725977458,0.12396554857298792,0.669031267413352,0.22484353477243463,44.57265096005748,2.4093017230960285
0.75,1420,0.7761973609566555,0.6844462494784758,0.09175111147817971,0.6740854498103511,0.22345453174094967,44.744660645161446,2.581311408199994
0.75,1421,0.7747368255424592,0.6848558220863785,0.08988100345608063,0.6738281704163462,0.22337458592747267,44.85613447469104,2.6927852377295878
1.0,full,0.7595268209551902,0.6879493086189412,0.07157751233624898,0.6774986103281535,0.2224938818105044,44.859111875958305,2.695762638996854
```

`outputs/tables/notebook_prompt10b1_paired_intervals.csv`

```csv
comparison,metric,delta,lower95,upper95
50% minus 25%,roc_auc,0.010254422916754546,0.00908592756957229,0.011333447386035995
50% minus 25%,average_precision,0.011042045090968955,0.009667277884880438,0.012388131286750719
50% minus 25%,brier,-0.0027853657447537428,-0.003058388964918058,-0.002500960784961601
50% minus 25%,coverage_pct,0.40749029768122114,0.271380382146594,0.5304884623494126
75% minus 50%,roc_auc,0.005046726077465313,0.004192523963361591,0.005868177239553297
75% minus 50%,average_precision,0.0052110653196627554,0.004216218762130611,0.006154994655557836
75% minus 50%,brier,-0.0013749921515002483,-0.001582073829580951,-0.0011546259832300608
75% minus 50%,coverage_pct,0.15228955930165355,0.01832817451056244,0.26825940390139963
100% minus 75%,roc_auc,0.0032982728365140157,0.0024851993481323415,0.004068347938237189
100% minus 75%,average_precision,0.003541800214804769,0.0025574594435605904,0.004572475608544247
100% minus 75%,brier,-0.0009206770237067813,-0.001132691465627511,-0.0007080249500750765
100% minus 75%,coverage_pct,0.058714316032062897,-0.053263446497285025,0.20166454363833922
100% minus 25%,roc_auc,0.018599421830733875,0.01715180107391452,0.019944519328193654
100% minus 25%,average_precision,0.01979491062543648,0.01800959245494673,0.021595492996962118
100% minus 25%,brier,-0.005081034919960772,-0.005424640265188498,-0.004681246118459878
100% minus 25%,coverage_pct,0.6184941730149376,0.44760822896928276,0.7946605950101169
```

### Fixed challengers

Reference at full fit size had AP 0.677499, Brier 0.222494, ECE 0.003613, and coverage 44.859112%. Native missingness passed numeric NaNs directly to LightGBM without the reference imputer and its indicators. Stronger regularization used depth 6, 20 leaves, minimum child samples 160, L1 0.4 and L2 1.0. Both held the same folds and fit/calibration/evaluation memberships. No new tuning was allowed.

- **Native missing.** OOF AUC 0.688548, AP 0.678903, Brier 0.222299, ECE 0.003514 and coverage 44.841635%. Versus reference, AUC +0.000599 (95% CI -0.000083 to +0.001207), coverage -0.017477 (95% CI -0.146206 to +0.108464) pp, and Brier -0.000195 (95% CI -0.000367 to -0.000023). Positive AUC deltas in 3/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.48/1.05s per fold.
- **Stronger regularization.** OOF AUC 0.685852, AP 0.674431, Brier 0.223149, ECE 0.002370 and coverage 44.845333%. Versus reference, AUC -0.002097 (95% CI -0.002721 to -0.001424), coverage -0.013779 (95% CI -0.138246 to +0.109936) pp, and Brier +0.000656 (95% CI +0.000475 to +0.000826). Positive AUC deltas in 0/3 folds and coverage deltas in 1/3. Predictive screen missed, business screen missed, Brier guard met. Mean fit/evaluation time 5.13/0.96s per fold.

All intervals are paired 95% percentile intervals over 500 fixed-score, fold-stratified development resamples. Compare candidates against +0.002 AUC and +0.5 pp coverage with paired/fold support, and a Brier upper-delta guard below +0.001. Retain the frozen model on this evidence. No new holdout estimates, verified cash-flow improvements or intervention effects were produced.

Source tables `outputs/tables/notebook_prompt10b1_native_missing*.csv` and `outputs/tables/notebook_prompt10b1_stronger_regularization*.csv` retain all pooled, fold, timing and interval metrics. Runtime at two CPU threads was source cohorts 75.9s, learning curve 172.5s, native missing 36.8s, stronger regularization 34.1s; minimum sampled RAM before fitting, including the verification replay, was 2.194 GiB. Checkpoints and exact protocol are under `outputs/prompt10b1/`.

## 13. Final predictive decision and Prompt 10B.3

Retain frozen sigmoid LightGBM. Protected historical AUC 0.6876528118337484 and primary 20% holdout coverage gain 2.7124320944584057 pp remain the decision evidence. Prompt 09D and the five strict source blocks support robustness to observed source-cohort exclusion subject to input timing. Prompt 10B.1's full-size learning improvement continued, while 75% to full 20% coverage gain was +0.058714 pp (interval crossed zero). Native missingness and stronger regularization missed the commercial screen.

Prompt 10B.3 used the frozen 281-tree LightGBM and prior per-fold CatBoost (433/472/498 trees) with disjoint sigmoid calibration, then an equal-weight blend. The behavioral candidate added only `avg3mou/avg3qty` and `avg6mou/avg6qty` for same-window minutes per reported call. On matched development folds, neither candidate cleared +0.002 AUC or +0.5 pp primary coverage over LightGBM. The blend improved AUC 3/3 folds over both components and took 48.55 s mean component fit vs 5.98 s for LightGBM. Behavioral AUC improved 2/3 folds, with mean fit 6.36 s. Both improved 20% coverage over LightGBM in only one fold. Component correlation 0.9704088192453512, shared classification errors 26,309, LightGBM-only 3,051, CatBoost-only 3,064. Component 20% queue overlap 94.20880913539968%, blend versus LightGBM 97.2079307315849%. Intervals use 500 paired, fold-stratified resamples of fixed development scores. No new test-set selection or causal evidence.

`outputs/tables/notebook_prompt10b3_ensemble_metrics.csv`

```csv
model,train_auc,auc_gap,roc_auc,average_precision,accuracy,precision,recall,f1,brier,log_loss,ece10
LightGBM,0.7595268209551902,0.07157751233624898,0.6879493086189412,0.6774986103281535,0.633,0.6293428528332244,0.6313745271122321,0.6303570529284384,0.2224938818105044,0.6348805054833188,0.0036132094431972086
CatBoost,0.7723687139735901,0.08432309173063712,0.688045622242953,0.6784831107216595,0.6328375,0.6296782334384858,0.629281210592686,0.6294796594134342,0.2225029329086869,0.634849145013213,0.0015432842549788913
50:50 blend,0.7683254528054401,0.07892817145108644,0.6893972813543536,0.6796827502695922,0.6336625,0.6301169958485344,0.6316267339218159,0.6308709616474589,0.22208800029077355,0.6339215189495723,0.0035024565993483094
```

`outputs/tables/notebook_prompt10b3_ensemble_targeting.csv`

```csv
model,capacity,eligible,contacts,coverage_pct,revenue_only_pct,increment_pp
LightGBM,0.05,79692,3984,18.290961710865727,17.410236664256256,0.88072504660947
CatBoost,0.05,79692,3984,18.34849683602099,17.410236664256256,0.9382601717647319
50:50 blend,0.05,79692,3984,18.342042123065493,17.410236664256256,0.9318054588092366
LightGBM,0.1,79692,7969,28.892621871357544,27.24396569722344,1.6486561741341035
CatBoost,0.1,79692,7969,28.842764718223066,27.24396569722344,1.5987990209996248
50:50 blend,0.1,79692,7969,28.822606627420967,27.24396569722344,1.5786409301975262
LightGBM,0.2,79692,15938,44.859111875958284,42.16334923696146,2.6957626389968254
CatBoost,0.2,79692,15938,44.703954424751146,42.16334923696146,2.540605187789687
50:50 blend,0.2,79692,15938,44.89854520851446,42.16334923696146,2.7351959715530043
LightGBM,0.3,79692,23907,57.009173638803254,54.15774679157862,2.851426847224637
CatBoost,0.3,79692,23907,56.89444832668382,54.15774679157862,2.7367015351052046
50:50 blend,0.3,79692,23907,56.95810829636665,54.15774679157862,2.800361504788036
```

`outputs/tables/notebook_prompt10b3_ensemble_intervals.csv`

```csv
model,comparator,metric,delta,lower95,upper95
50:50 blend,LightGBM,roc_auc,0.0014479727354126393,0.0009621975761683638,0.0019313580144138974
50:50 blend,LightGBM,brier,-0.0004058815197308385,-0.0005338023732591887,-0.0002704720977735456
50:50 blend,LightGBM,coverage_pp_20,0.03943333255617176,-0.07954978128705932,0.13889478036137762
50:50 blend,CatBoost,roc_auc,0.0013516591114007825,0.0008532427379594587,0.0018708030473367579
50:50 blend,CatBoost,brier,-0.00041493261791333835,-0.0005518989252271588,-0.00028761970713937074
50:50 blend,CatBoost,coverage_pp_20,0.1945907837633314,0.0820939687990169,0.30371023889987414
```

`outputs/tables/notebook_prompt10b3_behavior_metrics.csv`

```csv
model,train_auc,auc_gap,roc_auc,average_precision,accuracy,precision,recall,f1,brier,log_loss,ece10
LightGBM,0.7595268209551902,0.07157751233624898,0.6879493086189412,0.6774986103281535,0.633,0.6293428528332244,0.6313745271122321,0.6303570529284384,0.2224938818105044,0.6348805054833188,0.0036132094431972086
LightGBM + historical call intensity,0.760569377099383,0.07181164096020975,0.6887577361391732,0.6779864909430121,0.634125,0.6299579326923077,0.6345018915510718,0.6322217475435378,0.22227326865578811,0.6343872939117149,0.004004377815856309
```

`outputs/tables/notebook_prompt10b3_behavior_targeting.csv`

```csv
model,capacity,eligible,contacts,coverage_pct,revenue_only_pct,increment_pp
LightGBM,0.05,79692,3984,18.290961710865727,17.410236664256256,0.88072504660947
LightGBM + historical call intensity,0.05,79692,3984,18.367111073029445,17.410236664256256,0.9568744087731886
LightGBM,0.1,79692,7969,28.892621871357544,27.24396569722344,1.6486561741341035
LightGBM + historical call intensity,0.1,79692,7969,28.951453575776473,27.24396569722344,1.7074878785530316
LightGBM,0.2,79692,15938,44.859111875958284,42.16334923696146,2.6957626389968254
LightGBM + historical call intensity,0.2,79692,15938,44.87930238848602,42.16334923696146,2.715953151524559
LightGBM,0.3,79692,23907,57.009173638803254,54.15774679157862,2.851426847224637
LightGBM + historical call intensity,0.3,79692,23907,57.07643100735217,54.15774679157862,2.9186842157735526
```

`outputs/tables/notebook_prompt10b3_behavior_intervals.csv`

```csv
model,comparator,metric,delta,lower95,upper95
LightGBM + historical call intensity,LightGBM,roc_auc,0.0008084275202320246,0.00012950483023956857,0.0015972337323517324
LightGBM + historical call intensity,LightGBM,brier,-0.00022061315471627596,-0.00041382458138139244,-4.3176746126166786e-05
LightGBM + historical call intensity,LightGBM,coverage_pp_20,0.020190512527719306,-0.09724542542014306,0.1466414635625248
```


## 14. Pricing and package scenarios

Matched historical queues contain 3,986 contacts each (20% of 19,934 eligible). Let A = Σ w p R, W = Σ w (1−p)R and n be contacts. A is probability-weighted monthly billing at risk, W is the would-stay billing proxy, with frozen sample risk p, billing R in MU and expected tie weights w. BAU includes existing service and has zero **incremental** value in the comparison. Billing at risk is a prioritization measure. Realized loss, lifetime value and operating risk remain unknown.

Set a_c and a_s to hypothetical acceptance among otherwise-churners and stayers; e is the hypothetical incremental save probability among accepting otherwise-churners, H incremental retained months, d discount fraction, D package months, F assumed pre-exit credited months (1), m contribution margin, c contact cost and K total fixed cost. Gross incremental revenue = A a_c e H. Net = m A a_c e H − d[W a_s D + A a_c F + A a_c e min(H,D−F)] − nc − K. Credits on existing stayer billing, pre-exit billing and incremental billing enter once. Control billings and full package face value supply no incremental profit. Assume stayers are billed over D; p predicts historical days 31–60 churn. Fixed MU = 2,000 common + 1,500 for AI + fulfilment of 0/500/1,000 by package.

Break-even e = [d(W a_s D + A a_c F)+nc+K] / [A a_c(mH−d min(H,D−F))]. The maximum discount divides pre-discount contribution minus operating costs by all expected credited billing. The payback duration accounts for discounted months remaining, then full contribution. Hold other assumptions fixed. Negative discount ceilings and thresholds above 100% are infeasible within the scenario. No competitor tariff, price response or actual retained duration was observed. Existing FCC market context, Verbeke et al. for economic model assessment and Ascarza for separating churn risk from treatment response remain the cited evidence. Company A's market and comparative tariffs remain unknown.

**Central results versus BAU.** Competitive price credit (AI -23,760.13 MU, revenue-only -24,227.83 MU, AI break-even 40.83%). Three-month package (AI -18,799.57 MU, revenue-only -24,717.61 MU, AI break-even 34.20%). Six-month package (AI -37,465.40 MU, revenue-only -58,491.80 MU, AI break-even 42.79%). Every central offer loses value versus BAU on both queues, so BAU leads under these inputs. The more targeted queue limits losses in these cases, particularly for the longer package. The three assumption sets are separate from the earlier generic finance scenario. The saved chart `outputs/figures/notebook_package_profitability.png` (also SVG) uses x conditional save probability in %, y net MU vs BAU, facets by offer, lines by policy, dots at central assumptions, and a zero line.

`outputs/tables/notebook_package_queue_moments.csv`

```csv
targeting,eligible,contacts,expected_churn_contacts,monthly_billing_mu,probability_weighted_billing_mu,would_stay_billing_mu,common_fixed_mu,ml_fixed_mu
Revenue-only,19934,3986,1932.6405005214142,491306.88583364,239582.1307683633,251724.75506527667,2000,0
Frozen risk × revenue,19934,3986,2339.6418616280994,461988.81333353004,256921.77136772897,205067.04196580104,2000,1500
```

`outputs/tables/notebook_package_scenarios.csv`

```csv
scenario,targeting,package,term,discount,margin,accepted_churn,accepted_stay,effectiveness,retained_months,pre_exit_months,expected_acceptances,expected_saved,incremental_revenue_gross_mu,contribution_before_discount_mu,would_stay_discount_mu,pre_exit_discount_mu,incremental_month_discount_mu,total_discount_mu,contact_cost_mu,fixed_cost_mu,net_vs_bau_mu,break_even_effectiveness,break_even_max_discount,break_even_retained_months,delta_vs_revenue_same_offer_mu
Downside,Revenue-only,Competitive price credit,1,0.08,0.3,0.2,0.35,0.04,1,1,1105.2039249217878,15.461124004171314,1916.6570461469064,574.9971138440719,7048.293141827747,3833.3140922938132,0.0,10881.60723412156,31888,2000,-44194.61012027749,3.1144230923052745,-0.24491237126586246,77.86057730763187,0.0
Downside,Revenue-only,Three-month package,3,0.1,0.3,0.23,0.38,0.06,2,1,1224.783924921788,26.670438907195514,6612.466809206827,1983.740042762048,28696.62207744154,5510.3890076723565,661.2466809206827,34868.25776603458,31888,2500,-67272.51772327253,3.1120766151720893,-0.09293340715406542,69.82392478160199,0.0
Downside,Revenue-only,Six-month package,6,0.15,0.3,0.23,0.41,0.08,3,1,1286.3847099061454,35.560585209594024,13224.933618413655,3967.4800855240965,92886.43461908707,8265.583511508534,1983.7400427620478,103135.75817335765,31888,3000,-134056.27808783355,5.4862034419058725,-0.04497061028412072,105.36631453573509,0.0
Downside,Frozen risk × revenue,Competitive price credit,1,0.08,0.3,0.2,0.35,0.04,1,1,1044.153720755785,18.717134893024795,2055.374170941832,616.6122512825496,5741.8771750424285,4110.748341883664,0.0,9852.625516926091,31888,3500,-44624.013265643545,2.934786029491038,-0.2823319545758254,73.36965073727595,-429.4031453660573
Downside,Frozen risk × revenue,Three-month package,3,0.1,0.3,0.23,0.38,0.06,2,1,1163.7337207557853,32.28705769046777,7091.04088974932,2127.312266924796,23377.64278410132,5909.2007414577665,709.104088974932,29995.94761453402,31888,4000,-63756.63534760922,2.7573459752477802,-0.11255082908838343,61.941021672172894,3515.8823756633064
Downside,Frozen risk × revenue,Six-month package,6,0.15,0.3,0.23,0.41,0.08,3,1,1213.1244649069422,43.04941025395703,14182.08177949864,4254.624533849592,75669.73848538057,8863.80111218665,2127.3122669247955,86660.85186449201,31888,4500,-118794.22733064242,4.547392180363599,-0.05561918924428997,87.76360338181748,15262.05075719113
Central,Revenue-only,Competitive price credit,1,0.08,0.45,0.3,0.3,0.18,3,1,1195.8,104.36258702815637,38812.305184474855,17465.537333013686,6041.39412156664,5749.971138440719,0.0,11791.365260007358,27902,2000,-24227.827926993672,0.4296922335515896,-0.08437674445836683,7.161537225859827,0.0
Central,Revenue-only,Three-month package,3,0.1,0.45,0.35,0.36,0.24,5,1,1415.6335949947857,162.34180204379876,100624.49492271259,45281.022715220664,27186.27354704988,8385.374576892715,4024.9797969085034,39596.6279208511,27902,2500,-24717.605205630432,0.3837904566149797,0.03757648945501633,7.7293558894510035,0.0
Central,Revenue-only,Six-month package,6,0.15,0.45,0.4,0.42,0.3,8,1,1635.4671899895718,231.9168600625697,229998.84553762877,103499.48049193295,95151.95741467457,14374.927846101797,21562.391769152695,131089.27702992907,27902,3000,-58491.796537996124,0.5141586824102069,0.08307027333214849,12.521127739771034,0.0
Central,Frozen risk × revenue,Competitive price credit,1,0.08,0.45,0.3,0.3,0.18,3,1,1195.8,126.34066052791736,41621.32696157209,18729.597132707444,4921.609007179225,6166.1225128254955,0.0,11087.73152000472,27902,3500,-23760.134387297276,0.40834576522977656,-0.09143369205452884,6.805762753829608,467.69353969639633
Central,Frozen risk × revenue,Three-month package,3,0.1,0.45,0.35,0.36,0.24,5,1,1411.5635813837189,196.52991637676033,107907.14397444615,48558.21478850077,22147.24053230651,8992.261997870513,4316.285758977847,35455.788289154865,27902,4000,-18799.573500654093,0.34198238953699706,0.04697742059114093,6.935776838433741,5918.03170497634
Central,Frozen risk × revenue,Six-month package,6,0.15,0.45,0.4,0.42,0.3,8,1,1627.327162767438,280.7570233953719,246644.9005130198,110990.2052308589,77515.3418630728,15415.306282063737,23122.959423095603,116053.60756823214,27902,4500,-37465.402337373234,0.4279159326992234,0.10157573755471674,10.700447468094717,21026.39420062289
Upside,Revenue-only,Competitive price credit,1,0.08,0.6,0.45,0.25,0.3,5,1,1383.0281001042829,260.90646757039093,161717.93826864526,97030.76296118715,5034.495101305533,8624.95670766108,0.0,13659.451808966613,23916,2000,57455.31115222054,0.12235949899146009,0.41650141722088474,2.0393249831910016,0.0
Upside,Revenue-only,Three-month package,3,0.1,0.6,0.5,0.3,0.38,8,1,1582.3281001042828,367.20169509906873,364164.83876791224,218498.90326074735,22655.2279558749,11979.106538418166,9104.120969197806,43738.45546349087,23916,2500,148344.44779725646,0.1107913332603016,0.4391625200873446,2.568597074549945,0.0
Upside,Revenue-only,Six-month package,6,0.15,0.6,0.55,0.35,0.42,12,1,1781.628100104283,446.4399556204467,664121.6664899031,398472.99989394186,79293.29784556213,19765.525788389972,41507.60415561894,140566.42778957105,23916,3000,230990.5721043708,0.14822004193662983,0.396492611077268,5.043727263854215,0.0
Upside,Frozen risk × revenue,Competitive price credit,1,0.08,0.6,0.45,0.25,0.3,5,1,1464.4283723256199,315.85165131979346,173422.19567321707,104053.31740393024,4101.340839316021,9249.183769238243,0.0,13350.524608554264,23916,3500,63286.79279537598,0.11753548745678276,0.4592317959090559,1.9589247909463796,5831.481643155435
Upside,Frozen risk × revenue,Three-month package,3,0.1,0.6,0.5,0.3,0.38,8,1,1663.7283723256198,444.5319537093389,390521.09247894806,234312.65548736884,18456.033776922093,12846.088568386449,9763.027311973701,41065.14965728224,23916,4000,165331.5058300866,0.10021342130052562,0.5026078249072391,2.3551830613263935,16987.05803283013
Upside,Frozen risk × revenue,Six-month package,6,0.15,0.6,0.55,0.35,0.42,12,1,1863.0283723256198,540.457270036091,712187.1502313447,427312.29013880686,64596.118219227326,21196.04613783764,44511.696889459046,130303.861246524,23916,4500,268592.4288922829,0.1253065692056605,0.4591916382862919,4.276335298288413,37601.85678791208
```

`outputs/tables/notebook_package_sensitivity.csv`

```csv
targeting,package,effectiveness,net_vs_bau_mu
Revenue-only,Competitive price credit,0.0,-41693.365260007355
Revenue-only,Competitive price credit,0.05,-36841.827111948005
Revenue-only,Competitive price credit,0.1,-31990.288963888645
Revenue-only,Competitive price credit,0.15000000000000002,-27138.750815829288
Revenue-only,Competitive price credit,0.2,-22287.21266776993
Revenue-only,Competitive price credit,0.25,-17435.674519710577
Revenue-only,Competitive price credit,0.30000000000000004,-12584.136371651217
Revenue-only,Competitive price credit,0.35000000000000003,-7732.598223591853
Revenue-only,Competitive price credit,0.4,-2881.060075532503
Revenue-only,Competitive price credit,0.45,1970.478072526861
Revenue-only,Competitive price credit,0.5,6822.0162205862
Revenue-only,Competitive price credit,0.55,11673.554368645564
Revenue-only,Competitive price credit,0.6000000000000001,16525.092516704928
Revenue-only,Competitive price credit,0.65,21376.630664764292
Revenue-only,Competitive price credit,0.7000000000000001,26228.168812823656
Revenue-only,Competitive price credit,0.75,31079.706960883006
Revenue-only,Competitive price credit,0.8,35931.245108942356
Revenue-only,Competitive price credit,0.8500000000000001,40782.78325700172
Revenue-only,Competitive price credit,0.9,45634.321405061084
Revenue-only,Competitive price credit,0.9500000000000001,50485.859553120434
Revenue-only,Competitive price credit,1.0,55337.39770117977
Revenue-only,Three-month package,0.0,-65973.64812394259
Revenue-only,Three-month package,0.05,-57378.63918262756
Revenue-only,Three-month package,0.1,-48783.63024131252
Revenue-only,Three-month package,0.15000000000000002,-40188.621299997496
Revenue-only,Three-month package,0.2,-31593.61235868246
Revenue-only,Three-month package,0.25,-22998.603417367427
Revenue-only,Three-month package,0.30000000000000004,-14403.594476052393
Revenue-only,Three-month package,0.35000000000000003,-5808.585534737365
Revenue-only,Three-month package,0.4,2786.423406577669
Revenue-only,Three-month package,0.45,11381.432347892704
Revenue-only,Three-month package,0.5,19976.441289207738
Revenue-only,Three-month package,0.55,28571.450230522772
Revenue-only,Three-month package,0.6000000000000001,37166.45917183781
Revenue-only,Three-month package,0.65,45761.468113152834
Revenue-only,Three-month package,0.7000000000000001,54356.47705446786
Revenue-only,Three-month package,0.75,62951.48599578289
Revenue-only,Three-month package,0.8,71546.49493709794
Revenue-only,Three-month package,0.8500000000000001,80141.50387841299
Revenue-only,Three-month package,0.9,88736.512819728
Revenue-only,Three-month package,0.9500000000000001,97331.52176104306
Revenue-only,Three-month package,1.0,105926.53070235808
Revenue-only,Six-month package,0.0,-140428.88526077638
Revenue-only,Six-month package,0.05,-126772.70380697965
Revenue-only,Six-month package,0.1,-113116.52235318295
Revenue-only,Six-month package,0.15000000000000002,-99460.34089938624
Revenue-only,Six-month package,0.2,-85804.15944558951
Revenue-only,Six-month package,0.25,-72147.97799179282
Revenue-only,Six-month package,0.30000000000000004,-58491.79653799611
Revenue-only,Six-month package,0.35000000000000003,-44835.61508419941
Revenue-only,Six-month package,0.4,-31179.433630402666
Revenue-only,Six-month package,0.45,-17523.25217660598
Revenue-only,Six-month package,0.5,-3867.070722809265
Revenue-only,Six-month package,0.55,9789.110730987479
Revenue-only,Six-month package,0.6000000000000001,23445.292184784164
Revenue-only,Six-month package,0.65,37101.47363858085
Revenue-only,Six-month package,0.7000000000000001,50757.655092377565
Revenue-only,Six-month package,0.75,64413.83654617428
Revenue-only,Six-month package,0.8,78070.01799997105
Revenue-only,Six-month package,0.8500000000000001,91726.19945376774
Revenue-only,Six-month package,0.9,105382.38090756437
Revenue-only,Six-month package,0.9500000000000001,119038.56236136117
Revenue-only,Six-month package,1.0,132694.74381515782
Frozen risk × revenue,Competitive price credit,0.0,-42489.731520004716
Frozen risk × revenue,Competitive price credit,0.05,-37287.06564980821
Frozen risk × revenue,Competitive price credit,0.1,-32084.399779611696
Frozen risk × revenue,Competitive price credit,0.15000000000000002,-26881.733909415183
Frozen risk × revenue,Competitive price credit,0.2,-21679.068039218673
Frozen risk × revenue,Competitive price credit,0.25,-16476.402169022163
Frozen risk × revenue,Competitive price credit,0.30000000000000004,-11273.736298825646
Frozen risk × revenue,Competitive price credit,0.35000000000000003,-6071.070428629133
Frozen risk × revenue,Competitive price credit,0.4,-868.4045584326268
Frozen risk × revenue,Competitive price credit,0.45,4334.261311763883
Frozen risk × revenue,Competitive price credit,0.5,9536.92718196039
Frozen risk × revenue,Competitive price credit,0.55,14739.59305215691
Frozen risk × revenue,Competitive price credit,0.6000000000000001,19942.25892235343
Frozen risk × revenue,Competitive price credit,0.65,25144.924792549937
Frozen risk × revenue,Competitive price credit,0.7000000000000001,30347.590662746457
Frozen risk × revenue,Competitive price credit,0.75,35550.25653294295
Frozen risk × revenue,Competitive price credit,0.8,40752.92240313947
Frozen risk × revenue,Competitive price credit,0.8500000000000001,45955.58827333599
Frozen risk × revenue,Competitive price credit,0.9,51158.2541435325
Frozen risk × revenue,Competitive price credit,0.9500000000000001,56360.92001372903
Frozen risk × revenue,Competitive price credit,1.0,61563.58588392551
Frozen risk × revenue,Three-month package,0.0,-63041.50253017702
Frozen risk × revenue,Three-month package,0.05,-53824.43398235975
Frozen risk × revenue,Three-month package,0.1,-44607.36543454247
Frozen risk × revenue,Three-month package,0.15000000000000002,-35390.29688672519
Frozen risk × revenue,Three-month package,0.2,-26173.228338907917
Frozen risk × revenue,Three-month package,0.25,-16956.159791090642
Frozen risk × revenue,Three-month package,0.30000000000000004,-7739.091243273353
Frozen risk × revenue,Three-month package,0.35000000000000003,1477.977304543907
Frozen risk × revenue,Three-month package,0.4,10695.045852361196
Frozen risk × revenue,Three-month package,0.45,19912.11440017847
Frozen risk × revenue,Three-month package,0.5,29129.182947995745
Frozen risk × revenue,Three-month package,0.55,38346.25149581305
Frozen risk × revenue,Three-month package,0.6000000000000001,47563.320043630316
Frozen risk × revenue,Three-month package,0.65,56780.38859144758
Frozen risk × revenue,Three-month package,0.7000000000000001,65997.45713926485
Frozen risk × revenue,Three-month package,0.75,75214.52568708212
Frozen risk × revenue,Three-month package,0.8,84431.59423489941
Frozen risk × revenue,Three-month package,0.8500000000000001,93648.66278271668
Frozen risk × revenue,Three-month package,0.9,102865.73133053398
Frozen risk × revenue,Three-month package,0.9500000000000001,112082.79987835124
Frozen risk × revenue,Three-month package,1.0,121299.86842616851
Frozen risk × revenue,Six-month package,0.0,-125332.64814513654
Frozen risk × revenue,Six-month package,0.05,-110688.10717717597
Frozen risk × revenue,Six-month package,0.1,-96043.56620921544
Frozen risk × revenue,Six-month package,0.15000000000000002,-81399.02524125487
Frozen risk × revenue,Six-month package,0.2,-66754.48427329432
Frozen risk × revenue,Six-month package,0.25,-52109.94330533377
Frozen risk × revenue,Six-month package,0.30000000000000004,-37465.402337373205
Frozen risk × revenue,Six-month package,0.35000000000000003,-22820.861369412654
Frozen risk × revenue,Six-month package,0.4,-8176.320401452103
Frozen risk × revenue,Six-month package,0.45,6468.2205665084475
Frozen risk × revenue,Six-month package,0.5,21112.761534469
Frozen risk × revenue,Six-month package,0.55,35757.30250242955
Frozen risk × revenue,Six-month package,0.6000000000000001,50401.84347039013
Frozen risk × revenue,Six-month package,0.65,65046.38443835062
Frozen risk × revenue,Six-month package,0.7000000000000001,79690.92540631123
Frozen risk × revenue,Six-month package,0.75,94335.46637427172
Frozen risk × revenue,Six-month package,0.8,108980.00734223233
Frozen risk × revenue,Six-month package,0.8500000000000001,123624.54831019288
Frozen risk × revenue,Six-month package,0.9,138269.08927815343
Frozen risk × revenue,Six-month package,0.9500000000000001,152913.63024611404
Frozen risk × revenue,Six-month package,1.0,167558.17121407454
```


## 15. Reproducibility and pending work

**PASS, final local verification.** A fresh Python 3.10.11 kernel reconstructed the split/folds and matched 15 historical tables in 82.65s. The frozen model, policy and receipt hashes match. Prompt 09D came from the restored Colab source and matched saved aggregates. 10B.1 and 10B.3 checkpoints were hash-checked. No predictive searches ran. The local archive `submission/Company_A_reproducible_analysis.zip` includes the primary notebook, supporting scripts, dependency lock, aggregates and sealed model/policy/receipt. Ten tests passed from clean extraction. The additional extracted-archive replays stopped at 0.925 GiB and 0.930 GiB under the 1 GiB guard. The retry reached the historical finance sensitivities. The workspace replay passed. The verifier uses the original CSVs separately.

**Colab.** `notebooks/Final_Analysis_Colab.ipynb` reads the sealed analytical ZIP for saved evidence or an optional frozen integrity replay with the authorized CSVs. Replay isolates binary wheels from the notebook kernel and checks the approved tables. The older Colab source remains in the historical provenance backup for Prompt 09D. Hosted Colab execution and GPU acceleration are unverified.

**Operational limitations.** Observation cutoffs, related accounts, representative prevalence, currency, operating costs, causal offer response, retained duration and future-period transfer remain uncertain. AUC and coverage are historical. Scenario economics and pilot designs need operational validation.

**Submission pending.** Rename the local ZIP to the verified account-name stem, obtain the student-reviewed PDF ≤15 slides/≤10 MB, match slide and portal citations, include safe AI-history disclosure, and submit all components by the deadline. The portal was not accessed.
