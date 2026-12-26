# Mo'eentech work summary

25 and 26 December 2026. Numbers and details: `results.pdf`.

Everything Aayah sent on WhatsApp was collected and organised into one folder, split into its two projects: a diabetic foot ulcer assistant and hospital length of stay. The work then focused on length of stay. 42.2 million rows of open hospital data were downloaded from six sources. A system was built around them in five parts: a data store, a training pipeline, a model registry that keeps every model version, an API that answers predictions, and a worker that retrains in the background and publishes a new model only if it beats the current one. It was checked with 56 automated tests and run end to end in Docker. Five models were trained, one per dataset: New York, the US national survey, 130 US hospitals, intensive care, and Healora's own dataset. Each is a LightGBM gradient-boosted tree model that predicts the number of days, with two companion models for the range and a small layer that turns days into a bucket. XGBoost and CatBoost were also tried on Healora's dataset and did not do better. On real hospital data the models beat a simple guess by 3% to 11%, and on Healora's dataset the model is closer on days than Aayah's (0.24 against 0.29 days of error). The retrain loop was proven by replaying seven years of real New York data: it published five new models and rejected two, with no manual step.

## 1. Collected and organised

Everything Aayah sent on WhatsApp on 25 December was pulled into one folder and split by project. The two blue folders hold her material. The green one is what we built ourselves.

{{figure:collected}}

## 2. The two projects

She sent material for two separate projects. In each panel the first label is what the team already had and the second is what we did. Only the length of stay project was built on.

{{figure:projects}}

## 3. Data downloaded for length of stay

Six open datasets were downloaded, 42.2 million rows in total. The bars use a log scale, so each step to the right is about ten times more rows. Only the amber one is simulated: it is the dataset Healora was trained on.

{{figure:data_store}}

## 4. The system that was built

The API answers with the model in production (the champion). When new data arrives, a separate worker trains a new model and tests it against the champion on rows neither has seen. It is published only if it is more accurate and no less safe, and the API then switches with no restart.

{{figure:system}}

## 5. How the models scored

The simplest possible guess is the usual stay of similar patients, for example those with the same diagnosis and age group. Each bar shows how much smaller our model's average error is than that guess, on patients it never saw in training. Example: on New York data the guess is off by 3.51 days and our model by 3.36, which is 4.3% better.

{{figure:results}}

Against Aayah's model, on Healora's dataset only: ours is closer on the number of days (off by 0.24 instead of 0.29). Hers is slightly better at picking the right bucket (within 1 day, within 2 days, 3+ days), which is what macro-F1 measures. So ours is better on days and about level on buckets.

{{figure:versus}}

## 6. Seven years of real data, fed in one year at a time

Each year from 2018 to 2024 was fed in as new data, to test the retrain loop. The dashed line is the model in production before that year and the solid line is the newly trained one; lower is better. Green dots were published, red dots were rejected for improving by less than 1%.

{{figure:replay}}
