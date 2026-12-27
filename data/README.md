# Demonstration data

`demo_transactions.csv` is entirely synthetic, generated locally using Python's `random.Random(42)`. For each of 20 rows, `Time = row_index * 3600`, each of `V1`–`V28` is drawn independently from `gauss(0, 1.5)` and rounded to six decimals, and `Amount` is drawn from `uniform(0, 500)` and rounded to two decimals. Draws are made in that order for each row. No dataset records or model predictions were used to choose these values.

The columns match the saved model's input schema. No names, card numbers, account identifiers or real transactions are present. `Class` is deliberately omitted because there is no ground truth. These rows are shareable interface fixtures and do not represent the real dataset's joint distribution, PCA transformation, fraud prevalence or evaluation performance.

Do not use this CSV to train a model or report accuracy. To reproduce notebook results, obtain the original dataset separately under its applicable terms. Raw datasets, user uploads and generated results are ignored by Git.
