# Demo data

`demo_transactions.csv` has 20 synthetic rows. No real transactions or personal details are included.

Generated with Python's `random.Random(42)`: `Time` advances by 3,600 seconds per row, `V1`–`V28` use `gauss(0, 1.5)`, and `Amount` uses `uniform(0, 500)`. Features are rounded to six decimals and amounts to two.

There are no `Class` labels because there is no ground truth. Use this file to try the dashboard, not train a model or report accuracy. Real datasets, uploads and prediction exports are excluded from Git.
