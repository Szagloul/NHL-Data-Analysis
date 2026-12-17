# Hockey team analysis

## Data
- 582 rows read, 582 kept after dropping missing values and duplicates
- 35 teams, seasons 1990-2011
- Rows where +/- differs from goals for minus goals against: 0

## Correlation with win %
- gf_share: 0.893
- diff: 0.887
- gf: 0.480
- ga: -0.487

## Best five seasons by win %
- Detroit Red Wings 1995: 0.756 (goal difference +144)
- Detroit Red Wings 2005: 0.707 (goal difference +96)
- Detroit Red Wings 1994: 0.688 (goal difference +63)
- Pittsburgh Penguins 1992: 0.667 (goal difference +99)
- Detroit Red Wings 2007: 0.659 (goal difference +73)

## Worst five seasons by win %
- Ottawa Senators 1992: 0.119 (goal difference -193)
- San Jose Sharks 1992: 0.131 (goal difference -196)
- Ottawa Senators 1993: 0.167 (goal difference -196)
- Atlanta Thrashers 1999: 0.171 (goal difference -143)
- Ottawa Senators 1994: 0.188 (goal difference -57)

## Model A: explaining win % from goals scored and allowed
Features: goals for, goals against. Target: win %. 5-fold cross-validation (R^2, higher is better).
- Baseline (league average): R^2 -0.007, mean absolute error 0.0826
- Linear regression: R^2 0.784, mean absolute error 0.0383
- Random forest: R^2 0.728, mean absolute error 0.0433
- Linear model: each extra goal scored adds 0.00205 to win %, each extra goal allowed changes it by -0.00197

## Model B: forecasting next season's win %
516 back-to-back season pairs. Trained on seasons up to 2007 (397 pairs), tested on later seasons (119 pairs).
- Baseline (league average): mean absolute error 0.0824, R^2 -0.404
- Repeat last season's win %: mean absolute error 0.0651, R^2 0.111
- Linear regression: mean absolute error 0.0625, R^2 0.156
- Random forest: mean absolute error 0.0654, R^2 0.105
- Linear model weights: previous win % 0.378, previous goal share 0.365
