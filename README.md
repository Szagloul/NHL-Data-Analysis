# Hockey Team Stats: Scraping, Analysis & Modeling

An end-to-end data project in Python: scrape NHL-style team season records from a web-scraping practice site, clean and explore them with pandas, visualize them with matplotlib, and fit simple scikit-learn models.

## Questions

1. **How much of a team's win percentage is explained by the goals it scores and allows?**
2. **Can a team's win percentage next season be forecast from its previous season, and does that beat simple baselines?**

## Pipeline

| Step | File | What it does |
|------|------|--------------|
| 1. Collect | `scraper.py` | Scrapes all 24 pages of the table at [scrapethissite.com/pages/forms](https://www.scrapethissite.com/pages/forms/) with `requests` and BeautifulSoup, and writes `all_hockey_teams.csv` |
| 2. Analyze | `analysis.py` | Cleans the data, explores it, saves charts, fits and evaluates two models, and writes `results/summary.md` |

The data comes from a site built for scraping practice, so it is not official league data.

## Data

Each row is one team in one season: team, year, wins, losses, win %, goals for, goals against, and goal difference (+/-).

Cleaning steps in `analysis.py`: rename columns, convert types, drop missing rows and duplicate team-seasons, and check that +/- equals goals for minus goals against.

## Methods

**Exploration.** Correlations with win %, best and worst seasons, and three charts (goal difference vs win %, average goals per season, highest average win % by team).

**Model A: explaining win %.** Features are goals for and goals against; the target is win %. Compared against a league-average baseline using 5-fold cross-validation (R² and mean absolute error). Models: linear regression and random forest.

**Model B: forecasting next season.** Features are a team's previous-season win % and share of goals scored; the target is its win % the next season. Only back-to-back seasons are used. The model is trained on earlier seasons and tested on later seasons it has never seen, so it can't use future information. Compared against two baselines: the league average, and simply repeating last season's win %.

## Results

The dataset contains 582 team-season records from 35 teams
across the 1990–2011 seasons.

### Model A: Explaining Winning Percentage

Using goals scored and goals allowed, three approaches were
evaluated using 5-fold cross-validation.

| Model | R² | Mean Absolute Error |
|-------|-----|---------------------|
| League Average Baseline | -0.007 | 0.0826 |
| Linear Regression | 0.784 | 0.0383 |
| Random Forest | 0.728 | 0.0433 |

Linear regression performed best, explaining approximately
78.4% of the variation in winning percentage.

### Model B: Forecasting Next Season

Models were trained on seasons through 2007 and evaluated
on later seasons.

| Model | R² | Mean Absolute Error |
|-------|-----|---------------------|
| League Average Baseline | -0.404 | 0.0824 |
| Repeat Previous Season | 0.111 | 0.0651 |
| Linear Regression | 0.156 | 0.0625 |
| Random Forest | 0.105 | 0.0654 |

Linear regression achieved the lowest prediction error,
outperforming both baseline approaches.

However, the relatively low R² demonstrates the difficulty
of forecasting future performance using only previous-season
statistics.

### Key Findings

- Goal difference had a strong positive correlation with
  winning percentage (r = 0.887).
- Goals scored share had an even stronger correlation
  with winning percentage (r = 0.893).
- The Detroit Red Wings had the highest average winning
  percentage among teams with at least five seasons.
- Same-season performance was substantially easier to
  explain than next-season performance was to forecast.

## Visualizations

### Goal Difference vs. Winning Percentage

![Goal Difference vs Winning Percentage](results/goal_diff_vs_win_pct.png)

### Machine Learning: Predicted vs. Actual

![Model A Predicted vs Actual](results/model_a_predicted_vs_actual.png)

### Forecasting Model Comparison

![Model B Forecast Error](results/model_b_forecast_error.png)

### Top 10 Teams by Average Winning Percentage

![Top 10 Hockey Teams](results/top_teams.png)

### Average Goals by Season

![Average Goals by Season](results/goals_by_season.png)

## Limitations

- Model A explains a season's results using that same season's goals. Win % and goals are closely linked by definition, so a high R² here is expected and is not a prediction. Model B is the genuine forecasting test.
- The scraped table has only a few columns per team-season, so the models do not use roster, injury, or schedule information.
- Season lengths are not identical across years, so the analysis uses ratios such as win % and share of goals scored rather than raw totals where possible.
- Small dataset, so error estimates are noisy.

## How to Run

### 1. Clone the repository

git clone <repository-url>
cd <repository-folder>

### 2. Create a virtual environment

python3 -m venv .venv

### 3. Activate the environment

On macOS/Linux:

source .venv/bin/activate

On Windows:

.venv\Scripts\activate

### 4. Install dependencies

pip install -r requirements.txt

### 5. Run the scraper

python scraper.py

### 6. Run the analysis

python analysis.py

The analysis generates five visualizations and a
summary.md file inside the results/ directory.

Requires Python 3.10 or newer.

## Technologies

Python, requests, BeautifulSoup, pandas, NumPy, matplotlib, scikit-learn

---

*Created by Saif Zagloul*