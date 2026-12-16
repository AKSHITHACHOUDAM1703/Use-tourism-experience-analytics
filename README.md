# Tourism Experience Analytics

Classification, prediction and recommendation system for personalised travel experiences.
Using 52,930 visits from 33,530 users to 30 attractions in Indonesia (2013-2022), the project
(1) predicts the **rating** a visit will receive, (2) predicts the visitor's **visit mode** (Business, Couples, Family, Friends, Solo) and
(3) **recommends attractions**, all served through a Streamlit app.

## Project structure
```
data/            raw Excel files + master.csv (created by notebook 01)
notebooks/       01_cleaning_merging, 02_eda, 03_regression, 04_classification, 05_recommendation
src/             pipeline.py (clean + merge), models.py (regression/classification), recommender.py
models/          rating_model.joblib, visitmode_model.joblib, recommender.joblib
reports/         metrics.json, figures/ (EDA and model charts)
app.py           Streamlit application
presentation     Tourism_Experience_Analytics.pptx
```

## How to run
```bash
pip install -r requirements.txt
# optional: re-run the pipeline (notebooks regenerate master.csv, figures, models and metrics)
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb && cd ..
streamlit run app.py
```
The trained models and `master.csv` are already included, so `streamlit run app.py` works immediately.

## Data and cleaning
Nine Excel tables (Transaction, User, City, Country, Region, Continent, Item, Type, Mode) are merged into one master dataset
(52,930 rows x 24 columns; one row per visit).
- Transactions are clean: no duplicate IDs, no ratings outside 1-5, no invalid months, and every transaction links to a user and an attraction.
- In the lookup tables `-` (ID 0) means *unknown* and is converted to missing; 4 users with no `CityId` are mapped to unknown.
- `AttractionCityId` in `Item.xlsx` is an **area code** (1 = Bali, 2 = Malang, 3 = Yogyakarta), not a `CityId` from `City.xlsx`, so attraction areas are derived from it; all 30 attractions are in Indonesia.
- Merge checks: the row count after merging equals the transaction count (asserted in code).
- `Updated_Item.xlsx` lists 1,698 attractions but 1,668 have text types and none appear in any transaction, so the 30 attractions in `Item.xlsx` (which cover 100% of transactions) are used.
- Remaining gaps: 8 visits without a user city and 32 without a user region (not used as model features).

## Key EDA findings
- **Popularity:** Sacred Monkey Forest Sanctuary has 13,198 visits (about 25% of all); Waterbom Bali is second (6,429) and best rated among popular attractions (4.65).
- **Ratings:** 79.2% of ratings are 4 or 5 (mean 4.16). Water parks (4.65) rate highest, historic sites (3.54) and beaches (3.85) lowest; Kuta Beach (3.42) is the lowest-rated attraction.
- **Visit modes:** Couples 40.8%, Family 28.7%, Friends 20.7%, Solo 8.5%, Business 1.2%. Europe and Africa visitors travel mostly as couples; Australia & Oceania has the highest family share (39%).
- **Regions:** Asia, Australia & Oceania and Europe supply most visits; Australia is the top source country (13,322 visits).
- **Seasonality:** visits peak July-October (August 5,026) and dip in February-March; family trips peak in December-January. Visits peaked in 2016 (12,823) and collapsed in 2020-2022, consistent with pandemic travel restrictions.

## Model results (80/20 hold-out split, random_state=42)
**Regression - predict rating** (best: **LightGBM**)

| Model | R2 | RMSE | MSE | MAE |
|---|---|---|---|---|
| Baseline (mean rating) | -0.0000 | 0.9705 | 0.9418 | 0.7594 |
| Linear (Ridge) | 0.0968 | 0.9223 | 0.8507 | 0.7227 |
| Random Forest | 0.1105 | 0.9153 | 0.8378 | 0.7163 |
| XGBoost | 0.1298 | 0.9053 | 0.8196 | 0.7093 |
| LightGBM | 0.1328 | 0.9037 | 0.8168 | 0.7092 |

The baseline (always predict the mean) has R² = 0. Boosting models give a modest gain; the low R² reflects that ratings are heavily concentrated at 4-5 and the data holds no personal-taste information. Use predictions to compare attractions rather than to forecast an individual's exact score.

**Classification - predict visit mode** (best: **XGBoost**; precision/recall/F1 are weighted averages)

| Model | Accuracy | Precision | Recall | F1 | Macro_F1 |
|---|---|---|---|---|---|
| Random Forest | 0.3880 | 0.4454 | 0.3880 | 0.4089 | 0.3064 |
| XGBoost | 0.3862 | 0.4515 | 0.3862 | 0.4097 | 0.3094 |
| LightGBM | 0.3833 | 0.4465 | 0.3833 | 0.4061 | 0.3039 |

The three models are within 0.004 F1 of each other, so the choice between them is marginal. Classes are imbalanced (always predicting "Couples" gives about 41% accuracy), so models use class weights and macro-F1 is reported too. Performance is limited because each user typically has a single visit and no personal features.

**Recommendation - leave-one-out hit rate** (7,556 users with 2+ attractions; one liked attraction hidden and ranked among the unseen ones)

| Method | HitRate@3 | HitRate@5 | MRR |
|---|---|---|---|
| popularity | 0.1241 | 0.1325 | 0.2010 |
| content | 0.3501 | 0.5246 | 0.2786 |
| cf | 0.5875 | 0.7270 | 0.5238 |
| hybrid | 0.5666 | 0.7188 | 0.4863 |

Item-based collaborative filtering is best (top-5 hit rate 73% vs 13% for popularity). It is used for known users; new visitors get a popularity ranking filtered by their preferred type/city. Predicting ratings with CF (RMSE 1.19) is worse than using the attraction's mean rating (RMSE 0.83), so the regression model is used for rating prediction.

## Streamlit app
- **Predictions:** choose an attraction, month, year and visitor origin to get the expected rating and the visit-mode probabilities.
- **Recommendations:** top-N attractions for an existing user (collaborative filtering / hybrid / content / popularity) or for a new visitor (type and city preferences).
- **Explore the data:** interactive charts (top attractions, ratings by type, monthly/yearly trends, visit mode by continent).
- **Model performance:** the comparison tables above.

## Business recommendations
1. **Personalise by visit mode:** market water parks and family packages to Australia & Oceania and to December-January school-holiday travellers; promote couple-oriented experiences (temples, beaches, scenic spots) to Europe and the Americas.
2. **Fix under-performing high-traffic sites:** Kuta Beach (3.42) and Yogyakarta Palace (3.54) are well known but low rated, so improving cleanliness, crowd management and visitor information would lift satisfaction.
3. **Grow shoulder seasons:** visits dip in February-March, so run off-peak offers; schedule capacity and campaigns for the July-October peak.
4. **Spread demand:** Sacred Monkey Forest takes a quarter of all visits. Recommend highly rated but under-visited sites (e.g. Bromo Tengger Semeru National Park 4.61, Mount Semeru Volcano 4.70) through the recommender.
5. **Re-grow after the 2020 collapse:** target source markets with the highest visit counts (Australia, UK, US, Singapore) as travel recovers.
6. **Collect richer data:** trip length, group size, age band and repeat-visit history would raise visit-mode accuracy and enable better collaborative filtering.

## Limitations
- Ratings are highly skewed, so rating prediction explains only about 13% of the variance.
- Only 30 attractions (all in Indonesia) have transactions; recommendations cover those 30.
- Most users have a single visit, which limits personalisation.
