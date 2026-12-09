# Loom script (about 2.5 minutes, camera ON)

Tips: speak slowly, keep the report PDF and VS Code open in two tabs. Don't read word for word - use the lines as a guide.
Total is about 380 words, which is roughly 2.5 minutes at a relaxed pace.

---

**0:00 - Intro (show your face, then the readme)**
"Hi, I'm <name>. This is my solution to the freight rate challenge. The goal is to predict the price of 12,000 loads from November and December, using only data from January to October. The most important thing here is that we are predicting the *future*, so that shaped every decision I made."

**0:20 - Key findings (show the quote_signal figure in the report)**
"First, what I found in the data. Price per mile drops as the distance gets longer, and Reefer and Flatbed cost more per mile than Dry Van. So I predict the rate per mile and multiply it by the distance.
The most interesting finding is this column, quote_signal. In some months it follows the price. In other months it is flipped upside down, and in August and in the validation file it is just noise. So it looks helpful, but it would mislead the model on the months that matter. I left it out."

**0:55 - Data-quality issues (show the table in section 3)**
"I found four problems. Some weights were negative, so I flipped them back and added a flag. Some weights and market index values were missing, so I filled them using only training data. About 1.4 percent of prices were corrupted - way too high or too low - so I removed those from training only, never from testing. And eight cities in the validation file never appear in training, so I used coordinates and distance instead of city names."

**1:30 - Validation (show the model table, section 4)**
"For validation I did not use random splits, because that would leak the future. Instead, each fold trains on earlier months and predicts the next month, plus one fold that predicts September and October together, which is the same size as the November-December job. I also tested unseen cities. All cleaning numbers are learned from the training part only."

**1:55 - Model choice (show the model comparison figure, then the accuracy table)**
"I compared ten setups: a linear model, Ridge, Random Forest, Extra Trees, and four boosted models - LightGBM, XGBoost, CatBoost and scikit-learn boosting - plus a hybrid and an average of the boosted ones. The boosted models are all very close, so I use the average, which is a bit more stable. On the September-October test it is off by about 41 dollars on a 2,360 dollar load - under 2 percent. A simple average-rate guess is off by 222. I also removed date features like day of year, because they would make December look like January, the cheapest month."

**2:15 - Code tour (switch to VS Code, scroll quickly)**
"In the code: cleaning.py does the cleaning, features.py builds the features, experiments.py runs all the validation and picks the model, figures.py makes the charts, and predict.py trains on everything and writes the submission file. Then score.py makes this December chart - a clear weekly pattern around 826 dollars. In my report I also added an honest 90 percent range around it."

**2:30 - Close**
"The biggest risk is the overall price level in November and December, which I can't see in the training data, and I've said that in the report. Thanks for watching."
