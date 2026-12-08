# Naija Product Review Analyser

**Group 6 - E-commerce**

A sentiment analysis app that understands how Nigerians write product reviews, **including Nigerian Pidgin**, and shows sellers what their customers are complaining about.

- **Live app:** https://naija-review-analyser.streamlit.app/
- **Trained model (AfroXLMR):** https://huggingface.co/horllaifee/naija-review-afroxlmr
- **Full notebook:** [Group6_Product_Review_Sentiment_Analyzer.ipynb](Group6_Product_Review_Sentiment_Analyzer.ipynb)

---

## The Problem

Nigerian sellers on Jumia, Konga, Instagram and WhatsApp receive many customer comments, often written in a mix of English and Pidgin (e.g. *"Na wahala this product, e don spoil"*). Star ratings only show a score, not the reason behind it, and many sellers receive text comments with no rating at all. Popular sentiment tools like VADER and TextBlob are built for standard English and do not understand Pidgin.

## How the App Is Used

1. **Sellers** upload a CSV or Excel file of their reviews and see how many are positive, neutral or negative, the most common complaints (delivery, refunds, fake products, battery, etc.) and the negative reviews themselves. They can download the results.
2. **Shoppers** paste a single review, even in Pidgin, to quickly see if it is positive, neutral or negative, and what the complaint is.

## Data

We combined three datasets (13,110 texts after cleaning):

| Dataset | Source | Labels |
| --- | --- | --- |
| Jumia Nigeria product reviews | Public GitHub project (Yungnas18/jumia-sentiment) | Star ratings, then corrected by reading the text |
| Nigerian Pidgin texts | AfriSenti (Muhammad et al., 2023) | Labelled by native speakers |
| Jumia and Jiji app reviews | Google Play, collected by our group | Star ratings, then corrected by reading the text |

## Our Approach

1. **Data exploration and cleaning:** combined the datasets, removed duplicates and empty texts, and explored text length by sentiment.
2. **First models:** Logistic Regression, Naive Bayes and XGBoost using TF-IDF word and character features. Best first model: Logistic Regression (F1 0.563). All of them beat VADER and TextBlob.
3. **Fixing the data:** we found that many labels were wrong, because star ratings often did not match the review text (e.g. *"very good and reliable"* rated 1 star). We corrected 816 labels in the Jumia and app reviews. The original labels are kept next to the corrected ones (`sentiment_reviewed` column), so every change can be checked.
4. **Improved pre-processing:** emojis kept as words, exclamation marks, repeated letters and negation (e.g. "not good").
5. **Hyperparameter tuning:** GridSearchCV with 3-fold cross-validation over the TF-IDF settings and the model's C value.
6. **Deep learning:** fine-tuned **AfroXLMR**, a transformer model pretrained on African languages including Nigerian Pidgin, on the same data.
7. **Complaint detection:** keyword matching (including Pidgin phrases like "spoil" and "no work") on negative reviews, grouped into 11 categories.

## Results

All models were tested on the same 2,622 test texts.

| Model | Accuracy (all) | F1 (all) | Accuracy (product reviews) | F1 (product reviews) |
| --- | --- | --- | --- | --- |
| First model (Logistic Regression) | 0.672 | 0.563 | 0.694 | 0.595 |
| Improved Logistic Regression (tuned) | 0.717 | 0.632 | 0.836 | 0.753 |
| **AfroXLMR (final model)** | **0.765** | **0.688** | **0.878** | **0.819** |

On the Pidgin texts, AfroXLMR reached a weighted F1 of 0.709, above the SemEval 2023 published baseline (0.687) and close to the winning team (0.719) on the same AfriSenti Pidgin data.

## Repository Contents

| File | Description |
| --- | --- |
| `Group6_Product_Review_Sentiment_Analyzer.ipynb` | Main notebook: data, cleaning, models, improvements and results |
| `Group6_data_collection.ipynb` | How we collected the Google Play app reviews |
| `app.py` | The Streamlit app (uses AfroXLMR from Hugging Face) |
| `requirements.txt` | Libraries needed to run the app |
| `jumia_nigeria_reviews.csv`, `nigerian_app_reviews.csv`, `nigerian_pidgin_sentiment.csv` | Original datasets |
| `jumia_nigeria_reviews_reviewed.csv`, `nigerian_app_reviews_reviewed.csv` | Datasets with corrected labels |
| `demo_reviews.csv` | A sample of 150 reviews for trying the app |
| `sentiment_model_v2.pkl`, `tfidf_vectorizer_v2.pkl` | Improved Logistic Regression (backup model) |
| `sentiment_model.pkl`, `tfidf_vectorizer.pkl` | First Logistic Regression model |

## Running the App Locally

```
git clone https://github.com/Horllaifee/tc9-group-ecommerce-project.git
cd tc9-group-ecommerce-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the AfroXLMR model (about 1.1 GB) from Hugging Face.

## Limitations and Next Steps

- **Neutral reviews** are the hardest class (F1 0.47), because they are only about 9% of the data and often mix good and bad points. Next step: label more neutral Nigerian product reviews.
- **Pidgin tweets** are harder than product reviews. Next step: add more Pidgin product reviews.
- **Complaint detection** uses keywords, so vague complaints (e.g. "I don't like it") are labelled *Other*.
- The free online app analyses up to 300 reviews per file to stay fast.
