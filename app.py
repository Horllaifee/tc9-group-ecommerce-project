# Product Review Sentiment Analyser
# Group 6 - E-commerce
# An app that understands how Nigerians write product reviews (including Pidgin)
# and shows sellers what customers are unhappy about.

# Importing the libraries we need for the app
import re                              # Python's built in library for cleaning text (e.g. removing links and symbols)
import pandas as pd                    # For working with the reviews in table form
import streamlit as st                 # For building the web app
import torch                           # The deep-learning library AfroXLMR runs on
from transformers import pipeline      # For loading and using our AfroXLMR model from Hugging Face


# The free server is slow with a deep-learning model, so we analyse up to 300 reviews per file
MAX_REVIEWS = 300

# Let's set up the page: the title on the browser tab, the icon and a wide layout
st.set_page_config(page_title="Naija Review Analyser", page_icon="🛍️", layout="wide")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Loading the Model
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Our fine-tuned AfroXLMR model is stored on Hugging Face, because it is too large for GitHub (about 1.1 GB)
MODEL_NAME = "horllaifee/naija-review-afroxlmr"


# @st.cache_resource makes the app load the model only once, instead of every time a user clicks something.
# The first time the app starts, it downloads the model from Hugging Face, which can take a few minutes
@st.cache_resource
def load_model():
    """
    A function that loads our fine-tuned AfroXLMR model from Hugging Face.
    We load it in bfloat16 (half precision), which halves the memory it needs (from about 1.1 GB to about 0.6 GB)
    while giving practically the same predictions, so it fits on the free Streamlit Community Cloud
    """
    return pipeline("text-classification", model=MODEL_NAME, dtype=torch.bfloat16)


with st.spinner("Loading our AfroXLMR model (this can take a few minutes the first time)..."):
    model = load_model()


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Cleaning the Text
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def light_clean(text):
    """
    A light cleaning function for AfroXLMR: we only remove links, @mentions and extra spaces.
    It is the same as the one in our notebook, because AfroXLMR understands capital letters, punctuation and emojis
    """
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    """
    A function that cleans a review for complaint detection (lowercase, letters and numbers only),
    so our complaint keywords can be matched easily
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Complaint Detection
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# The complaint categories and the keywords that point to each one (includes Pidgin phrases like "no work" and "spoil")
# These are the same keywords we used in our notebook
complaint_keywords = {
    "Delivery": ["deliver", "delivered", "delivery", "late", "delay", "delayed", "shipping",
                 "dispatch", "rider", "waybill", "arrive", "arrived"],
    "Refund & returns": ["refund", "refunded", "return", "returned", "money back"],
    "Fake, wrong or poor quality": ["fake", "original", "counterfeit", "wrong", "not as described",
                                    "overrated", "over rated", "substandard", "quality", "inferior"],
    "Damaged or not working": ["spoil", "spoilt", "working", "stopped", "faulty", "damaged",
                               "broken", "no work", "dead", "issue", "issues", "problem"],
    "Battery & charging": ["battery", "charge", "charging", "charger"],
    "Sound & calls": ["sound", "bass", "volume", "mic", "microphone", "call", "calls",
                      "hear", "audio", "noise"],
    "Connection": ["connect", "connecting", "connected", "connection", "disconnect",
                   "disconnecting", "reconnect", "bluetooth", "pair"],
    "Customer service": ["customer care", "customer service", "support", "agent", "respond", "response"],
    "App & account": ["app", "login", "log in", "account", "install", "update", "password", "otp", "crash"],
    "Payment & orders": ["payment", "pay", "paid", "order", "ordered", "cancel", "cancelled",
                         "debit", "debited", "wallet"],
    "Scam or fraud": ["scam", "fraud", "scammer", "thief", "cheat"],
}


def find_complaints(cleaned_review):
    """
    A function that returns the complaint categories found in a cleaned review
    """
    found = []
    for category, keywords in complaint_keywords.items():
        for word in keywords:
            # \b makes sure we match whole words only (e.g. "pay" will not match "paypal")
            if re.search(r"\b" + re.escape(word) + r"\b", cleaned_review):
                found.append(category)
                break   # one matching keyword is enough for this category

    # If no category matched, we label it as "Other"
    return found if found else ["Other"]


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Analysing Reviews
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def analyse_reviews(texts):
    """
    A function that predicts the sentiment of a list of reviews with AfroXLMR and,
    for the negative ones, finds what the customer is complaining about
    """
    # Let's lightly clean every review for AfroXLMR
    texts_for_model = [light_clean(t) for t in texts]

    # Let's predict the sentiment of all reviews in small batches (texts longer than 128 pieces are cut, as in training)
    results = model(texts_for_model, batch_size=16, truncation=True, max_length=128)
    sentiments = [r["label"] for r in results]

    # We only look for complaints in negative reviews
    complaints = [find_complaints(clean_text(t)) if s == "negative" else [] for t, s in zip(texts, sentiments)]

    return sentiments, complaints


# An emoji for each sentiment, to make the results easy to read
emoji = {"positive": "😊", "neutral": "😐", "negative": "😠"}


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# The App Layout
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Let's add the title and a short description at the top of the page
st.title("🛍️ Naija Product Review Analyser")
st.write("Understands how Nigerians write reviews, **including Pidgin**, "
         "and shows sellers what customers are complaining about.")

# Let's create three tabs: one for shoppers, one for sellers and one about the project
tab_single, tab_file, tab_about = st.tabs(["✍️ Check one review", "📂 Analyse a file (sellers)", "ℹ️ About"])


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 1: Check One Review (for shoppers)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_single:
    st.subheader("Paste a review")

    # Let's create a text box where the user can type or paste a review
    review = st.text_area("Review text", placeholder="e.g. Na wahala this product, e don spoil", height=120)

    # We only analyse the review if the user has typed something
    if review and review.strip():
        sentiments, complaints = analyse_reviews([review])
        sentiment, found = sentiments[0], complaints[0]

        # Let's show the result with an emoji
        st.markdown(f"### {emoji[sentiment]} This review is **{sentiment.upper()}**")

        # If the review is negative, let's also show what the customer is complaining about
        if sentiment == "negative":
            st.write("**What the customer is complaining about:** " + ", ".join(found))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 2: Analyse a File (for sellers)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_file:
    st.subheader("Upload your reviews")
    st.write("Upload a **CSV or Excel** file with one review per row "
             "(from Jumia, Konga, Instagram, WhatsApp, etc.).")

    # Let's create a button where the seller can upload their file
    uploaded = st.file_uploader("Choose a file", type=["csv", "xlsx"])

    # We only continue if the seller has uploaded a file
    if uploaded is not None:

        # Let's read the file (CSV or Excel). If it can't be read, we show an error and stop
        try:
            if uploaded.name.endswith(".csv"):
                data = pd.read_csv(uploaded)
            else:
                data = pd.read_excel(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        # Let's check that the file is not empty
        if data.empty:
            st.warning("The file is empty.")
            st.stop()

        # Every seller's file is different, so we let them choose which column has the review text
        # (we only show text columns, not number columns like ratings)
        text_columns = [col for col in data.columns if not pd.api.types.is_numeric_dtype(data[col])]
        if not text_columns:
            st.error("No text column found in this file.")
            st.stop()
        column = st.selectbox("Which column has the review text?", text_columns)

        # Let's drop empty rows, then analyse all the reviews at once
        data = data.dropna(subset=[column]).copy()
        data = data[data[column].astype(str).str.strip() != ""]

        # If the file is very large, we only analyse the first 300 reviews, so the app stays fast
        if len(data) > MAX_REVIEWS:
            st.info(f"Your file has {len(data)} reviews. To keep the app fast, we analyse the first {MAX_REVIEWS}.")
            data = data.head(MAX_REVIEWS)
        with st.spinner(f"Analysing {len(data)} reviews..."):
            sentiments, complaints = analyse_reviews(data[column].astype(str).tolist())

        # Let's add the results to the seller's data as two new columns
        data["sentiment"] = sentiments
        data["complaints"] = [", ".join(c) for c in complaints]

        # ~~~ Summary numbers ~~~
        # Let's show the total number of reviews and how many are positive, neutral and negative
        total = len(data)
        counts = data["sentiment"].value_counts()

        col1, col2, col3, col4 = st.columns(4)     # This will create 4 boxes next to each other
        col1.metric("Total reviews", total)
        for col, label in zip([col2, col3, col4], ["positive", "neutral", "negative"]):
            number = int(counts.get(label, 0))
            col.metric(f"{emoji[label]} {label.title()}", number, f"{number / total:.0%}", delta_color="off")

        # ~~~ Charts ~~~
        left, right = st.columns(2)     # This will create 2 charts next to each other

        # Chart 1: how many reviews are positive, neutral and negative
        with left:
            st.markdown("**Sentiment breakdown**")
            st.bar_chart(counts.reindex(["positive", "neutral", "negative"]).fillna(0))

        # Chart 2: the most common complaints in the negative reviews
        with right:
            st.markdown("**Most common complaints** (negative reviews only)")

            # Let's collect every complaint from the negative reviews into one list
            # (a review can count for more than one complaint)
            all_complaints = pd.Series(
                [c for s, cs in zip(sentiments, complaints) if s == "negative" for c in cs]
            )

            if all_complaints.empty:
                st.success("No negative reviews. 🎉")
            else:
                # We leave out "Other" to focus on clear complaints (the same as in our notebook)
                complaint_counts = all_complaints.value_counts().drop("Other", errors="ignore")
                if complaint_counts.empty:
                    st.info("The negative reviews did not match any complaint category.")
                else:
                    st.bar_chart(complaint_counts, horizontal=True)

        # ~~~ Negative reviews table ~~~
        # Let's show the negative reviews so the seller can read exactly what customers said
        st.markdown("**Negative reviews**")
        st.dataframe(data[data["sentiment"] == "negative"][[column, "complaints"]],
                     width="stretch", hide_index=True)

        # Let's also let the seller see all the results if they want to
        with st.expander("See all results"):
            st.dataframe(data, width="stretch", hide_index=True)

        # ~~~ Download button ~~~
        # Let's let the seller download their reviews with the sentiment and complaints added
        st.download_button(
            "⬇️ Download results as CSV",
            data.to_csv(index=False).encode("utf-8"),
            file_name="review_analysis_results.csv",
            mime="text/csv",
        )


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Tab 3: About the Project
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

with tab_about:
    st.subheader("About this app")
    st.markdown(
        """
**Group 6 - E-commerce**

- **Model:** AfroXLMR, a deep-learning (transformer) model pretrained on African languages including Nigerian Pidgin,
  fine-tuned on our own data
- **Trained on:** 13,110 texts from Jumia product reviews, Nigerian Pidgin texts (AfriSenti)
  and Google Play reviews of the Jumia and Jiji apps, with corrected labels
- **Results:** 87.8% accuracy (F1 0.819) on product reviews, and 76.5% accuracy on all texts.
  Better than our improved Logistic Regression (83.6% on product reviews), VADER and TextBlob
- **Complaint detection:** keyword matching on negative reviews, including Pidgin phrases
  like "spoil" and "no work"

**Limitations:** neutral reviews are the hardest to detect, and vague complaints
(e.g. "I don't like it") are labelled *Other*.
"""
    )
