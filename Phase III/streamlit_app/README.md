# Which new tracks should we promote? (CS370 Group 5)

Interactive companion app for our Phase III project on predicting popular Spotify tracks.

**Tabs**
- **Explore the data**: share of popular tracks by genre, and how each audio feature differs between popular and not popular tracks (filter by genre and explicit flag).
- **Model results**: test-set precision, recall and F1 of every model against our Phase II targets.
- **Promotion slot simulator**: choose a ranking method (Decision Tree, KNN, Random Forest or the genre rule) and a number of promotion slots N; see how many of the top N test tracks are popular, the lift over random picking, the genre mix of the shortlist and the top tracks.

The files in `data/` are written by section 15 of `Phase_III_Spotify_Popularity.ipynb`, so the app never retrains a model.

## Run on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Publish on Streamlit Community Cloud

1. Create a GitHub repository (public is simplest) and upload this whole `streamlit_app` folder: `app.py`, `requirements.txt` and the `data/` folder.
2. Sign in at https://share.streamlit.io with your GitHub account.
3. Click **Create app**, pick the repository and branch, and set the main file path to `app.py` (or `streamlit_app/app.py` if the folder is inside a bigger repository).
4. Click **Deploy**. After a minute or two the app gets a public `*.streamlit.app` link; put that link in the report and the slides.

Data: Spotify Tracks Dataset by Maharshi Pandya (Hugging Face / Kaggle, BSD license), cleaned by our team to 88,732 tracks.
