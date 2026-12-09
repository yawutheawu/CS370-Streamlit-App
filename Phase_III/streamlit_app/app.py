import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Spotify popularity: Group 5", layout="wide")


# ---------- data loading (cached so the app stays fast) ----------
@st.cache_data
def load_data():
    tracks = pd.read_csv(DATA / "tracks.csv.gz")
    scores = pd.read_csv(DATA / "test_scores.csv.gz")
    results = pd.read_csv(DATA / "model_results.csv")
    with open(DATA / "settings.json") as f:
        settings = json.load(f)
    return tracks, scores, results, settings


tracks, scores, results, settings = load_data()

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
MODELS = [c.replace("proba_", "") for c in scores.columns if c.startswith("proba_")]
base_rate = scores["actual"].mean()

st.title("Which new tracks should we promote?")
st.caption("CS370-3 Introduction to Machine Learning, Fall 2026, Group 5. "
           "A track is popular when its Spotify popularity is 60 or more. "
           "Data: Spotify Tracks Dataset (Maharshi Pandya, Hugging Face / Kaggle), cleaned to 88,732 tracks.")

tab_explore, tab_models, tab_slots = st.tabs(
    ["Explore the data", "Model results", "Promotion slot simulator"])

with tab_explore:
    st.subheader("What do popular tracks look like?")
    c1, c2 = st.columns([2, 1])
    with c1:
        genres = st.multiselect("Genres (leave empty for all)", sorted(tracks["track_genre"].unique()))
    with c2:
        explicit = st.radio("Explicit tracks", ["All", "Only explicit", "Only not explicit"], horizontal=True)

    view = tracks if not genres else tracks[tracks["track_genre"].isin(genres)]
    if explicit == "Only explicit":
        view = view[view["explicit"]]
    elif explicit == "Only not explicit":
        view = view[~view["explicit"]]

    if len(view) == 0:
        st.warning("No tracks match these filters.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Tracks", f"{len(view):,}")
        k2.metric("Popular tracks", f"{int(view['is_popular'].sum()):,}")
        k3.metric("Share popular", f"{view['is_popular'].mean():.1%}",
                  delta=f"{view['is_popular'].mean() - tracks['is_popular'].mean():+.1%} vs all tracks")

        st.markdown("**Share of popular tracks by genre**")
        n_genres = st.slider("Number of genres to show", 5, 40, 15)
        order = st.radio("Show", ["Most popular genres", "Least popular genres"], horizontal=True)
        g = (view.groupby("track_genre")
             .agg(tracks=("is_popular", "size"), share_popular=("is_popular", "mean"))
             .reset_index())
        g = g.sort_values("share_popular", ascending=(order == "Least popular genres")).head(n_genres)
        chart = (alt.Chart(g).mark_bar()
                 .encode(x=alt.X("share_popular:Q", title="Share popular", axis=alt.Axis(format="%")),
                         y=alt.Y("track_genre:N", sort="-x" if order == "Most popular genres" else "x", title=None),
                         tooltip=["track_genre", "tracks", alt.Tooltip("share_popular:Q", format=".1%")])
                 .properties(height=max(250, 22 * len(g))))
        rule = alt.Chart(pd.DataFrame({"x": [tracks["is_popular"].mean()]})).mark_rule(
            color="red", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(chart + rule, width="stretch")
        st.caption("Red dashed line: share of popular tracks in the whole dataset (11%).")

        st.markdown("**Audio feature: popular vs not popular**")
        feature = st.selectbox("Feature", AUDIO, index=AUDIO.index("instrumentalness"))
        hist = view[[feature, "is_popular"]].copy()
        hist["group"] = np.where(hist["is_popular"] == 1, "Popular", "Not popular")
        h = (alt.Chart(hist).transform_bin("bin", feature, bin=alt.Bin(maxbins=30))
             .transform_joinaggregate(total="count()", groupby=["group"])
             .transform_aggregate(n="count()", total="max(total)", groupby=["bin", "group"])
             .transform_calculate(share="datum.n / datum.total")
             .mark_bar(opacity=0.6)
             .encode(x=alt.X("bin:Q", title=feature), y=alt.Y("share:Q", title="Share of group", stack=None,
                                                              axis=alt.Axis(format="%")),
                     color=alt.Color("group:N", title=None), tooltip=["group:N", alt.Tooltip("share:Q", format=".1%")])
             .properties(height=280))
        st.altair_chart(h, width="stretch")
        means = view.groupby("is_popular")[feature].mean()
        if len(means) == 2:
            st.caption(f"Average {feature}: popular {means[1]:.3f}, not popular {means[0]:.3f}.")


with tab_models:
    st.subheader("How well does each model find popular tracks? (test set)")
    st.markdown("Each model was tuned with 5-fold stratified cross-validation on the training data and scored once on "
                "17,866 test tracks it had never seen. Precision = share of flagged tracks that are popular; "
                "recall = share of popular tracks we find.")
    show = results.copy()
    for c in ["accuracy", "precision", "recall", "f1", "cv_f1"]:
        show[c] = show[c].round(3)
    st.dataframe(show, width="stretch", hide_index=True)

    long = results.melt(id_vars="model", value_vars=["precision", "recall", "f1"], var_name="measure")
    bars = (alt.Chart(long).mark_bar()
            .encode(y=alt.Y("model:N", title=None), x=alt.X("value:Q", title=None),
                    color="measure:N", yOffset="measure:N",
                    tooltip=["model", "measure", alt.Tooltip("value:Q", format=".3f")])
            .properties(height=300))
    targets = alt.Chart(pd.DataFrame({"x": [0.25, 0.40], "target": ["precision target", "recall target"]})
                        ).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q", tooltip=["target"])
    st.altair_chart(bars + targets, width="stretch")
    st.caption("Gray dashed lines: Phase II targets (precision 25%, recall 40%).")

with tab_slots:
    st.subheader("If we can promote N new tracks, how many will be popular?")
    st.markdown("Pick a ranking method and the number of promotion slots. The app ranks the test tracks "
                "(never seen during training) and promotes the top N.")
    c1, c2 = st.columns([1, 2])
    methods = MODELS + ["Genre rule"]
    default = methods.index(settings["best_model"]) if settings["best_model"] in methods else 0
    method = c1.selectbox("Ranking method", methods, index=default)
    n_slots = c2.slider("Promotion slots (N)", 50, 6000, 1000, step=50)

    score_col = "genre_share" if method == "Genre rule" else "proba_" + method
    ranked = scores.sample(frac=1, random_state=42).sort_values(score_col, ascending=False, kind="stable")
    shortlist = ranked.head(n_slots)
    hits = int(shortlist["actual"].sum())
    total_pop = int(scores["actual"].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Popular tracks in the shortlist", f"{hits:,} of {n_slots:,}")
    m2.metric("Precision", f"{hits / n_slots:.1%}", delta=f"{hits / n_slots / base_rate:.1f}x random")
    m3.metric("Popular tracks found (recall)", f"{hits / total_pop:.1%}")
    m4.metric("Wasted slots", f"{n_slots - hits:,}")

    curve_rows = []
    for n in list(range(50, 6001, 50)):
        for name, col in [(method, score_col)]:
            curve_rows.append([n, name, ranked.head(n)["actual"].mean()])
    genre_ranked = scores.sample(frac=1, random_state=42).sort_values("genre_share", ascending=False, kind="stable")
    for n in list(range(50, 6001, 50)):
        if method != "Genre rule":
            curve_rows.append([n, "Genre rule", genre_ranked.head(n)["actual"].mean()])
        curve_rows.append([n, "Random picking", base_rate])
    curve = pd.DataFrame(curve_rows, columns=["slots", "method", "share_popular"])
    line = (alt.Chart(curve).mark_line()
            .encode(x=alt.X("slots:Q", title="Promotion slots (N)"),
                    y=alt.Y("share_popular:Q", title="Share of promoted tracks that are popular",
                            axis=alt.Axis(format="%")),
                    color=alt.Color("method:N", title=None,
                                    scale=alt.Scale(domain=list(dict.fromkeys([method, "Genre rule", "Random picking"])),
                                                    range=["#1f6fb4", "#f28e2b", "#9a9a9a"])),
                    tooltip=["method", "slots", alt.Tooltip("share_popular:Q", format=".1%")])
            .properties(height=320))
    marker = alt.Chart(pd.DataFrame({"x": [n_slots]})).mark_rule(color="gray").encode(x="x:Q")
    st.altair_chart(line + marker, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Genres in the shortlist**")
        mix = (shortlist.groupby("track_genre")
               .agg(promoted=("actual", "size"), popular=("actual", "sum")).reset_index())
        mix["wasted"] = mix["promoted"] - mix["popular"]
        mix = mix.sort_values("promoted", ascending=False).head(15)
        mix_long = mix.melt(id_vars="track_genre", value_vars=["popular", "wasted"], var_name="result")
        st.altair_chart(alt.Chart(mix_long).mark_bar()
                        .encode(y=alt.Y("track_genre:N", sort=mix["track_genre"].tolist(), title=None),
                                x=alt.X("value:Q", title="Tracks promoted"),
                                color=alt.Color("result:N", scale=alt.Scale(domain=["popular", "wasted"],
                                                                            range=["#2a9d8f", "#e76f51"])),
                                tooltip=["track_genre", "result", "value"])
                        .properties(height=380), width="stretch")
    with c4:
        st.markdown("**Top 25 tracks in the shortlist**")
        top = shortlist.head(25)[["track_name", "artists", "track_genre", "popularity", "actual"]].copy()
        top["actual"] = np.where(top["actual"] == 1, "popular", "not popular")
        st.dataframe(top, width="stretch", hide_index=True, height=380)

    st.caption("The popularity score shown for each track is the real outcome. The model never saw it.")
