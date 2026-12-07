import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import segmentation as seg

BLUE, GREEN, YELLOW, RED = "#4285F4", "#0F9D58", "#F4B400", "#DB4437"
COLORS = [BLUE, GREEN, RED, YELLOW, "#A142F4", "#00ACC1", "#FF7043", "#5F6368"]

st.set_page_config(page_title="User Segmentation", page_icon="📊", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&display=swap');
h1,h2,h3,p,label,button {{font-family:'Google Sans',Roboto,Arial,sans-serif}}
.bar {{height:5px;border-radius:5px;margin-bottom:14px;
 background:linear-gradient(90deg,{GREEN} 33%,{YELLOW} 33% 66%,{BLUE} 66%)}}
[data-testid="stMetric"] {{background:#F8FAFD;border:1px solid #DADCE0;border-radius:12px;padding:14px}}
.stButton button,.stDownloadButton button {{border-radius:20px}}
.card {{border:1px solid #DADCE0;border-top:5px solid;border-radius:12px;padding:14px;min-height:170px}}
</style><div class="bar"></div>""", unsafe_allow_html=True)
st.title("App user behaviour segmentation")
st.caption("Group users by how they use your app, then decide what to do for each group.")

file = st.sidebar.file_uploader("Upload the dataset (CSV)", type="csv")
if not file:
    st.info("Upload app_user_behavior_dataset.csv from the sidebar to begin.")
    st.stop()

@st.cache_data
def load(f):
    raw = pd.read_csv(f)
    return raw, seg.clean(raw)

@st.cache_data
def elbow(df, features):
    return seg.evaluate_k(seg.scale(df, features))

@st.cache_data
def run(df, features, k):
    return seg.segment(df, features, k)

raw, df = load(file)
features = st.sidebar.multiselect("Features used for clustering",
                                  seg.numeric_features(df), seg.default_features(df))
k = st.sidebar.slider("Number of clusters", 2, 8, 4)
if len(features) < 2:
    st.warning("Pick at least two features in the sidebar.")
    st.stop()

with st.spinner("Clustering users..."):
    out, points, m = run(df, features, k)
palette = {i: COLORS[i] for i in range(k)}

for col, (label, value) in zip(st.columns(4), [
        ("Users", f"{len(out):,}"), ("Clusters", k),
        ("Silhouette (higher is better)", f"{m['silhouette']:.3f}"),
        ("Davies-Bouldin (lower is better)", f"{m['davies_bouldin']:.3f}")]):
    col.metric(label, value)

t1, t2, t3, t4, t5 = st.tabs(["Data", "Choose k", "Clusters", "Profiles", "Users and actions"])
with t1:
    st.write(f"{raw.shape[0]:,} rows, {raw.shape[1]} columns, "
             f"{int(raw.isna().sum().sum()):,} missing values, {int(raw.duplicated().sum()):,} duplicates")
    st.dataframe(df.head(100))
    f = st.selectbox("Distribution of", features)
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.histplot(df[f], bins=30, color=BLUE, ax=ax)
    st.pyplot(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(df[features].corr(), cmap="Blues", ax=ax)
    st.pyplot(fig)
with t2:
    scores = elbow(df, features)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, col, c in zip(axes, ["inertia", "silhouette"], [BLUE, GREEN]):
        ax.plot(scores.k, scores[col], marker="o", color=c)
        ax.set(title=col.title(), xlabel="k")
    st.pyplot(fig)
    st.caption("Choose the k where inertia stops falling sharply, and check its silhouette.")
with t3:
    s = out.sample(min(5000, len(out)), random_state=42)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(x=points[s.index, 0], y=points[s.index, 1], hue=s.cluster,
                    palette=palette, s=10, ax=ax)
    ax.set(xlabel="PC1", ylabel="PC2")
    st.pyplot(fig)
    st.caption(f"These two components hold {m['pca_variance']:.0%} of the variation.")
    st.bar_chart(out.segment.value_counts(), color=BLUE)
with t4:
    extra = [c for c in seg.numeric_features(df) if "churn" in c.lower() and c not in features]
    profile = out.groupby(["cluster", "segment"])[features + extra].mean().round(2)
    profile.insert(0, "users", out.groupby(["cluster", "segment"]).size())
    st.dataframe(profile)
    st.caption("Segment names come from an activity ranking. Check them against these averages.")
with t5:
    names = out[["cluster", "segment"]].drop_duplicates().sort_values("cluster")
    if k == 4:
        for col, (i, n) in zip(st.columns(4), names.values):
            col.markdown(f'<div class="card" style="border-top-color:{COLORS[i]}"><b>{n}</b>'
                         f'<p>{(out.cluster == i).sum():,} users</p><p>{seg.ACTIONS[n]}</p></div>',
                         unsafe_allow_html=True)
    pick = st.selectbox("Show users in", names.segment)
    users = out[out.segment == pick]
    st.dataframe(users.head(500))
    st.download_button(f"Download {len(users):,} users", users.to_csv(index=False), "segment_users.csv")
    st.download_button("Download all users with clusters", out.to_csv(index=False), "all_users.csv")
