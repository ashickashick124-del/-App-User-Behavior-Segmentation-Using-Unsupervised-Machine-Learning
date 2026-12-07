import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

KEYWORDS = "session|duration|engage|freq|click|feature|days_since|screen|login|notif|purchase|active|time_spent|page"
NEGATIVE = "days_since|churn|inactiv|uninstall|crash|bounce"
NAMES = ["High engagement", "Moderate engagement", "Low / at-risk", "Occasional"]
ACTIONS = {
    "High engagement": "Loyalty rewards, premium offers, referral invites.",
    "Moderate engagement": "Personalised recommendations and feature tips.",
    "Low / at-risk": "Win-back offers, reminders, better onboarding.",
    "Occasional": "Timely notifications and reasons to return weekly.",
}

def clean(df):
    df = df.drop_duplicates().reset_index(drop=True)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
            df[c] = df[c].fillna(df[c].median())
        else:
            mode = df[c].mode()
            df[c] = df[c].fillna(mode.iloc[0] if len(mode) else "Unknown")
    return df

def numeric_features(df):
    return [c for c in df.select_dtypes("number").columns
            if not re.search(r"(^|_)id$|userid", c.lower()) and df[c].nunique() > 1]

def default_features(df):
    cols = numeric_features(df)
    picked = [c for c in cols if re.search(KEYWORDS, c.lower()) and "churn" not in c.lower()]
    return picked if len(picked) >= 2 else [c for c in cols if "churn" not in c.lower()]

def scale(df, features):
    return StandardScaler().fit_transform(df[features])

def evaluate_k(X, ks=range(2, 9)):
    rows = []
    for k in ks:
        m = KMeans(k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, m.labels_, sample_size=min(5000, len(X)), random_state=42)
        rows.append((k, m.inertia_, sil))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])

def segment(df, features, k):
    X = scale(df, features)
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    # Rank clusters by activity: higher is better, except "negative" columns.
    sign = np.array([-1 if re.search(NEGATIVE, f.lower()) else 1 for f in features])
    score = pd.Series((X * sign).mean(axis=1)).groupby(labels).mean()
    order = score.sort_values(ascending=False).index.tolist()
    if k == 4:  # order matches the project brief: high, moderate, at-risk, occasional
        order = [order[0], order[1], order[3], order[2]]
        names = NAMES
    else:
        names = [f"Segment {i}" for i in range(k)]
    new_id = {old: i for i, old in enumerate(order)}
    out = df.copy()
    out["cluster"] = [new_id[l] for l in labels]
    out["segment"] = out["cluster"].map(dict(enumerate(names)))
    pca = PCA(2, random_state=42)
    points = pca.fit_transform(X)
    metrics = {
        "silhouette": silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=42),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "pca_variance": pca.explained_variance_ratio_.sum(),
    }
    return out, points, metrics
