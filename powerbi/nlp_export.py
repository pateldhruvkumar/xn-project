"""Export the capstone NLP results (slides 19-24) as CSV files for Power BI.

Same steps and parameters as nlp.py:
  docs                  non-empty "Summary Notes"
  raw token counts      CountVectorizer(lowercase=True, stop_words=None)
  preprocessing         NLTK word_tokenize -> lowercase -> isalpha -> drop NLTK English stopwords
                        -> WordNet lemmatize
  clean token counts    CountVectorizer() on the preprocessed text
  TF-IDF                TfidfVectorizer(max_features=1000), score summed over all documents
  K-Means elbow         KMeans(random_state=42), k = 2..11, distortion = sum of squared distances
                        to the closest centre (Yellowbrick's distortion score), elbow picked with
                        Yellowbrick's Kneedle rule
  K-Means at elbow k    KMeans(n_clusters=k, random_state=42, n_init=10): silhouette values and
                        the top 8 centre terms per cluster
  LDA                   CountVectorizer(max_features=1000, min_df=2),
                        LDA(n_components=7, random_state=42, max_iter=20, learning_method="batch"),
                        top 8 words per topic, dominant topic per document
GloVe is skipped (the slides show no GloVe results).

Usage (PowerShell, from the repo root):
    pip install pandas scikit-learn scipy nltk
    python powerbi/nlp_export.py "dataset/FY19_to_FY25_Final 2(Sheet1).csv" powerbi/data

The first run downloads NLTK's punkt, punkt_tab, stopwords, wordnet and omw-1.4 data.
Takes a few minutes: the silhouette step compares every pair of documents.
"""
import sys
from collections import Counter
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_samples

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)
from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402
from nltk.tokenize import word_tokenize  # noqa: E402

np.random.seed(123)
src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def save(name, rows):
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, encoding="utf-8")


raw = pd.read_csv(src, encoding="cp1252")
docs = raw["Summary Notes"]
docs = docs[docs.notna() & (docs.astype(str).str.strip() != "")].astype(str).reset_index(drop=True)


def freq(texts, **kw):
    cv = CountVectorizer(**kw)
    counts = np.asarray(cv.fit_transform(texts).sum(axis=0)).ravel()
    names = cv.get_feature_names_out()
    top = [{"rank": i + 1, "token": names[j], "count": int(counts[j])}
           for i, j in enumerate(counts.argsort()[::-1][:25])]
    return top, {"vocab": len(names), "words": int(counts.sum()), "hapax": int((counts == 1).sum())}


raw_top, raw_stats = freq(docs, lowercase=True, stop_words=None)

stop = set(stopwords.words("english"))
lem = WordNetLemmatizer()


def prep(text):
    toks = [w for w in word_tokenize(text.lower()) if w.isalpha() and w not in stop]
    return " ".join(lem.lemmatize(w) for w in toks)


processed = docs.map(prep)
clean_top, clean_stats = freq(processed)

tfv = TfidfVectorizer(max_features=1000)
tfidf = tfv.fit_transform(processed)
tf_names = tfv.get_feature_names_out()
tf_tot = np.asarray(tfidf.sum(axis=0)).ravel()
tfidf_top = [{"rank": i + 1, "term": tf_names[j], "tfidf_total": round(float(tf_tot[j]), 2)}
             for i, j in enumerate(tf_tot.argsort()[::-1][:15])]


def kneedle(x, y, S=1.0):
    # Yellowbrick's elbow rule (kneed, convex + decreasing): difference curve = (1 - y_norm) - x_norm;
    # each local maximum sets a threshold (its value - S * mean x step); a knee is confirmed when
    # the curve then drops below it. The last confirmed knee is kept, as in Yellowbrick.
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    diff = (1 - yn) - xn
    maxima = argrelextrema(diff, np.greater_equal)[0]
    minima = argrelextrema(diff, np.less_equal)[0]
    step = abs(np.diff(xn).mean())
    knee, thr, thr_i = None, None, None
    for i in range(len(diff) - 1):
        if len(maxima) == 0 or i < maxima[0]:
            continue
        if i in maxima:
            thr, thr_i = diff[i] - S * step, i
        if i in minima:
            thr = 0.0
        if thr is not None and diff[i + 1] < thr:
            knee = int(x[thr_i])
    return knee if knee is not None else int(x[int(diff.argmax())])


ks = list(range(2, 12))
dist = [float(KMeans(n_clusters=k, random_state=42).fit(tfidf).inertia_) for k in ks]
k_best = kneedle(ks, dist)
elbow = [{"k": k, "distortion": round(d, 2), "is_elbow": k == k_best} for k, d in zip(ks, dist)]

km = KMeans(n_clusters=k_best, random_state=42, n_init=10).fit(tfidf)
sizes = np.bincount(km.labels_, minlength=k_best)
sil = silhouette_samples(tfidf, km.labels_, metric="euclidean")
sil_clusters, sil_points = [], []
for c in range(k_best):
    v = np.sort(sil[km.labels_ == c])[::-1]
    sil_clusters.append({"cluster": c, "documents": int(len(v)), "mean_silhouette": round(float(v.mean()), 4),
                         "negative_share_pct": round(100 * float((v < 0).mean()), 1),
                         "max": round(float(v.max()), 4), "min": round(float(v.min()), 4)})
    sil_points += [{"cluster": c, "point": i, "silhouette": round(float(s), 5)} for i, s in enumerate(v)]
cluster_terms = []
for c, centre in enumerate(km.cluster_centers_):
    for r, j in enumerate(centre.argsort()[-8:][::-1]):
        cluster_terms.append({"cluster": c, "rank": r + 1, "term": tf_names[j],
                              "weight": round(float(centre[j]), 4), "documents": int(sizes[c])})

cv = CountVectorizer(max_features=1000, min_df=2)
dtm = cv.fit_transform(processed)
lda = LatentDirichletAllocation(n_components=7, random_state=42, max_iter=20, learning_method="batch").fit(dtm)
lda_names = cv.get_feature_names_out()
lda_terms = [{"topic": t + 1, "rank": r + 1, "term": lda_names[j], "beta": round(float(comp[j]), 1)}
             for t, comp in enumerate(lda.components_)
             for r, j in enumerate(comp.argsort()[-8:][::-1])]
dom = Counter((lda.transform(dtm).argmax(axis=1) + 1).tolist())
lda_docs = [{"topic": t, "documents": int(dom.get(t, 0))} for t in range(1, 8)]

save("corpus_stats", [{
    "csv_rows": len(raw), "documents": len(docs),
    "raw_vocab": raw_stats["vocab"], "raw_words": raw_stats["words"], "raw_hapax": raw_stats["hapax"],
    "clean_vocab": clean_stats["vocab"], "clean_words": clean_stats["words"], "clean_hapax": clean_stats["hapax"],
    "elbow_k": k_best, "elbow_distortion": round(dist[ks.index(k_best)], 2),
    "silhouette_avg": round(float(sil.mean()), 4), "lda_topics": 7,
}])
save("raw_tokens", raw_top)
save("clean_tokens", clean_top)
save("tfidf_top", tfidf_top)
save("elbow", elbow)
save("silhouette_clusters", sil_clusters)
save("silhouette_points", sil_points)
save("cluster_terms", cluster_terms)
save("lda_terms", lda_terms)
save("lda_docs", lda_docs)

print(f"Wrote 10 CSV files to {out}")
print(f"documents={len(docs)} elbow_k={k_best} silhouette_avg={sil.mean():.4f} cluster_sizes={sizes.tolist()}")
print("lda_docs", [d["documents"] for d in lda_docs])
