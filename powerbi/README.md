# Power BI report

Files for rebuilding the capstone dashboard in Power BI Desktop: billing KPIs and charts from the client timesheet, plus the NLP results from slides 19–24.

| File | What it is |
|---|---|
| `nlp_export.py` | Runs the NLP pipeline (same steps and settings as `nlp.py`) and writes 10 CSVs to `powerbi/data/` |
| `queries.m` | Power Query code: one block per query |
| `measures.dax` | DAX measures for the billing visuals |
| `topic_labels.csv` | Hand-written names for the 7 LDA topics of this run |
| `slide_reference.csv` | Figures typed from slides 19–24, for the slide vs rerun table |
| `data/` | Output of `nlp_export.py`. Git-ignored, like `dataset/`, because it is derived from client data |

## 1. Prepare the data

1. Put the client file at `dataset/FY19_to_FY25_Final 2(Sheet1).csv`.
2. From the repo root, run the NLP export. It takes a few minutes:

```powershell
pip install pandas scikit-learn scipy nltk
python powerbi/nlp_export.py "dataset/FY19_to_FY25_Final 2(Sheet1).csv" powerbi/data
```

It should print `documents=20209 elbow_k=7 silhouette_avg=0.0192`.

## 2. Load the queries

In Power BI Desktop, open **Home → Transform data**. For each block in `queries.m`:

1. Choose **New Source → Blank Query**.
2. Open **Advanced Editor** and paste the block.
3. Rename the query to the name in the block's header.

Create `RepoFolder` first and set it to your repo path, keeping the trailing backslash. Every other query reads from it. Then click **Close & Apply**.

In **Model view**, link `TopicLabels[topic]` one-to-many to `LdaTerms[topic]` and to `LdaDocs[topic]`.

## 3. Add the measures

Select the `Timesheet` table, then add each measure in `measures.dax` with **Modeling → New measure**. Set `Avg Difference %` and `Top 20 Share` to Percentage format.

For the projects-by-year toggle, open **Modeling → New parameter → Fields**. Add `Project Records` and `Distinct Projects`, and tick **Add slicer to this page**.

## 4. Build the visuals

### Billing

| Visual | Type | Fields |
|---|---|---|
| KPI 1: Total number of projects | Card | `Project Records` |
| KPI 2: Projects by Project Name | Card, plus a Table | Card: `Distinct Projects`. Table: `Project Name`, `Project Records`, `Billable Hours`, `Client_Name` |
| Total number of projects by year | Clustered column | X: `Fiscal_Year`. Y: the field parameter |
| Fiscal year vs billable hours | Clustered column | X: `Fiscal_Year`. Y: `Billable Hours` |
| Fiscal year vs average difference | Clustered column | X: `Fiscal_Year`. Y: `Avg Difference %` |
| Top 20 clients by revenue | Clustered bar | Y: `Client_Name`. X: `Revenue`. Filters pane: `Client_Name` → Top N → Top 20 by `Revenue`. Add a Card with `Top 20 Share` |

### NLP

| Visual | Type | Fields |
|---|---|---|
| Top 25 tokens before preprocessing | Clustered bar | `RawTokens`: Y `token`, X `count` (sort by count) |
| Top 25 tokens after preprocessing | Clustered bar | `CleanTokens`: Y `token`, X `count` |
| Top 15 terms by TF-IDF | Clustered bar | `TfidfTop`: Y `term`, X `tfidf_total` |
| Elbow method | Line | `Elbow`: X `k`, Y `distortion` (set the X axis type to Categorical). Analytics pane: X-axis constant line at 7 |
| Silhouette plot | Python visual (below), or a native bar chart | Python: `SilhouettePoints` `cluster`, `point`, `silhouette`. Native: `SilhouetteClusters` `cluster` against `mean_silhouette` |
| K-Means cluster terms | Clustered bar | `ClusterTerms`: Y `term`, X `weight`, Small multiples `cluster` |
| LDA topic words | Clustered bar | `LdaTerms`: Y `term`, X `beta`, Small multiples `TopicLabels[label]` |
| Documents across topics | Clustered column | `LdaDocs`: X `topic`, Y `documents`. Tooltips: `TopicLabels[label]` |
| Slide vs rerun | Table | `NlpCompare`: `metric`, `slide`, `slide_text`, `rerun`, `difference` |
| Corpus KPIs | Cards | `CorpusStats`: `documents`, `raw_vocab`, `clean_vocab`, `silhouette_avg` |

For bar charts with small multiples, set the Y axis to sort by the value field so each panel lists its strongest term first.

### Silhouette Python visual

Python visuals need a local Python install with pandas and matplotlib. Point Power BI at it under **File → Options → Python scripting**. Add a Python visual, drag in `cluster`, `point` and `silhouette` from `SilhouettePoints` (set each to **Don't summarize**), and paste:

```python
import matplotlib.pyplot as plt

df = dataset.sort_values(["cluster", "point"])
avg = df["silhouette"].mean()
fig, ax = plt.subplots(figsize=(8, 6))
y = 0
for c, g in df.groupby("cluster"):
    v = g["silhouette"].to_numpy()
    ax.fill_betweenx(range(y, y + len(v)), 0, v, alpha=0.8)
    ax.text(-0.005, y + len(v) / 2, str(c), ha="right", va="center")
    y += len(v) + 100
ax.axvline(avg, color="red", linestyle="--", label=f"average {avg:.4f}")
ax.set_xlabel("silhouette coefficient")
ax.set_yticks([])
ax.legend()
plt.show()
```

Each band's height is the cluster's document count, as in Yellowbrick's plot.

## 5. Check the numbers

| Figure | Expected |
|---|---|
| Project Records / Distinct Projects | 20,693 / 502 |
| Billable Hours, FY19 / FY25 | 6,459.5 / 12,656 |
| Avg Difference %, FY20 / FY22 | 12.10% / 0.48% |
| Top client revenue | Simon Fraser University, $961,931 |
| Top 20 Share | 72.8% |
| NLP documents / elbow k / average silhouette | 20,209 / 7 / 0.0192 |
| Largest K-Means cluster / largest LDA topic | 11,587 / 4,045 documents |

## Notes

- `Timesheet` drops the 5 "Grand Totals:" rows (FY19–FY23). Each one repeats its year's total, so keeping them double-counts those years.
- `topic_labels.csv` names the topics from this run's top words. LDA numbers topics arbitrarily, so if you rerun on different data, check the words and rename the labels.
- `cluster_terms.csv` contains names of people that appear in the summary notes. Keep that in mind before publishing the report.
- To refresh in the Power BI Service, the CSVs must sit somewhere the Service can reach, such as SharePoint or OneDrive, or behind a gateway. Rerun `nlp_export.py` whenever the timesheet changes.
