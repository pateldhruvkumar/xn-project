# Billing and Work-Note Analytics for an IT Consulting Firm

Capstone project for ALY6080 (Experiential Learning), Northeastern University, with industry sponsor **Steeves and Associates**, a Microsoft partner and IT consulting firm.

The firm shared seven years (FY19–FY25) of timesheet data: one row per logged time entry, with hours, rates, billed amounts and a free-text note describing the work. This repository takes that export from an unusable report layout to billing metrics, charts, text mining of the work notes, LLM-written invoice descriptions and a Power BI report.

- **Live report:** a public, anonymized version of the final report: https://claude.ai/artifact/14xXeyqHpLHR6U8bqxAkqz
- **Tools:** Python (pandas, scikit-learn, NLTK, Yellowbrick, matplotlib, seaborn), R (dplyr, ggplot2, tidytext, topicmodels), Power BI (Power Query, DAX), OpenRouter LLM API

## The questions

1. **Billing.** How much logged time actually reaches an invoice, how far realised rates fall below list rates, and which clients and years drive revenue.
2. **Work content.** What consultants spend their time on, based on the free-text notes on each entry, which had never been analysed.
3. **Automation.** Whether short notes such as "Arrange privs, review SoW" can be turned into invoice text a client understands.

## Approach

```mermaid
flowchart LR
    A[Raw timesheet export<br/>FY19-FY25] --> B[xnFormatting.py<br/>clean and flag rows]
    B --> C[Final dataset]
    C --> D[xn.py / xnEdaInR.R<br/>billing metrics and charts]
    C --> E[nlp.py / nlp.R<br/>text mining on Summary Notes]
    C --> F[openrouter_invoice_descriptions.py<br/>LLM invoice text]
    D --> G[Power BI report<br/>powerbi/]
    E --> G
```

### 1. Cleaning the export (`xnFormatting.py`)

The export was built for printing, not analysis:

- **Billing status** wasn't a column. It was printed as a separate label row ("Billable", "Non Billable") under each entry.
- **Yearly "Grand Totals:" rows** sat inside the data.
- **Text fields** carried bullet symbols and stray characters.

The cleaning script:

1. Walks the sheet row by row and skips the label rows.
2. Keeps only rows that hold real entry data.
3. Reads the label under each entry to create a `Bill` column.
4. Strips bullets and extra whitespace.

The final dataset adds `Client_Name` and `Fiscal_Year` and has 20,698 rows and 15 columns.

Five "Grand Totals:" rows (FY19–FY23) are removed before any metric is computed. Each one equals the sum of that year's entries to within a few cents, so keeping them would count those years twice. That leaves **20,693 time entries across 502 projects**.

### 2. Billing metrics (`xn.py`, `xnEdaInR.R`)

The same metrics are built in Python (pandas) and R (dplyr), so each implementation checks the other.

| Metric | Formula | Meaning |
|---|---|---|
| Billing efficiency | 100 × Billed Hours ÷ Billable Hours | Share of billable time that reached an invoice |
| Revenue per billed hour | Amount Billed ÷ Billed Hours | Realised rate |
| Effective rate vs list | 100 × realised rate ÷ Hourly Billing Rate | How far realised rates fall below list |
| Extended-to-revenue gap | Extended Price − Amount Billed | Discount or write-off in dollars |
| Gap % | 100 × gap ÷ Extended Price | Discount as a share of list value |

Each metric is computed per entry, then again per **client and fiscal year** from summed hours and dollars, so large engagements weigh more than short entries. The average list rate per client and year is weighted by billed hours.

### 3. Visual analysis

The charts are drawn in matplotlib, seaborn and Yellowbrick (`xn.py`, `EDA.ipynb`), with ggplot2 equivalents in `xnEdaInR.R`:

- Projects (time entries) by fiscal year.
- Correlation matrix of the client-year metrics.
- Billing efficiency below 95% by client, one chart per year, with an 80% reference line.
- Clients billed above 100% efficiency in FY22.
- Gap % by client for each year, and the average gap by year.
- Top 20 clients by revenue.

### 4. Text mining the work notes (`nlp.py`, `NLP.ipynb`, `nlp.R`)

The 20,209 non-empty `Summary Notes` cells are treated as documents.

1. **Profile:** sentence, word and character counts, and the top raw tokens.
2. **Preprocess:** NLTK tokenizer, lowercasing, alphabetic tokens only, NLTK English stopwords removed, WordNet lemmatizer. Vocabulary falls from 8,764 to about 7,000 unique words.
3. **Encode:** bag of words, and TF-IDF limited to 1,000 features.
4. **Embeddings:** GloVe 6B 50-dimensional vectors, to explore the nearest neighbours of key terms.
5. **Cluster:** K-Means on TF-IDF. k is chosen with Yellowbrick's elbow method over k = 2–11, then checked with silhouette analysis.
6. **Topics:** LDA on a document-term matrix, with 7 topics in Python and 5 in R. Each note is assigned its dominant topic.

`powerbi/nlp_export.py` reruns the same pipeline and writes the results as CSV files. The rerun reproduces the figures in the final presentation: raw counts match exactly, and the cleaned vocabulary differs by 5 words because of newer NLTK word lists.

### 5. LLM invoice descriptions (`openrouter_invoice_descriptions.py`)

For each entry, the script sends the billable hours and summary notes to `openai/gpt-oss-20b` through OpenRouter. It asks for one sentence explaining why the task took that long, in language a client understands. It is built to run unattended over thousands of rows:

- **Deduplication:** identical (hours, notes) pairs are sent once, and the answer is applied to every matching row.
- **Concurrency:** a thread pool with a semaphore caps the calls in flight.
- **Retries:** it honours `Retry-After` on HTTP 429, uses exponential backoff for rate limits, server errors and network errors, and retries each row on top of that.
- **Checkpoints:** progress is saved every 500 rows, and a rerun resumes from the last saved output.
- **Secrets:** the API key comes from `.env`, which is git-ignored.
- **Test runs:** `--limit N` processes only N unique prompts.

### 6. Power BI report (`powerbi/`)

The final report rebuilds everything in Power BI as four pages:

1. **Billing overview:** KPIs, projects by year, billable hours by year, average gap by year and top clients.
2. **What the notes say:** top words before and after cleaning, and TF-IDF terms.
3. **Clusters and topics:** elbow, silhouette, cluster terms, LDA topics and notes per topic.
4. **About this report:** method, definitions and data checks.

[powerbi/README.md](powerbi/README.md) has the Power Query code, DAX measures and a visual-by-visual build guide.

## Key findings

**Billing**
- **FY25 was the busiest year on record.** Billable hours rose 64% over FY24, and time entries grew from about 2,000 a year in FY19–FY20 to 4,292 in FY25.
- **Revenue is concentrated.** The top 20 clients bring in 72.8% of all revenue, and the two largest bring in about 10% each.
- **Discounting is rare.** In most client-years, revenue equals list value. The average client-level gap peaked at 12.1% in FY20 and was lowest at 0.5% in FY22.

**Work notes**
- **Coordination dominates the notes.** "Meeting", "project" and "call" have the highest TF-IDF weight, followed by review, email and status. Technical work (migration, testing, configuration) comes next.
- **Seven clusters is a soft choice.** The elbow rule picks k = 7, but the curve has no sharp bend. Average silhouette is about 0.02, and one loose cluster holds 57% of notes: short, generic entries. The other six each centre on one theme.
- **LDA finds seven work themes:** device deployment and Intune policy, account and AD issues, weekly status and migration updates (the largest), meeting prep and follow-ups, requirements and security reviews, server migration, and project planning (the smallest).

## Repository structure

```text
xnFormatting.py                     Clean the raw export, add the Bill column
xn.py, EDA.ipynb                    Billing metrics and charts (Python)
xnEdaInR.R                          Billing metrics and charts (R)
nlp.py, NLP.ipynb                   Text mining: TF-IDF, GloVe, K-Means, LDA (Python)
nlp.R                               Text mining: tidytext, GloVe, LDA (R)
openrouter_invoice_descriptions.py  LLM invoice descriptions via OpenRouter
analysis_report.md                  Written walkthrough of the R scripts
powerbi/                            Power BI kit: NLP export script, Power Query, DAX, build guide
dataset/                            Client data (git-ignored, not in this repo)
data/                               GloVe embeddings (git-ignored, optional)
```

## Running it

**Python 3.9+**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas openpyxl matplotlib seaborn scikit-learn yellowbrick nltk scipy requests tqdm
```

**R 4.x**

```r
install.packages(c("readxl", "dplyr", "tidyr", "ggplot2", "scales", "skimr", "lubridate",
                   "tidyverse", "tidytext", "tokenizers", "textstem", "text2vec",
                   "topicmodels", "broom", "data.table"))
```

**Order**

1. Put the client files in `dataset/`. For the optional GloVe step, put `glove.6B.50d.txt` in `data/` (download it from https://nlp.stanford.edu/projects/glove/).
2. `python xnFormatting.py` cleans the raw export.
3. `python xn.py` (or `Rscript xnEdaInR.R`) computes the billing metrics and charts.
4. `python nlp.py` (or `Rscript nlp.R`) runs the text mining. The first run downloads NLTK data.
5. Optionally, put `OPENROUTER_API_KEY=...` in `.env`, then run `python openrouter_invoice_descriptions.py --limit 50` for a test batch.
6. `python powerbi/nlp_export.py "dataset/FY19_to_FY25_Final 2(Sheet1).csv" powerbi/data`, then follow [powerbi/README.md](powerbi/README.md).

`xn.py`, `xnEdaInR.R` and `nlp.py` read an absolute path (`D:/Projects/xn-project/dataset/FY19_to_FY25_Final.xlsx`). Change it to match your machine.

## Data and privacy

The timesheet data belongs to the sponsor and is not in this repository: `dataset/` and every generated data folder are git-ignored. The live report uses an anonymized copy, with clients and projects replaced by ranked IDs and no staff names or note text. The figures in this README are counts and percentages only.

## Known limitations

- **The cleaner strips every hyphen.** It applies to all columns, so it can drop minus signs and alter dates and hyphenated words. It should run only on leading bullets in text columns.
- **The `Bill` flag is unreliable.** In the final dataset it reads "Non Billable" on every row, so the billable/non-billable split can't be used.
- **`projects_total` counts time entries.** Distinct projects are counted separately.
- **`xn.py` keeps the Grand Totals rows,** so its FY19–FY23 aggregates double-count those years. The Power BI report and `powerbi/nlp_export.py` remove them.
- **Python and R topics aren't comparable.** The Python and R LDA models use different topic counts (7 vs 5) and different input files.
- **Paths are hard-coded** instead of read from configuration.
