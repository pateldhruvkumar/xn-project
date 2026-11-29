// Power Query (M) for the Steeves and Associates Power BI report.
// Each block below is one query. In Power BI Desktop: Home > Transform data > New Source >
// Blank Query, open Advanced Editor, paste the block, then rename the query to the name in
// its header. Create RepoFolder first: every other query uses it.


// ===== RepoFolder (parameter) =====
// Or create it with Home > Manage Parameters > New (Type: Text). Keep the trailing backslash.
"D:\github\xn-project\" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]


// ===== Timesheet =====
// Client export, minus the 5 "Grand Totals:" rows (they repeat each year's sum for FY19-FY23).
let
    Source   = Csv.Document(
                   File.Contents(RepoFolder & "dataset\FY19_to_FY25_Final 2(Sheet1).csv"),
                   [Delimiter = ",", Columns = 15, Encoding = 1252, QuoteStyle = QuoteStyle.Csv]),
    Headers  = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    NoTotals = Table.SelectRows(Headers, each Text.Trim([Project Name]) <> "Grand Totals:"),
    Typed    = Table.TransformColumnTypes(NoTotals, {
                   {"Billable Hours", type number}, {"Billed Hours", type number},
                   {"Hourly Billing Rate", type number}, {"Extended Price", type number},
                   {"Amount Billed", type number}}, "en-US"),
    NoErrors = Table.ReplaceErrorValues(Typed, {
                   {"Billable Hours", null}, {"Billed Hours", null}, {"Hourly Billing Rate", null},
                   {"Extended Price", null}, {"Amount Billed", null}})
in
    NoErrors


// ===== LoadNlp (function) =====
// Reads one CSV written by powerbi/nlp_export.py from powerbi\data\.
(name as text) as table =>
let
    Source  = Csv.Document(
                  File.Contents(RepoFolder & "powerbi\data\" & name & ".csv"),
                  [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Headers


// ===== CorpusStats =====
Table.TransformColumnTypes(LoadNlp("corpus_stats"), {
    {"csv_rows", Int64.Type}, {"documents", Int64.Type},
    {"raw_vocab", Int64.Type}, {"raw_words", Int64.Type}, {"raw_hapax", Int64.Type},
    {"clean_vocab", Int64.Type}, {"clean_words", Int64.Type}, {"clean_hapax", Int64.Type},
    {"elbow_k", Int64.Type}, {"elbow_distortion", type number},
    {"silhouette_avg", type number}, {"lda_topics", Int64.Type}}, "en-US")


// ===== RawTokens =====
Table.TransformColumnTypes(LoadNlp("raw_tokens"),
    {{"rank", Int64.Type}, {"token", type text}, {"count", Int64.Type}}, "en-US")


// ===== CleanTokens =====
Table.TransformColumnTypes(LoadNlp("clean_tokens"),
    {{"rank", Int64.Type}, {"token", type text}, {"count", Int64.Type}}, "en-US")


// ===== TfidfTop =====
Table.TransformColumnTypes(LoadNlp("tfidf_top"),
    {{"rank", Int64.Type}, {"term", type text}, {"tfidf_total", type number}}, "en-US")


// ===== Elbow =====
let
    Typed = Table.TransformColumnTypes(LoadNlp("elbow"),
                {{"k", Int64.Type}, {"distortion", type number}}, "en-US"),
    Flag  = Table.TransformColumns(Typed, {{"is_elbow", each Text.Lower(_) = "true", type logical}})
in
    Flag


// ===== SilhouetteClusters =====
Table.TransformColumnTypes(LoadNlp("silhouette_clusters"), {
    {"cluster", Int64.Type}, {"documents", Int64.Type}, {"mean_silhouette", type number},
    {"negative_share_pct", type number}, {"max", type number}, {"min", type number}}, "en-US")


// ===== SilhouettePoints =====
// One row per document: its silhouette value, sorted high to low within its cluster.
Table.TransformColumnTypes(LoadNlp("silhouette_points"),
    {{"cluster", Int64.Type}, {"point", Int64.Type}, {"silhouette", type number}}, "en-US")


// ===== ClusterTerms =====
Table.TransformColumnTypes(LoadNlp("cluster_terms"), {
    {"cluster", Int64.Type}, {"rank", Int64.Type}, {"term", type text},
    {"weight", type number}, {"documents", Int64.Type}}, "en-US")


// ===== LdaTerms =====
Table.TransformColumnTypes(LoadNlp("lda_terms"),
    {{"topic", Int64.Type}, {"rank", Int64.Type}, {"term", type text}, {"beta", type number}}, "en-US")


// ===== LdaDocs =====
Table.TransformColumnTypes(LoadNlp("lda_docs"),
    {{"topic", Int64.Type}, {"documents", Int64.Type}}, "en-US")


// ===== TopicLabels =====
// Hand-written names for this run's 7 LDA topics (see README). Rename them if you rerun with new data.
let
    Source  = Csv.Document(File.Contents(RepoFolder & "powerbi\topic_labels.csv"),
                  [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Table.TransformColumnTypes(Headers, {{"topic", Int64.Type}, {"label", type text}, {"slide_topic", type text}})


// ===== SlideReference =====
// Figures typed from slides 19-24 of the capstone deck.
let
    Source  = Csv.Document(File.Contents(RepoFolder & "powerbi\slide_reference.csv"),
                  [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Table.TransformColumnTypes(Headers, {
        {"metric", type text}, {"key", type text}, {"slide_value", type number},
        {"slide_text", type text}, {"slide", Int64.Type}}, "en-US")


// ===== NlpCompare =====
// Slide figures beside the rerun figures, for a Table visual.
let
    Stats    = Table.UnpivotOtherColumns(CorpusStats, {}, "key", "rerun"),
    Joined   = Table.NestedJoin(SlideReference, {"key"}, Stats, {"key"}, "Rerun", JoinKind.LeftOuter),
    Expanded = Table.ExpandTableColumn(Joined, "Rerun", {"rerun"}),
    Typed    = Table.TransformColumnTypes(Expanded, {{"rerun", type number}}),
    Diff     = Table.AddColumn(Typed, "difference",
                   each if [slide_value] = null or [rerun] = null then null else [rerun] - [slide_value],
                   type number)
in
    Diff
