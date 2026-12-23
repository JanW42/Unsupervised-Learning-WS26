# Description of documents

## Project introduction

This project applies unsupervised learning to 3,839 historical petitions addressed to Pope Pius XII and Vatican officials. We use text mining, embeddings and clustering to explore what petitioners asked for, how their requests changed over time, and which letters concern the same case.

<table>
  <tr>
    <td width="50%"><a href="src/PP1.png"><img src="src/PP1.png" alt="Unsupervised Learning interim presentation, winter semester 2026/27"></a></td>
    <td width="50%"><a href="src/PP2.png"><img src="src/PP2.png" alt="Historical context and archival research behind the petitions"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="src/PP3.png"><img src="src/PP3.png" alt="Corpus overview showing dates, languages, text length and missing metadata"></a></td>
    <td width="50%"><a href="src/PP4.png"><img src="src/PP4.png" alt="Comparison of letter similarities using TF-IDF, GloVe and Harrier embeddings"></a></td>
  </tr>
</table>

## First findings

### Corpus and language

The corpus contains 3,839 petition letters. Using the first year in each title, the largest group is from 1940 (1,251 letters). August 1940 has the most letters with a valid exact title date (148). The structured date fields provide a date for only 11 letters. [Descriptive analysis](notebooks/01_descriptive_analysis_rawdata.ipynb)

![Monthly letter counts for the middle 99% of valid exact title dates, with a peak in August 1940](src/letters-over-time.png)

The text-mining pipeline separates the original transcription from translations and editorial notes in `text_body`. Among 693 letters with a translation and a known non-German original language, automatic language detection agrees with the edition for 35.5% using `raw_text` and 93.9% using the transcription alone. [Text mining](notebooks/04_text_mining.ipynb)

### How requests changed over time

Year-specific TF-IDF keywords and LDA topic proportions show a shift from racial laws in 1938–39 to Brazilian visas in 1940–41 and deportation and camps from 1942. The mean LDA topic proportion for Brazilian visas peaks at 33% in 1940, while the camp topic rises from 5% in 1938 to 21% in 1943. Both analyses use unchecked machine-generated English summaries and request fields. The final years have smaller samples (117 letters in 1944 and 41 in 1945). [Text mining](notebooks/04_text_mining.ipynb)

![Heatmap of mean LDA topic proportions for each year from 1938 to 1945](src/lda-topics-by-year.png)

### Finding letters from the same case

Among the 2,433 letters that share a historian-assigned case with another letter, the five nearest neighbours include a letter from the same case for 67% with TF-IDF on the original transcription, 57% with TF-IDF on the machine-generated English text, 47% with Harrier embeddings of `raw_text`, and 24% with averaged GloVe vectors. [Text mining](notebooks/04_text_mining.ipynb)

![Top-five same-case retrieval rates and share of neighbours in another language for four text representations](src/letter-neighbour-comparison.png)

### Harrier embeddings and clustering

The 3D t-SNE view contains 3,837 unique embeddings after collapsing identical cleaned texts. In the selected projection (perplexity 10, seed 42), 82.5% of the 30 nearest neighbours share the same recorded language group on average, with missing main languages grouped as unknown. The mean Jaccard similarity of the 10-neighbour sets is about 0.48 for each of the two alternate seeds compared with seed 42. [t-SNE notebook](notebooks/03_tsne_visualization.ipynb) · [Interactive 3D view](output/embeddings/tsne_3d.html)

![Three two-dimensional views of the 3D Harrier t-SNE projection, coloured by recorded language group](src/harrier-language-tsne.png)

The request clustering uses 3,791 unique embeddings from 3,792 letters with at least 20 words in the letter body. In the saved notebook run, K-means with eight clusters after language centring and PCA has little association with the recorded language (adjusted mutual information 0.014). The similarity of extracted requests on the validation set is 0.0057 above the permutation baseline. Six clusters are more stable under subsampling (adjusted Rand index 0.95 versus 0.67), and the median agreement with the eight-cluster reference over 10,000 single-initialisation runs is 0.668. These results support treating the request groups as exploratory. [Clustering notebook](notebooks/00_getting_started.ipynb)

![t-SNE of the filtered letters coloured by eight request clusters, with missing extracted requests shown in grey](src/harrier-request-clusters.png)

In the K-means diagnostics, the elbow is at `k = 6`. Silhouette and Dunn both peak at `k = 2` in the saved notebook run. The silhouette at `k = 8` is 0.044. [Clustering notebook](notebooks/00_getting_started.ipynb)

![K-means inertia, silhouette and Dunn curves across cluster counts, with the elbow and score peaks marked](src/kmeans-k-diagnostics.png)

[Variation across 10,000 initialisations](src/kmeans-seed-spread.png)


### Column List documents_rawdata.csv

All the attributes were added manually by historians. This is real-life data, so it may contain missing values, typos, or different spellings. 

| # | Column Name | Description |
|---|-------------|-------------|
| 1 | `id` | Document ID |
| 2 | `abstract` | Editorial notes of a document |
| 3 | `analysis` | Analysis category of a document (who did the petitioner ask for A1: him/herself, A2: family) |
| 4 | `attachment_ids` | Describes with which documents (IDs) this document was sent as an attachment. |
| 5 | `cases` | Cases (individual fates) to which the document belongs |
| 6 | `doc_type` | Document type, there is always exactly one (in this subset filtered to letters only) e.g. letter (Brief), note |
| 7 | `doc_class` | Document class e.g. final version (Final), letter (Brief), draft (Entwurf), translation (Übersetzung) |
| 8 | `doc_style` | Document style e.g. handwritten (Handschriftlich), typewritten (Maschinenschriftlich) |
| 9 | `organisation_ids` | All organisations, institutions etc. mentioned in the documents |
| 10 | `person_ids` | All persons mentioned in the documents |
| 11 | `place_ids` | All places that are mentioned or linked in the document. |
| 12 | `author_id` | Organisation or person who wrote the document. Contains a person or organisation ID, e.g. P00232, I29392  |
| 13 | `date_when` | Exact date |
| 14 | `date_not_before` | Estimate (earliest possible date) |
| 15 | `date_not_after` | Estimate (latest possible date) |
| 16 | `creation_location` | Place where the document was written.
| 17 | `archive_location` | Location of the archive, place ID from the place register |
| 18 | `archive_iso_code` | ISO country codes |
| 19 | `archive_protno` | The different protocol numbers of the document. There are five different types, which can appear once or several times on a document. Documents without a number are marked as without protocol number ([Ohne Protokollnummer]) |
| 20 | `signature_archive` | Name of the archive |
| 21 | `signature_repository` | Holdings (collection) of the archive |
| 22 | `signature_file` | Specific file with folio reference of the document |
| 23 | `main_language` | Main language of a document; if there is only one language, it is automatically the main language. Values are German language names, e.g. German (Deutsch), Italian (Italienisch), French (Französisch) |
| 24 | `languages` | All other languages, e.g. in marginal notes. Values are German language names, e.g. Italian (Italienisch), German (Deutsch) |
| 25 | `raw_text` | The text body without HTML markers|
| 26 | `title` | Title of document: Bittschreiben, <sender> to (an) <recipient>, <date>
| 27 | `text_body` | The text body with HTML markers|

## Notebooks and outputs

- `notebooks/01_descriptive_analysis_rawdata.ipynb` – descriptive analysis of the raw data (missing values, uniqueness, dates, languages, text statistics).
- `notebooks/02_embedding_preparation.ipynb` – embeds `raw_text` with the Harrier 27B embedding model (multilingual, Q8_0 via `llama-server --embeddings`): cleaning, duplicate-text groups, pre-flight checks (exact token counts, server batch size), the embedding run and a top-5 neighbourhood analysis. Needs a running `llama-server` whose `--ubatch-size` holds the longest text (command in the notebook header).
- `notebooks/03_tsne_visualization.ipynb` – projects the embedding matrix with 3D t-SNE (perplexity grid + seed stability check, structure scored via silhouette / Davies-Bouldin / language purity), colours points by language and year with full tooltips, and exports the interactive plot to `tsne_3d.html` (methodology: `docs/tsne_method.md`).
- `notebooks/04_text_mining.ipynb` – applies the methods of the text-mining lecture to the whole corpus: preprocessing, language detection, bag-of-words and n-grams, Zipf's law, TF-IDF, text similarity (cosine, Jaccard, Levenshtein), LDA topics, NER and GloVe word embeddings, with seaborn charts of the key results. It first splits `text_body` into the letter itself, the edition's German translation and the editorial notes (`raw_text` contains all three), and uses the historians' case IDs, person/place tags and `sic` marks as references. Needs the spaCy models listed in the notebook header; the spaCy results are cached in `output/text_mining/cache/` (not versioned).

Once the embedding run (section 5 of notebook 02) has been executed, results are written to `output/embeddings/`:

| File | Content |
|---|---|
| `embeddings.npy` | L2-normalised embedding matrix, one row per unique text |
| `documents.csv` | all documents incl. `text_id` (row index into `embeddings.npy`) |
| `unique_texts.csv` | one row per unique text incl. all document IDs sharing it and its token count |
| `metadata.json` | model, quantization, server build, dimension and the cleaning rules used |
| `top_neighbours.csv` | the 5 most similar documents per document (cosine similarity) |
| `tsne_3d.csv` | 3D t-SNE coordinates plus per-text metadata (title, year, language, doc IDs) |
| `tsne_3d.html` | interactive 3D scatter (Plotly), coloured by language and by year, with tooltips |
| `tsne_3d_projection.png` | static 2D projections of the 3D t-SNE, coloured by language |
| `tsne_metadata.json` | t-SNE parameters, per-run metrics and the selection rationale |

| `cache/` | one `.npy` per embedded text, so an interrupted run resumes; not versioned |


### Column List documents_enriched.csv

All attributes are retrieved from the raw text using named entity recognition (NER) and large language models.

| # | Column Name | Description |
|---|-------------|-------------|
| 1 | `id` | Document ID, links to `documents_rawdata.csv` |
| 2 | `date_extracted_from_text` | Date of the document as found in the text, usually in the format DD.MM.YYYY (e.g. 08.02.1940). Some entries are only a year (e.g. 1940) or contain notes (e.g. 15 Adar 5699 (approx. 06.03.1939)) |
| 3 | `location_extracted_from_text` | Place where the document was written, as found in the text. Free text, so the same place can appear in different spellings (e.g. Roma, Rome, Roma, Italy) |
| 4 | `what_is_requested` | What the petitioner asks for, e.g. a visa, financial aid, release from internment |
| 5 | `reason_of_request` | Why / in what context the petitioner makes the request, i.e. the personal situation described in the letter |
| 6 | `reason_for_persecution` | Reason why the person concerned is persecuted, e.g. Racial persecution (Jewish origin), Political persecution. Free text. Empty for about a third of the documents |
| 7 | `summary_keywords` | Comma-separated keywords describing the document (about 6 per document), e.g. emigration, Brazil, entry visa |
| 8 | `petitioner` | Name (and sometimes role) of the person or group who wrote the petition |
| 9 | `for_whom_is_requested` | Person(s) the request is made for, e.g. himself, his family, a named third person |
| 10 | `recipient` | Person or office the letter is addressed to, e.g. Pope Pius XII, Cardinal Luigi Maglione. Free text, so the same recipient can appear in different spellings |


### Column List documents_summaries.csv

The summaries are generated by a language model (GPT-4o) and haven't been checked.

| # | Column Name | Description |
|---|-------------|-------------|
| 1 | `id` | Document ID, links to `documents_rawdata.csv` |
| 2 | `gpt4o_summary` | One-sentence summary of the document (about 28 words), generated with GPT-4o |
