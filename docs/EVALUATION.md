# Evaluation notes

## Extractive baselines

Historical notebook run on 3,269 processed official BillSum test documents. Methods select three sentences. Values are percentages from the notebook's custom overlap function.

| Method | Unigram overlap recall | Bigram overlap recall | Simplified L proxy |
|---|---:|---:|---:|
| SumBasic | 21.19 | 8.37 | 21.19 |
| LSA | 30.72 | 12.02 | 30.72 |
| TextRank | 46.46 | 24.39 | 46.46 |
| LexRank | 41.33 | 21.06 | 41.33 |
| Luhn | 46.68 | 24.63 | 46.68 |
| TF-IDF | 48.03 | 25.41 | 48.03 |
| LEAD | 11.38 | 4.82 | 11.38 |

The notebook uses sets of lowercase whitespace-delimited words/bigrams and divides by the size of the reference set. Its so-called ROUGE-L is simply copied from the unigram result; it does not compute a longest common subsequence. These are not standard ROUGE F1 and should not be directly compared with the report's abstractive ROUGE scores.

## BERTScore notebook results

| Evaluator | Test documents | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| PEGASUS | 500 loaded | 0.8793 | 0.8940 | 0.8861 |
| LED BillSum (reference-assisted) | 1,000 evaluated | 0.8987 | 0.8817 | 0.8896 |

Both use RoBERTa-large for BERTScore. The PEGASUS evaluator takes the first 500 test records and uses a sentence-aware 1,024-token budget. It concatenates chunk summaries. The LED evaluator takes the first 1,000 records, builds adaptive paragraph chunks with a 10,000-token budget, summarizes locally and selects the top three chunk summaries based on BERTScore against the gold reference. It then generates a final summary from the selected candidates. This selection leaks test reference information into inference, so the score must be explicitly labeled reference-assisted and is not representative of an ordinary live summarizer.

The report records LED BERTScore F1 as 0.8996, conflicting with the notebook's printed 0.8896. The latter is used in the README. The report also gives PEGASUS recall as 0.8945 while the notebook prints 0.8940. No recomputed metrics are claimed. The report-only judicial scores cannot be independently verified from the supplied notebooks.

## Recommended next evaluation

1. Hold out an immutable split and use the same documents for all models.
2. Rank or select chunk summaries without access to gold summaries, then evaluate only final outputs against references.
3. Use a standard ROUGE implementation (unigram, bigram, LCS precision/recall/F1), and report BERTScore configuration.
4. Report sample count, skipped cases, decoding configuration, checkpoint revision and uncertainty.
5. Supplement automatic metrics with source-grounded fact and citation checks by reviewers.
