# LRTox Dataset

The processed benchmark contains 5,442 manually reviewed Swiss-Prot protein
sequences with 11 binary toxicity annotations.

## Files

| File | Purpose |
|---|---|
| `train.csv` | Training split (3,946 proteins) |
| `validation.csv` | Validation split (988 proteins) |
| `test.csv` | Held-out test split (508 proteins) |
| `test.fasta` | FASTA representation of the test split |
| `all_sequences.csv` | Cleaned sequence-level source table |
| `train_validation.csv` | Combined training and validation records |
| `raw/` | Keyword-specific Swiss-Prot FASTA exports |

The processed CSV files store label columns as `C1` through `C11`. Their fixed
mapping is:

| Internal column | UniProt keyword |
|---|---|
| C1 | KW-0528 |
| C2 | KW-1199 |
| C3 | KW-1213 |
| C4 | KW-0872 |
| C5 | KW-0123 |
| C6 | KW-1217 |
| C7 | KW-1216 |
| C8 | KW-1061 |
| C9 | KW-0260 |
| C10 | KW-0959 |
| C11 | KW-1255 |

Labels are not mutually exclusive. A protein may therefore contain more than
one positive annotation.

The source records were retrieved from UniProtKB/Swiss-Prot. Users redistributing
or extending the dataset should review the current UniProt terms and cite the
UniProt release used for their analysis.
