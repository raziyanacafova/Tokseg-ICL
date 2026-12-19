# Local data copies (smoke test only)

The real experiments load the datasets from the Hugging Face Hub (`nyu-mll/glue` sst2, `fancyzhx/ag_news`) and from the repository of Todd et al. (antonym, country-capital). These small copies are only used by `scripts/smoke_test.py` and the unit tests, so they can run offline.

- `antonym.json`, `country-capital.json`: from https://github.com/ericwtodd/function_vectors (dataset_files/abstractive)
- `ag_test.csv`: AG-News test split (Zhang et al., 2015), CSV copy from https://github.com/mhjabreel/CharCnn_Keras
- `sst2_train.tsv`, `sst2_dev.tsv`: lower-cased SST-2 copy from https://github.com/clairett/pytorch-sentiment-classification
