# Stress Level Classifier

This project builds a text-based machine learning classifier that predicts stress level from short written text.

The target classes are:

- `Low`
- `Medium`
- `High`

## Current final dataset

Use this file for modeling:

```text
data/processed/stress_level_dataset_v2_balanced.csv
```

Final balanced class counts:

| Class | Rows |
|---|---:|
| Low | 1841 |
| Medium | 1841 |
| High | 1841 |
| Total | 5523 |

## Folder structure

```text
Stress-level-classifier-organized/
├── data/
│   ├── raw/
│   │   ├── mentaldistress/
│   │   │   └── MentalDistress.csv
│   │   └── scraped/
│   │       ├── scraped_stackexchange_stress.csv
│   │       └── scraped_stackexchange_stress_v2.csv
│   ├── interim/
│   │   ├── stress_level_dataset_v1.csv
│   │   └── scraped_stackexchange_stress_combined.csv
│   └── processed/
│       ├── scraped_stackexchange_stress_clean.csv
│       ├── stress_level_dataset_v2_combined.csv
│       └── stress_level_dataset_v2_balanced.csv
├── notebooks/
│   ├── 01_scraping_stackexchange.ipynb
│   └── 02_data_inspection_cleaning.ipynb
├── scripts/
│   ├── build_stress_level_dataset.py
│   ├── scrape_stackexchange_stress.py
│   └── merge_stress_datasets.py
├── metadata/
│   ├── label_mapping_rules.csv
│   ├── online_dataset_sources.csv
│   └── stress_level_dataset_template.csv
├── docs/
│   └── README_online_dataset_setup.md
├── reports/
│   ├── phase1/
│   └── figures/
├── models/
├── requirements.txt
└── README.md
```

## File purpose

### `data/raw/`
Original downloaded or scraped data. Do not edit these manually.

### `data/interim/`
Intermediate data created during conversion, merging, or early cleaning.

### `data/processed/`
Cleaned datasets ready for analysis or model training.

### `notebooks/`
Step-by-step notebook workflow.

### `scripts/`
Reusable Python scripts. These are optional because the main workflow can be done with notebooks.

### `metadata/`
Source information, label mapping rules, and dataset template.

### `reports/`
Project report material, figures, and Phase 1 writing.

### `models/`
Later, save trained models here.

## Recommended next notebook

Continue with:

```text
notebooks/03_text_preprocessing_and_models.ipynb
```

This notebook has not been created yet. It will be the next project step.

## Current workflow status

| Stage | Status |
|---|---|
| Online dataset downloaded | Done |
| Label mapping to Low / Medium / High | Done |
| Scraped extra data | Done |
| Cleaned scraped data | Done |
| Merged sources | Done |
| Balanced final dataset | Done |
| Text preprocessing | Next |
| Model training | Next |
