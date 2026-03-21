# The AI Reproducibility Index: Ranking Venues, Countries and Institutions by Reproducibility

![System Diagram](images/system_diagram.png "System Diagram")

### 1. Paper Pre-processing 

1. Website Scraper : [ai_paper_downloader](https://github.com/kevincoakley/ai_paper_downloader)
2. PDF to Text : [pdf_to_text](https://github.com/kevincoakley/pdf_to_text)

### 2. Prompt Optimization

1. See "The embrace of open science: An analysis of a decade of AI research and 56 800 conference papers" : [paper under review] [code](https://github.com/kevincoakley/the-embrace-of-open-science)

### 3. LLM Evaluation

1. See reproducibilityindex-ai-eval/README.md
2. Google Vertex Batch Inference was used for inference instead of the on-demand API

### 4. Generalisation Evaluation

1. See "The embrace of open science: An analysis of a decade of AI research and 56 800 conference papers" : [paper under review] [code](https://github.com/kevincoakley/the-embrace-of-open-science)

### 5. Extract, Transform, and Load

1. See reproducibilityindex-ai-etl/README.md

### 6. Website

[AI Reproducibility Index](https://reproducibilityindex.ai)

## Data

1. The papers in text and PDF format are available upon request or can be downloaded and converted from Paper Pre-processing steps #1 and #2.

## Results

### Author Evaluation Results

1. The results are saved by run in reproducibilityindex-ai-eval/batch/authors-evaluation/
2. The email addresses have been removed for privacy reasons

### Paper Evaluation Results

1. The results are saved by run in reproducibilityindex-ai-etl/runs/
2. The email addresses have been removed for privacy reasons

## Figures

1. See reproducibilityindex-ai-analysis/ for the Jupyter Notebooks used to generate the figures in the paper.
