# reproducibilityindex-ai-eval

## Before you start


### 1. Create Python environment using [uv](https://github.com/astral-sh/uv)

Sync the environment:

    uv sync


## Evaluate the manually annotated datasets

Evaluate the prompt optimization dataset papers:

    uv run python -m evaluate_papers --config config_ollama.yaml --papers datasets/prompt_optimization/paper_list.yaml  --papers-path datasets/prompt_optimization/txt --evaluate datasets/prompt_optimization/evaluations.json

Evaluate the evaluation dataset papers:

    uv run python -m evaluate_papers --config config_ollama.yaml --papers datasets/evaluation/paper_list.yaml  --papers-path datasets/evaluation/txt --evaluate datasets/evaluation/evaluations.json


## Evaluate new papers

    uv run python -m evaluate_papers --config config_ollama.yaml --papers paper_lists/paper_list.yaml --papers-path papers/txt/ --results-filename results.json


## Batch evaluation

Create and Update Config:

    cp config_examples/config_gemini_batch.yaml config_gemini_batch_conference_year.yaml

Create Batch Files:

    uv run python -m evaluate_papers --config config_gemini_batch_conference_year.yaml --papers paper_lists/RUN-ID/conference_year.yaml --papers-path papers/conference/year

Schedule Batch Files:

    cd batch
    uv run schedule_batch.py --config config_gemini_batch_conference_year.yaml

Download the Completed Batch Predictions:

    cd batch
    uv run download_batch_results.py --config config_gemini_batch_conference_year.yaml

Convert the Batch Predictions to Results Format:

    cd batch
    uv run convert_batch_to_results.py --batch-output conference_year_predictions.jsonl --results-filename conference_year.json --prompt ../prompt.txt --questions ../questions.yaml --papers-list-csv ../paper_lists/RUN-ID/conference_year.csv



## Google Gemini Vertex Login

gcloud auth list
gcloud auth login <account_email>
gcloud auth application-default login --scopes=https://www.googleapis.com/auth/cloud-platform
gcloud config set project <project_id>
