# Movie Sentiment & Topic Dashboard

A Streamlit presentation dashboard for the saved outputs of
`Sentiment_analysis_Project.ipynb`. It summarizes the 1,000-movie sentiment
analysis, compares five sentiment transformers and five topic-embedding models,
and lets presenters inspect the 68 discovered BERTopic groups.

The dashboard uses the notebook's saved results; it does not download or run
transformer models. Upload the `Master_Movie_NLP_Analysis.csv` exported by the
notebook's final cell to enable movie-level filtering and exploration.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`, then deploy.

The checked-in `data/` CSV files contain the aggregate results extracted from
the notebook's cached outputs. Re-run the notebook and replace those CSVs if
you want to present updated model results.
