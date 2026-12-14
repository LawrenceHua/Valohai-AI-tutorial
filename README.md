# Valohai-AI-tutorial

Status: Tutorial snapshot (last change on `main` before this review: 2025-06-06, commit `b8d8041`; last reviewed: 2026-12-14). No CI workflows or automated test suite are committed.

Minimal two-step Valohai ML workflow tutorial for movie recommendations (`valohai.yaml`, `jupyter/scipy-notebook`):
- `load_data.py` reads the bundled 10-row `sample_movie_ratings.csv` (`user_id,movie_id,rating,timestamp`) with `pandas` and writes `/valohai/outputs/data.csv`.
- `train_model.py` loads `/valohai/inputs/data.csv/data.csv`, fits a `scikit-learn` `NearestNeighbors(n_neighbors=5, algorithm='auto')` model on `['user_id', 'movie_id']`, pickles `/valohai/outputs/model.pkl`, and queries `[[1, 10]]`.

Companion Medium write-up (automated `curl`/`urllib` requests returned `HTTP 403` from Medium's Cloudflare edge on 2026-12-14; browser access not verified):
https://medium.com/@lhua_806/streamlining-machine-learning-workflows-with-valohai-a-mini-tutorial-for-movie-recommendations-0c09d9851e97
