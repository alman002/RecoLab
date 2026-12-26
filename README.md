# RecoLab — Explainable Movie Recommendation Lab

**Discover films, understand the recommendation, and compare ranking algorithms.**

RecoLab is a local-first machine learning portfolio project. Pick movies you like, explore personalized suggestions, see the evidence behind each suggestion, and open the matching title on IMDb. The evaluation panel compares a hybrid recommender against a popularity baseline on a strict chronological holdout.

**Python · NumPy · MovieLens · local HTTP API · responsive vanilla JavaScript**

[![Tests](https://github.com/alman002/RecoLab/actions/workflows/ci.yml/badge.svg)](https://github.com/alman002/RecoLab/actions/workflows/ci.yml)

![Actual MovieLens holdout results: 32.1% baseline vs 53.6% hybrid Hit Rate@10 (28 eligible users)](docs/benchmark.svg)

## Why it is useful

- **For a viewer:** explore movies by preference instead of a generic popularity list; understand the reason for each result and follow its IMDb link.
- **For an ML engineer:** inspect a lightweight ranking pipeline with reproducible held-out Hit Rate, NDCG and Recall, without treating a model score as a probability.
- **For an applied ML portfolio:** demonstrate data loading, feature construction, explainability, API integration, a usable frontend, tests and documented trade-offs in one project.

## Features

- Search the MovieLens catalog by title; build an anonymous, browser-session preference profile by selecting films.
- Open movie detail pages on IMDb directly from search and recommendation cards using the MovieLens links.csv mapping; optional links are absent for unmatched data.
- Explainable hybrid ranking based on collaborative evidence from historical ratings, genre similarity and a popularity component (55% collaborative co-like cosine, 35% genre cosine, 10% popularity).
- Compare a simple popularity baseline and the hybrid approach using held-out, chronological user interactions.
- Serve the interactive application locally without an external AI service, account or API key.

The reported score is an affinity/ranking score, **not** an IMDb rating, a probability, rating prediction or guarantee that you will like a movie. The application does not stream films or provide current streaming availability.

## Architecture

```mermaid
flowchart LR
    A["MovieLens ZIP: movies, ratings, links"] --> B["NumPy: co-like, genre, popularity features"]
    B --> C["Hybrid ranker + popularity baseline"]
    A --> D["Global chronological split"]
    D --> E["Held-out HR/NDCG/Recall@K"]
    C --> F["Local JSON HTTP API"]
    E --> F
    F --> G["Browser: search, picks, suggestions, evidence"]
    G --> H["IMDb title link (external)"]
```

The model combines normalized user co-like and genre vectors with log-scaled popularity. Inference uses the selected titles and filters them from the result set. A separate temporal evaluation builds both rankers on training ratings only.

## Run locally (macOS / Linux)

Python 3.10+ and NumPy 2.x. From the project directory:

```bash
chmod +x run.sh
./run.sh
```

The launcher creates or reuses an isolated virtual environment, installs the requirements if needed and uses the MovieLens latest-small archive in `data/ml.zip`. Open http://127.0.0.1:8766 in your browser once the address appears in the terminal. Stop with Ctrl+C. The server is loopback-only; it is not a production internet service.

When starting from a fresh clone, the dataset is downloaded separately from the official GroupLens host. If automatic download fails, download [MovieLens latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) and save the ZIP as `data/ml.zip`. Do not commit the archive or the virtual environment.

## IMDb linking

IMDb title identifiers come from MovieLens links.csv. RecoLab constructs direct title links for matched films; it does not request IMDb content, display its ratings or posters, scrape IMDb, or imply endorsement. Links open separately; clicking them requires internet. See [IMDb linking guidelines](https://help.imdb.com/article/imdb/general-information/how-do-i-link-to-a-specific-page-on-your-site/GTRTF6K8UA9JP9QQ). For separate data integration, consult [IMDb non-commercial datasets](https://data.imdb.com/non-commercial-datasets/) and the [applicable conditions](https://help.imdb.com/article/imdb/general-information/can-i-use-imdb-data-in-my-software/G5JTRESSHJBBHTGX).

## Evaluation

The evaluation uses historical ratings as implicit positive feedback where appropriate. Training and held-out interactions are separated by a single global chronological cutoff (approximately 80% train / 20% test, with tied timestamps kept together). Eligible users have a profile of up to five recent liked training films and at least one relevant held-out film. For both models, recommendations exclude the user's training interactions and use the same candidate catalog and evaluation users. Popularity features and collaborative representations are computed only from training interactions during evaluation. The model ranks films rather than estimating a probability of preference.

- **Hit rate@K:** proportion of eligible test users with at least one held-out relevant film in the top K.
- **NDCG@K:** rewards relevant films ranked higher, and is zero when none appear in the top K.
- **Recall@K:** fraction of each eligible user’s relevant held-out films recovered in the top K, averaged across users.
Actual numbers are displayed in the app's evaluation section after computation. The dataset and hold-out protocol are part of those results.

### Measured result (MovieLens latest-small)

One run with 80,668 training ratings, 20,168 test ratings and **28 eligible returning users** at K=10:

| Method | Hit rate@10 | NDCG@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| Popularity | 0.3214 | 0.0970 | 0.0384 |
| Hybrid | 0.5357 | 0.1323 | 0.0527 |

The exact machine-readable output is included in [benchmark.json](benchmark.json). The improvement is a descriptive result for this single small evaluation cohort, not a statistical claim or evidence of production quality. Many users do not span the global time cutoff; the cohort is not representative of all 610 users. The movie catalog is treated as available in the experiment, not reconstructed point-in-time from historical release data.

The MovieLens latest-small dataset is an educational/development dataset, not a fixed benchmark for generalizable research claims. Offline results cannot establish performance for new users, production traffic, or current releases. Historical user ratings, popularity bias, sparse items, genre coarseness and temporal drift are material limitations.

## Data & attribution

MovieLens latest-small (GroupLens): https://grouplens.org/datasets/movielens/

Dataset readme and terms: https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html

Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. https://doi.org/10.1145/2827872

Data is provided separately under the GroupLens terms. It is not covered by this project's code license. This project is an educational/portfolio demo; commercial or revenue-bearing use of the dataset requires the appropriate permission. Do not claim endorsement or redistribute source data as part of the project.

## API

- GET `/api/movies?q=matrix&limit=30` — search, with optional imdb_url.
- POST `/api/recommend` with JSON `{"movie_ids":[2571],"limit":10}` — ranked results, evidence-based explanations and optional imdb_url.
- GET `/api/metrics` — benchmark metadata and metrics.

## Reproduce the evaluation and tests

Reproduce the exact evaluation (uses the pinned official archive, downloads it only if absent):

```bash
./run.sh --check
```

Run the deterministic synthetic tests (no network or dataset download):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover parsing, cold start, search, ranking, explanations, strict chronological split, metrics, optional IMDb links, HTTP integration and local request security. GitHub Actions runs the same test suite on every push and pull request for this repository.

## Ограничения и запуск (RU)

RecoLab — локальная ML-система рекомендаций фильмов. Добавьте любимые фильмы, получите подборку с объяснением и откройте соответствующую страницу IMDb. Балл модели — относительная оценка сходства, не рейтинг IMDb и не вероятность. Для запуска выполните `./run.sh`, затем откройте http://127.0.0.1:8766. Подходит для учебного и портфолио-проекта; результаты получены на небольшой тестовой группе (28 пользователей) и не являются оценкой промышленной модели.

Code licensed under the repository's MIT LICENSE; MovieLens data is subject to separate terms. Raw dataset, generated caches, logs and environments remain outside version control.
