"""RecoLab: a small, transparent movie recommender built on MovieLens."""
from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    genres: tuple[str, ...]
    imdb_url: str | None = None

    def as_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "genres": list(self.genres),
                "imdb_url": self.imdb_url}


@dataclass(frozen=True)
class Rating:
    user_id: int
    movie_id: int
    rating: float
    timestamp: int


@dataclass(frozen=True)
class Dataset:
    movies: list[Movie]
    ratings: list[Rating]


def _rows(archive: ZipFile, filename: str, *, optional: bool = False):
    matches = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == filename]
    if optional and not matches:
        return
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} in MovieLens archive")
    if archive.getinfo(matches[0]).file_size > 32_000_000:
        raise ValueError(f'{filename} exceeds the supported CSV size.')
    with archive.open(matches[0]) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
        yield from csv.DictReader(text)


def _imdb_links(archive: ZipFile) -> dict[int, str]:
    links = {}
    for row in _rows(archive, 'links.csv', optional=True):
        try:
            movie_id = int(row.get('movieId') or '')
        except ValueError:
            continue
        digits = (row.get('imdbId') or '').strip()
        if not digits.isascii() or not digits.isdigit():
            continue
        digits = digits.lstrip('0')
        if digits:
            links.setdefault(movie_id, 'https://www.imdb.com/title/tt' + digits.zfill(7))
    return links


def load_dataset(path: Path | str) -> Dataset:
    with ZipFile(path) as archive:
        imdb_links = _imdb_links(archive)
        movies = [Movie(int(row['movieId']), row['title'], tuple(
            g for g in row['genres'].split('|') if g and g != '(no genres listed)'),
            imdb_links.get(int(row['movieId'])))
            for row in _rows(archive, 'movies.csv')]
        ratings = [Rating(int(row['userId']), int(row['movieId']), float(row['rating']), int(row['timestamp']))
                   for row in _rows(archive, 'ratings.csv')]
    ids = {m.id for m in movies}
    if not ids or len(ids) != len(movies) or not ratings:
        raise ValueError('The dataset must contain unique films and ratings.')
    if any(r.movie_id not in ids or not 0.5 <= r.rating <= 5 for r in ratings):
        raise ValueError('Invalid movie identifier or rating in dataset.')
    return Dataset(movies, ratings)


def split_ratings(ratings: list[Rating], train_fraction: float = 0.8):
    """Strict global chronological split; tied timestamps stay on one side."""
    if not 0 < train_fraction < 1 or len(ratings) < 2:
        raise ValueError('A chronological split requires at least two ratings and a fraction in (0, 1).')
    ordered = sorted(ratings, key=lambda r: r.timestamp)
    boundary = max(1, min(len(ordered) - 1, int(len(ordered) * train_fraction)))
    cutoff = ordered[boundary].timestamp
    train = [r for r in ordered if r.timestamp < cutoff]
    test = [r for r in ordered if r.timestamp >= cutoff]
    if not train or not test:
        raise ValueError('Not enough distinct timestamps for a strict chronological split.')
    return train, test, cutoff


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)


def _limit(limit: int) -> int:
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('limit must be an integer from 1 to 50.')
    return limit


class Recommender:
    """Rank an unseen catalog using liked-item co-ratings, genres, and popularity.

    The collaborative signal uses only users who rated a film at least 4 stars.
    Genre and collaborative vectors are row-normalized, so their dot products
    are cosine similarities. Every weight is fixed before evaluation.
    """

    COLLAB_WEIGHT = 0.55
    GENRE_WEIGHT = 0.35
    POPULARITY_WEIGHT = 0.10

    def __init__(self, dataset: Dataset, ratings: list[Rating] | None = None):
        self.movies = sorted(dataset.movies, key=lambda movie: movie.id)
        if not self.movies:
            raise ValueError('At least one film is required.')
        self.index = {m.id: i for i, m in enumerate(self.movies)}
        self.ids = np.array([m.id for m in self.movies], dtype=np.int64)
        used = dataset.ratings if ratings is None else ratings
        users = sorted({r.user_id for r in used})
        user_index = {uid: i for i, uid in enumerate(users)}
        liked = np.zeros((len(self.movies), len(users)), dtype=np.float32)
        for r in used:
            if r.rating >= 4:
                liked[self.index[r.movie_id], user_index[r.user_id]] = 1.0
        self.liked_counts = liked.sum(axis=1)
        popularity = np.log1p(self.liked_counts)
        self.popularity = popularity / max(float(popularity.max()), 1e-12)
        self.collab = _unit_rows(liked)
        genres = sorted({g for m in self.movies for g in m.genres})
        genre_index = {g: i for i, g in enumerate(genres)}
        content = np.zeros((len(self.movies), len(genres)), dtype=np.float32)
        for i, m in enumerate(self.movies):
            for g in m.genres:
                content[i, genre_index[g]] = 1.0
        self.content = _unit_rows(content)
        self._search_titles = [m.title.casefold() for m in self.movies]

    def _rank(self, scores: np.ndarray, mask: np.ndarray | None = None) -> list[int]:
        order = np.lexsort((self.ids, -scores))
        return order.tolist() if mask is None else order[~mask[order]].tolist()

    def search(self, query: str = '', limit: int = 30) -> list[dict]:
        _limit(limit)
        if not isinstance(query, str) or len(query) > 160:
            raise ValueError('q must be text up to 160 characters.')
        query = query.strip().casefold()
        candidates = self._rank(self.popularity)
        if query:
            terms = query.split()
            candidates = [i for i in candidates if all(t in self._search_titles[i] for t in terms)]
            candidates.sort(key=lambda i: not self._search_titles[i].startswith(query))
        return [self.movies[i].as_dict() for i in candidates[:limit]]

    def _seed_indices(self, ids: list[int]) -> list[int]:
        if not isinstance(ids, list) or len(ids) > 50:
            raise ValueError('movie_ids must be a list of up to 50 film identifiers.')
        if any(type(m) is not int or m not in self.index for m in ids):
            raise ValueError('movie_ids contains an unknown film identifier.')
        return [self.index[m] for m in dict.fromkeys(ids)]

    def _scores(self, seeds: list[int], mode: str) -> np.ndarray:
        if mode not in ('hybrid', 'popularity'):
            raise ValueError('Unknown ranking mode.')
        if mode == 'popularity' or not seeds:
            return self.popularity.copy()
        collab_profile = self.collab[seeds].mean(axis=0)
        genre_profile = self.content[seeds].mean(axis=0)
        return np.clip(self.COLLAB_WEIGHT * (self.collab @ collab_profile)
                       + self.GENRE_WEIGHT * (self.content @ genre_profile)
                       + self.POPULARITY_WEIGHT * self.popularity, 0, 1)

    def _reason(self, i: int, seeds: list[int], mode: str) -> str:
        no_evidence = 'No positive historical or genre signal; tied at zero.'
        if not seeds or mode == 'popularity':
            if not self.liked_counts[i]:
                return 'No positive historical signal in the popularity baseline; tied at zero.' if seeds else no_evidence
            return f'Popular with MovieLens users ({int(self.liked_counts[i])} ratings of 4+ stars).'
        cs = self.collab[seeds] @ self.collab[i]
        gs = self.content[seeds] @ self.content[i]
        best = int(np.argmax(self.COLLAB_WEIGHT * cs + self.GENRE_WEIGHT * gs))
        seed = seeds[best]
        fragments = []
        overlap = int(np.count_nonzero((self.collab[seed] > 0) & (self.collab[i] > 0)))
        if overlap:
            fragments.append(f'{overlap} MovieLens users liked both films')
        shared_genres = sorted(set(self.movies[seed].genres).intersection(self.movies[i].genres))
        if shared_genres:
            fragments.append('shared genres: ' + ', '.join(shared_genres))
        if not fragments:
            if not self.liked_counts[i]:
                return no_evidence
            return f'Popularity fallback ({int(self.liked_counts[i])} ratings of 4+ stars).'
        return f'Like {self.movies[seed].title}: ' + '; '.join(fragments) + '.'

    def recommend(self, movie_ids: list[int], limit: int = 10, exclude_ids=(), mode: str = 'hybrid') -> list[dict]:
        _limit(limit)
        seeds = self._seed_indices(movie_ids)
        mask = np.zeros(len(self.movies), dtype=bool)
        for i in seeds:
            mask[i] = True
        for m in exclude_ids:
            if m in self.index:
                mask[self.index[m]] = True
        scores = self._scores(seeds, mode)
        return [dict(self.movies[i].as_dict(), score=round(float(scores[i]), 4),
                     reason=self._reason(i, seeds, mode))
                for i in self._rank(scores, mask)[:limit]]


def evaluate(dataset: Dataset, k: int = 10) -> dict:
    """Compare rankings on a global chronological held-out set of liked movies.

    Profiles are the last five positively-rated training films per user. All
    their training-seen films are hidden from recommendations. We evaluate only
    users who have a positive training profile and a relevant held-out film.
    """
    _limit(k)
    train, test, cutoff = split_ratings(dataset.ratings)
    model = Recommender(dataset, train)
    histories: dict[int, list[Rating]] = defaultdict(list)
    candidates: dict[int, set[int]] = defaultdict(set)
    for r in train:
        histories[r.user_id].append(r)
    for r in test:
        if r.rating >= 4:
            candidates[r.user_id].add(r.movie_id)
    totals = {mode: {'hit_rate': 0.0, 'ndcg': 0.0, 'recall': 0.0} for mode in ('popularity', 'hybrid')}
    eligible = 0
    for uid, rel in candidates.items():
        history = histories.get(uid, [])
        seen = {r.movie_id for r in history}
        relevant = rel - seen
        liked = list(dict.fromkeys(r.movie_id for r in reversed(history) if r.rating >= 4))[:5]
        if not liked or not relevant:
            continue
        eligible += 1
        ideal_dcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
        for mode, acc in totals.items():
            results = model.recommend(liked, k, seen, mode)
            matched = [i for i, result in enumerate(results) if result['id'] in relevant]
            acc['hit_rate'] += float(bool(matched))
            acc['recall'] += len(matched) / len(relevant)
            acc['ndcg'] += sum(1 / math.log2(i + 2) for i in matched) / ideal_dcg
    return {'dataset': {'movies': len(dataset.movies), 'ratings': len(dataset.ratings),
                        'users': len({r.user_id for r in dataset.ratings})},
            'split': {'train_ratings': len(train), 'test_ratings': len(test), 'cutoff_timestamp': cutoff,
                      'method': 'global chronological holdout; all train timestamps are earlier than test'},
            'evaluated_users': eligible, 'k': k,
            'models': {name: {metric: round(value / eligible, 6) if eligible else None
                              for metric, value in acc.items()} for name, acc in totals.items()}}
