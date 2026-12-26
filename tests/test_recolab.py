"""Offline acceptance tests with a deterministic, synthetic MovieLens fixture."""

import http.client
import json
import tempfile
import threading
import unittest
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

from model import Rating, Recommender, evaluate, load_dataset, split_ratings


MOVIES = '''movieId,title,genres
1,Star Journey (2001),Adventure|Sci-Fi
2,Star Voyage (2003),Adventure|Sci-Fi
3,Space Station (2010),Sci-Fi|Drama
4,The Laugh (1999),Comedy
5,The Family Holiday (2002),Comedy|Family
6,Old West (1980),Western
7,"Love, Actually (2020)",Romance
8,Island Walk (2021),Adventure
9,Unknown (2022),(no genres listed)
'''
RATINGS = '''userId,movieId,rating,timestamp
1,1,5,11
2,1,5,12
3,4,5,13
4,4,5,14
1,4,1,21
2,3,4,22
3,5,4,23
4,1,1,24
1,2,5,31
2,4,1,32
3,1,1,33
4,5,5,34
1,3,4,41
3,6,4,42
4,7,4,43
2,2,5,44
'''
LINKS = '''movieId,imdbId,tmdbId
1,114709,862
2,0113497,8844
3,12345678,42
4,https://evil.example,0
5,0000000,0
6,tt0114709,0
7,,0
8,１２３４５６７,0
invalid,1234567,0
999,1234567,0
'''


class MovieFixture(unittest.TestCase):
    """Create data with two distinct user taste groups and unrated catalog titles."""

    links_csv = None

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        cls.zip_path = cls.folder / 'movies.zip'
        with zipfile.ZipFile(cls.zip_path, 'w') as archive:
            archive.writestr('ml-latest-small/movies.csv', MOVIES)
            archive.writestr('ml-latest-small/ratings.csv', RATINGS)
            if cls.links_csv is not None:
                archive.writestr('ml-latest-small/links.csv', cls.links_csv)
        cls.dataset = load_dataset(cls.zip_path)
        cls.model = Recommender(cls.dataset)


class TestModel(MovieFixture):
    def test_zip_load_and_case_insensitive_search(self):
        self.assertEqual(len(self.dataset.movies), 9)
        self.assertEqual(len(self.dataset.ratings), 16)
        results = self.model.search('stAR')
        self.assertEqual({result['id'] for result in results}, {1, 2})
        self.assertEqual(self.model.search('not present'), [])
        self.assertEqual(len(self.model.search('', limit=3)), 3)
        quoted = self.model.search('love, actually')
        self.assertEqual(quoted[0]['id'], 7)

    def test_absent_links_csv_keeps_movie_catalog_usable(self):
        self.assertTrue(all(movie.imdb_url is None for movie in self.dataset.movies))
        self.assertTrue(all(movie['imdb_url'] is None for movie in self.model.search('', limit=9)))
        self.assertTrue(all(movie['imdb_url'] is None for movie in self.model.recommend([1], limit=8)))

    def test_personalized_results_are_unique_ranked_unseen_and_explained(self):
        results = self.model.recommend([1, 1], limit=5, exclude_ids=[3])
        self.assertEqual(len(results), 5)
        ids = [result['id'] for result in results]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertNotIn(1, ids)
        self.assertNotIn(3, ids)
        for result in results:
            self.assertTrue(result['title'])
            self.assertIsInstance(result['genres'], (tuple, list))
            self.assertIsInstance(result['score'], (int, float))
            self.assertTrue(0 <= result['score'] <= 1)
            self.assertIsInstance(result['reason'], str)
            self.assertTrue(result['reason'].strip())
        scores = [entry['score'] for entry in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results, self.model.recommend([1], limit=5, exclude_ids=[3]))

    def test_taste_groups_affect_top_recommendations(self):
        scifi = self.model.recommend([1], limit=2)
        comedy = self.model.recommend([4], limit=2)
        self.assertIn(2, [entry['id'] for entry in scifi])
        self.assertIn(5, [entry['id'] for entry in comedy])
        self.assertNotEqual([entry['id'] for entry in scifi], [entry['id'] for entry in comedy])

    def test_cold_start_and_unrated_movie_profile(self):
        for seed in ([], [8], [9]):
            with self.subTest(seed=seed):
                results = self.model.recommend(seed, limit=3)
                self.assertEqual(len(results), 3)
                self.assertTrue(all(entry['id'] not in seed for entry in results))
                self.assertTrue(all(0 <= entry['score'] <= 1 for entry in results))
                self.assertTrue(all(entry['reason'] for entry in results))

    def test_zero_evidence_is_explained_honestly(self):
        for seeds, mode in (([1], 'hybrid'), ([], 'hybrid'), ([1], 'popularity')):
            with self.subTest(seeds=seeds, mode=mode):
                results = self.model.recommend(seeds, limit=9, mode=mode)
                no_signal = next(entry for entry in results if entry['id'] == 9)
                self.assertEqual(no_signal['score'], 0)
                self.assertIn('no positive', no_signal['reason'].lower())
                self.assertIn('zero', no_signal['reason'].lower())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.model.recommend([999999])
        with self.assertRaises(ValueError):
            self.model.recommend([1], limit=0)
        with self.assertRaises(ValueError):
            self.model.search('', limit=0)

    def test_global_chronological_holdout(self):
        train, test, cutoff = split_ratings(self.dataset.ratings)
        self.assertTrue(train)
        self.assertTrue(test)
        self.assertEqual(len(train) + len(test), len(self.dataset.ratings))
        self.assertLess(max(r.timestamp for r in train), min(r.timestamp for r in test))
        self.assertEqual({(r.user_id, r.movie_id) for r in train} & {(r.user_id, r.movie_id) for r in test}, set())
        self.assertEqual((train, test, cutoff), split_ratings(list(reversed(self.dataset.ratings))))

    def test_timestamps_at_split_boundary_do_not_leak(self):
        ratings = [Rating(1, 1, 5, 100), Rating(2, 2, 4, 200),
                   Rating(1, 3, 5, 200), Rating(2, 4, 5, 300)]
        train, test, cutoff = split_ratings(ratings, train_fraction=0.5)
        self.assertEqual(cutoff, 200)
        self.assertEqual([r.timestamp for r in train], [100])
        self.assertEqual([r.timestamp for r in test], [200, 200, 300])

    def test_evaluation_is_deterministic(self):
        result = evaluate(self.dataset, k=3)
        self.assertEqual(result, evaluate(self.dataset, k=3))
        self.assertIsInstance(result, dict)
        self.assertEqual(result['k'], 3)
        self.assertEqual(result['dataset'], {'movies': 9, 'ratings': 16, 'users': 4})
        self.assertEqual(result['split']['train_ratings'] + result['split']['test_ratings'], 16)
        self.assertGreater(result['evaluated_users'], 0)
        for name in ('popularity', 'hybrid'):
            scores = result['models'][name]
            for key in ('hit_rate', 'ndcg', 'recall'):
                self.assertTrue(0 <= scores[key] <= 1, (name, key, scores))


class TestIMDbLinks(MovieFixture):
    links_csv = LINKS

    def test_valid_imdb_links_and_padding(self):
        lookup = {movie.id: movie.imdb_url for movie in self.dataset.movies}
        self.assertEqual(lookup[1], 'https://www.imdb.com/title/tt0114709')
        self.assertEqual(lookup[2], 'https://www.imdb.com/title/tt0113497')
        self.assertEqual(lookup[3], 'https://www.imdb.com/title/tt12345678')
        self.assertTrue(all(lookup[movie_id] is None for movie_id in (4, 5, 6, 7, 8, 9)))
        self.assertEqual(len(lookup), 9)

    def test_search_and_recommendation_serialize_links(self):
        links = {movie.id: movie.imdb_url for movie in self.dataset.movies}
        self.assertEqual(self.model.search('star journey')[0]['imdb_url'], links[1])
        recommendations = self.model.recommend([1], limit=8)
        self.assertEqual({movie['id']: movie['imdb_url'] for movie in recommendations},
                         {movie_id: link for movie_id, link in links.items() if movie_id != 1})


class TestHTTP(MovieFixture):
    links_csv = LINKS

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.metrics = evaluate(cls.dataset, k=3)
        static = cls.folder / 'static'
        static.mkdir()
        (static / 'index.html').write_text('<!doctype html><title>RecoLab test</title>', encoding='utf-8')
        from server import make_handler
        handler = make_handler(cls.model, cls.metrics, static)
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        cls.addClassCleanup(cls.server.server_close)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls.thread.join, 3)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, method, path, body=None, headers=None, port=None):
        connection = http.client.HTTPConnection('127.0.0.1', port or self.server.server_port, timeout=5)
        try:
            request_headers = {'Content-Type': 'application/json'} if body is not None else {}
            request_headers.update(headers or {})
            payload = json.dumps(body) if isinstance(body, (dict, list)) else body
            connection.request(method, path, payload, request_headers)
            response = connection.getresponse()
            return response.status, response.getheader('Content-Type'), response.read()
        finally:
            connection.close()

    def json_request(self, method, path, body=None, expected=200, headers=None):
        status, content_type, response = self.request(method, path, body, headers)
        self.assertEqual(status, expected, response)
        self.assertIn('application/json', content_type or '')
        return json.loads(response)

    def test_search_and_recommendation_roundtrip(self):
        movies = self.json_request('GET', '/api/movies?q=star&limit=1')['movies']
        self.assertEqual(len(movies), 1)
        movie_id = movies[0]['id']
        links = {movie.id: movie.imdb_url for movie in self.dataset.movies}
        self.assertEqual(movies[0]['imdb_url'], links[movie_id])
        self.assertTrue(movies[0]['imdb_url'].startswith('https://www.imdb.com/title/tt'))
        payload = {'movie_ids': [movie_id], 'limit': 3}
        results = self.json_request('POST', '/api/recommend', payload)['recommendations']
        self.assertEqual(len(results), 3)
        self.assertNotIn(movie_id, [m['id'] for m in results])
        self.assertTrue(all(item['reason'] for item in results))
        for movie in results:
            self.assertEqual(movie['imdb_url'], links[movie['id']])

    def test_metrics_route(self):
        self.assertEqual(self.json_request('GET', '/api/metrics')['metrics'], self.metrics)

    def test_invalid_api_inputs(self):
        for method, path, body in [
            ('GET', '/api/movies?limit=wat', None),
            ('GET', '/api/movies?limit=0', None),
            ('POST', '/api/recommend', '{broken'),
            ('POST', '/api/recommend', '{"movie_ids": [], "limit": NaN}'),
            ('POST', '/api/recommend', {'movie_ids': '1'}),
            ('POST', '/api/recommend', {'movie_ids': [True]}),
            ('POST', '/api/recommend', {'movie_ids': [999999]}),
            ('POST', '/api/recommend', {'movie_ids': [1], 'limit': -1}),
            ('POST', '/api/recommend', {'movie_ids': [1], 'mode': 'bogus'}),
        ]:
            with self.subTest(path=path, body=body):
                self.json_request(method, path, body, expected=400)

    def test_http_cold_start(self):
        result = self.json_request('POST', '/api/recommend', {'movie_ids': [], 'limit': 3})
        self.assertEqual(result['mode'], 'popularity')
        self.assertEqual(len(result['recommendations']), 3)
        self.assertIn('not a probability', result['score_meaning'])

    def test_host_must_match_local_server(self):
        port = self.server.server_port
        for host in (f'evil.example:{port}', f'127.0.0.1:{port + 1}', 'localhost.evil.example'):
            with self.subTest(host=host):
                self.json_request('GET', '/api/movies', expected=403, headers={'Host': host})
        payload = {'movie_ids': [1], 'limit': 3}
        self.json_request('POST', '/api/recommend', payload, expected=403,
                          headers={'Host': f'evil.example:{port}'})

    def test_post_origin_must_match_local_host_when_present(self):
        port = self.server.server_port
        payload = {'movie_ids': [1], 'limit': 3}
        for origin in ('https://evil.example', 'null', f'http://localhost:{port}'):
            with self.subTest(origin=origin):
                self.json_request('POST', '/api/recommend', payload, expected=403,
                                  headers={'Origin': origin})
        for host in (f'127.0.0.1:{port}', f'localhost:{port}'):
            with self.subTest(host=host):
                result = self.json_request('POST', '/api/recommend', payload,
                                           headers={'Host': host, 'Origin': f'http://{host}'})
                self.assertEqual(len(result['recommendations']), 3)
        self.assertEqual(len(self.json_request('POST', '/api/recommend', payload)['recommendations']), 3)

    def test_static_paths_do_not_escape_web_root(self):
        status, _, _ = self.request('GET', '/static/%2e%2e/movies.zip')
        self.assertEqual(status, 404)

    def test_unknown_route(self):
        status, _, _ = self.request('GET', '/not-a-route')
        self.assertEqual(status, 404)

    def test_actual_ui_from_default_static_directory(self):
        from server import make_handler
        with ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.model, self.metrics)) as actual_server:
            thread = threading.Thread(target=actual_server.serve_forever, daemon=True)
            thread.start()
            try:
                status, content_type, response = self.request('GET', '/', port=actual_server.server_port)
                self.assertEqual(status, 200)
                self.assertIn('text/html', content_type)
                self.assertIn(b'RecoLab', response)
                for endpoint in (b'/api/movies', b'/api/recommend', b'/api/metrics'):
                    self.assertIn(endpoint, response)
            finally:
                actual_server.shutdown()
                thread.join(3)

    def test_home_page(self):
        status, content_type, response = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn('text/html', content_type)
        self.assertIn(b'RecoLab test', response)


if __name__ == '__main__':
    unittest.main()
