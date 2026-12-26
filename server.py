"""Run the local RecoLab demo: Python's HTTP server, NumPy ranking, no API keys."""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import ssl
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen

import certifi

from model import Recommender, evaluate, load_dataset

ROOT = Path(__file__).resolve().parent
DATASET_URL = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
DATASET_SHA256 = '696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436'
DATASET_LIMIT = 8_000_000
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
       "style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; "
       "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


def verify_default_dataset(path: Path) -> None:
    with path.open('rb') as stream:
        data = stream.read(DATASET_LIMIT + 1)
    if len(data) > DATASET_LIMIT or hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError('Default MovieLens archive does not match the pinned checksum. Obtain and verify the official source; a custom archive must be supplied via --dataset.')


def _invalid_constant(value: str):
    raise ValueError(f'Invalid JSON constant: {value}')


def ensure_dataset(path: Path) -> Path:
    if path.is_file():
        verify_default_dataset(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(DATASET_URL, context=ssl.create_default_context(cafile=certifi.where()), timeout=30) as response:
            data = response.read(DATASET_LIMIT + 1)
        if len(data) > DATASET_LIMIT or hashlib.sha256(data).hexdigest() != DATASET_SHA256:
            raise ValueError('MovieLens download no longer matches the pinned dataset checksum. Obtain and verify the official source.')
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.movielens-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
        return path
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def make_handler(model: Recommender, metrics: dict, static_dir: Path | str = ROOT / 'static'):
    static_root = Path(static_dir).resolve()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, format, *args):
            # Avoid recording local searches or selected movie identifiers.
            pass

        def _local_request(self, check_origin: bool = False) -> bool:
            port = self.server.server_address[1]
            allowed = {f'127.0.0.1:{port}', f'localhost:{port}', f'[::1]:{port}'}
            if port == 80:
                allowed.update(('127.0.0.1', 'localhost', '[::1]'))
            hosts = self.headers.get_all('Host', [])
            if len(hosts) != 1 or hosts[0].lower() not in allowed:
                self._error('Only local requests to this server are accepted.', 403)
                return False
            if check_origin:
                origins = self.headers.get_all('Origin', [])
                if origins and (len(origins) != 1 or origins[0].lower() != f'http://{hosts[0].lower()}'):
                    self._error('Cross-origin requests are not accepted.', 403)
                    return False
            return True

        def _send(self, body: bytes, status: int, content_type: str):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', CSP)
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: dict, status: int = 200):
            self._send(json.dumps(value, allow_nan=False, ensure_ascii=False).encode('utf-8'), status,
                       'application/json; charset=utf-8')

        def _error(self, message: str, status: int = 400):
            self._json({'error': message}, status)

        def _static(self, relative: str):
            target = (static_root / relative).resolve()
            if not target.is_relative_to(static_root) or not target.is_file():
                return self._error('Not found.', 404)
            content_type = mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
            if content_type.startswith('text/') or content_type in ('application/javascript', 'application/json'):
                content_type += '; charset=utf-8'
            self._send(target.read_bytes(), 200, content_type)

        def do_GET(self):
            if not self._local_request():
                return
            try:
                url = urlsplit(self.path)
                path = unquote(url.path)
                if path == '/':
                    return self._static('index.html')
                if path.startswith('/static/'):
                    return self._static(path[len('/static/'):])
                if path in ('/style.css', '/styles.css', '/app.js', '/favicon.svg', '/favicon.ico'):
                    return self._static(path[1:])
                if path == '/api/metrics':
                    return self._json({'metrics': metrics})
                if path == '/api/movies':
                    params = parse_qs(url.query, keep_blank_values=True, max_num_fields=8)
                    term = params.get('q', [''])
                    limit = params.get('limit', ['30'])
                    if len(term) != 1 or len(limit) != 1:
                        raise ValueError('q and limit must each have one value.')
                    return self._json({'movies': model.search(term[0], int(limit[0]))})
                return self._error('Not found.', 404)
            except (ValueError, TypeError) as exc:
                return self._error(str(exc))
            except OSError:
                return self._error('Unable to read requested resource.', 500)

        def do_POST(self):
            if not self._local_request(check_origin=True):
                return
            try:
                if urlsplit(self.path).path != '/api/recommend':
                    return self._error('Not found.', 404)
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('Send a JSON request with Content-Type: application/json.')
                lengths = self.headers.get_all('Content-Length', [])
                if len(lengths) != 1 or self.headers.get('Transfer-Encoding') is not None:
                    raise ValueError('Expected a single Content-Length and no Transfer-Encoding.')
                length = int(lengths[0])
                if not 0 < length <= 16_384:
                    raise ValueError('Invalid JSON body size.')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('Incomplete JSON body.')
                payload = json.loads(body, parse_constant=_invalid_constant)
                if not isinstance(payload, dict) or 'movie_ids' not in payload:
                    raise ValueError('Expected an object with a movie_ids list.')
                ranking = model.recommend(payload['movie_ids'], payload.get('limit', 10),
                                          mode=payload.get('mode', 'hybrid'))
                return self._json({'recommendations': ranking,
                                   'mode': 'popularity' if not payload['movie_ids'] else payload.get('mode', 'hybrid'),
                                   'score_meaning': 'Relative ranking score from 0 to 1, not a probability.'})
            except TimeoutError:
                return self._error('Request body timed out.', 408)
            except RecursionError:
                return self._error('JSON is too deeply nested.')
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                return self._error(str(exc))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data' / 'ml.zip', help='MovieLens CSV archive')
    parser.add_argument('--port', type=int, default=8766, help='Loopback port (default: 8766)')
    parser.add_argument('--k', type=int, default=10, help='Ranking length for held-out metrics')
    parser.add_argument('--check', action='store_true', help='Evaluate and smoke-check without starting a server')
    parser.add_argument('--no-download', action='store_true', help='Never download missing dataset')
    args = parser.parse_args()
    default_path = ROOT / 'data' / 'ml.zip'
    if args.dataset.resolve() == default_path.resolve():
        if not args.no_download and not args.dataset.exists():
            print('Downloading the official MovieLens development dataset for research/education.', flush=True)
            ensure_dataset(args.dataset)
        verify_default_dataset(args.dataset)
    dataset = load_dataset(args.dataset)
    print('Evaluating the held-out chronological split...', flush=True)
    metrics = evaluate(dataset, args.k)
    model = Recommender(dataset)
    if args.check:
        films = model.search('', 2)
        picks = model.recommend([f['id'] for f in films], 5)
        assert picks and all(item['id'] not in {f['id'] for f in films} for item in picks)
        print(json.dumps({'metrics': metrics, 'sample_recommendations': picks}, ensure_ascii=False, indent=2))
        return
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(model, metrics))
    print(f'RecoLab at http://127.0.0.1:{server.server_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
