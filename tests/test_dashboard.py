import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from e2e_control.dashboard import Handler


@pytest.fixture
def ask(tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    for name in ("first", "second run"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.jsonl").write_text('{"minutes": 1}\n{"minutes": 2}\n{"minu')
        (tmp_path / name / "latest.pt").write_text("weights")
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Here", (Handler,), {"folder": tmp_path}))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, **options):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", **options)
        with urllib.request.urlopen(request) as answer:
            return answer.read()
    yield ask
    server.shutdown()
    server.server_close()


def test_it_serves_the_page_and_the_reports(ask):
    assert b"<title>Teacher training</title>" in ask("/")
    assert {run["name"] for run in json.loads(ask("/runs"))} == {"first", "second run"}
    # Whole reports only, and only those not seen yet.
    assert json.loads(ask("/log?run=second%20run")) == [{"minutes": 1}, {"minutes": 2}]
    assert json.loads(ask("/log?run=first&after=1")) == [{"minutes": 2}]


@pytest.mark.parametrize("path", ["/latest.pt", "/first/latest.pt", "/secret.txt", "/log?run=..", "/log?run=",
                                  "/log?run=first/../first", "/log?run=first&after=-1", "/log", "/../secret.txt"])
def test_it_serves_nothing_else(ask, path):
    with pytest.raises(urllib.error.HTTPError) as error:
        ask(path)
    assert error.value.code == 404


def test_it_takes_no_changes(ask):
    with pytest.raises(urllib.error.HTTPError) as error:
        ask("/", data=b"x")
    assert error.value.code == 501
