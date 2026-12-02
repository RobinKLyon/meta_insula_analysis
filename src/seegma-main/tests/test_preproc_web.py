"""`seegma-preproc web` (seegma.preproc_web): the page that runs the pipeline's scripts, served on
127.0.0.1 by the standard library. The same commands as the command line, one job at a time, the
output polled by the page."""
import json
import os
import threading
import time
import urllib.request

import pytest

from support import PIPELINE, PIPELINE_PACKAGES, require
from seegma import preproc_web as web


@pytest.fixture(scope="module")
def server():
    """A server on a free port, its launcher; stopped at the end."""
    ready = {}
    event = threading.Event()

    def on_ready(srv, launcher):
        ready.update(server=srv, launcher=launcher)
        event.set()

    thread = threading.Thread(target=web.serve, args=(PIPELINE,),
                              kwargs=dict(port=0, open_browser=False, ready=on_ready, hosts=["big-volta"]), daemon=True)
    thread.start()
    assert event.wait(10)
    url = f"http://127.0.0.1:{ready['server'].server_address[1]}"
    yield url, ready["launcher"]
    ready["server"].shutdown()


def _get(url, path):
    with urllib.request.urlopen(url + path, timeout=30) as r:
        body = r.read().decode("utf-8")
    return body if path == "/" else json.loads(body)


def _post(url, path, **body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait(url, seconds=300):
    deadline = time.time() + seconds
    while time.time() < deadline:
        state = _get(url, "/log?since=0")
        if state["state"] != "running":
            return state
        time.sleep(0.3)
    raise AssertionError("still running")


def test_the_page_lists_the_steps_and_the_configurations(server):
    url, launcher = server
    page = _get(url, "/")
    for step in web.cli.STEPS:
        assert f'id="step_{step}"' in page
    assert "check_config" not in launcher.configs()          # only cfg*.py, the templates left out
    assert all(c.startswith("cfg") for c in launcher.configs())
    state = _get(url, "/log?since=0")
    assert state["state"] == "idle" and state["lines"] == []
    assert '<option value="">this computer</option><option value="big-volta">big-volta</option>' in page
    for key in web.HELP:                                      # every control explained in the Help panel
        assert f"<dt>{key}</dt>" in page
    assert 'title="' + web.cli.WHEN["step03"].replace("(", "(") in page or "marks the bad channels" in page


def test_a_dry_run_lists_the_commands_in_the_order_of_the_pipeline(server):
    url, _ = server
    assert _post(url, "/run", config="cfg_nowhere.py", steps=["6", "03", "step01"], dry_run=True) == {"ok": True}
    state = _wait(url, 10)
    heads = [line for line in state["lines"] if line.startswith("==")]
    assert [line.split()[2] for line in heads] == [web.cli.STEP_SCRIPTS[s] for s in ("step01", "step03", "step06")]
    assert state["state"] == "ok" and state["lines"][-1].startswith("-- finished: step01, step03, step06")
    assert state["history"][-1][0] == "run 01 03 06"


def test_what_the_page_refuses(server):
    url, _ = server
    assert "no step chosen" in _post(url, "/run", config="x", steps=[], dry_run=True)["error"]
    assert "only step03 and step06 take the runs" in _post(url, "/run", config="x", steps=["04"], runs="01", dry_run=True)["error"]
    assert "is not a step" in _post(url, "/run", config="x", steps=["9"], dry_run=True)["error"]
    assert "cannot load" in _get(url, "/steps?config=cfg_nowhere.py")["error"].lower() or \
        "No configuration file" in _get(url, "/steps?config=cfg_nowhere.py")["error"]


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    require(*PIPELINE_PACKAGES)
    from pipeline_data import make_study
    root = tmp_path_factory.mktemp("night")
    return root, os.path.join(make_study(str(root)), "cfg.py")


def test_steps_needed_check_run_and_status_on_a_night(server, night):
    url, launcher = server
    root, cfg = night
    needed = _get(url, "/steps?config=" + cfg)
    assert needed["error"] is None
    assert [s for s, k in needed["needed"].items() if k] == ["step01", "step03", "step04", "step05_A", "step05_B", "step06"]

    assert _post(url, "/check", config=cfg)["ok"]
    state = _wait(url)
    assert state["state"] == "ok", state["lines"][-20:]

    assert _post(url, "/run", config=cfg, steps=["01"])["ok"]
    # a second job while one runs is refused
    assert "still running" in _post(url, "/check", config=cfg)["error"]
    state = _wait(url)
    assert state["state"] == "ok", state["lines"][-20:]
    from pipeline_data import edf_copy
    assert os.path.isfile(edf_copy(root / "out"))
    assert any(line.startswith("-- step01 done in") for line in state["lines"])

    assert _post(url, "/status", config=cfg)["ok"]
    state = _wait(url)
    assert state["state"] == "ok" and any("sub-01" in line for line in state["lines"])
    assert [h[0] for h in state["history"]][-3:] == ["check", "run 01", "status"]


def test_stop_ends_the_job(server):
    url, launcher = server
    import sys
    job = launcher.start("sleep", [("sleep", [sys.executable, "-c", "import time; print('x', flush=True); time.sleep(60)"])],
                         launcher.target())
    time.sleep(1)
    assert _get(url, "/log?since=0")["state"] == "running"
    assert _post(url, "/stop")["ok"]
    state = _wait(url, 20)
    assert state["state"] == "failed" and "stopped" in state["text"] and job.stopped


def test_a_host_runs_through_ssh_and_an_unknown_one_is_refused(server):
    url, _ = server
    assert _post(url, "/run", host="big-volta", config="/scratch/me/cfg.py", steps=["05_A"], dry_run=True) == {"ok": True}
    state = _wait(url, 10)
    import re
    assert re.fullmatch(r"== big-volta: cd /opt/seegma/preprocessing && echo \$\$ > /tmp/seegma_preproc_\w+\.pid && "
                        r"exec /opt/seegma-env/bin/python step05_A_score_sleep_stages\.py --config /scratch/me/cfg\.py",
                        state["lines"][0]), state["lines"][0]
    assert state["history"][-1][0] == "run 05_A on big-volta"
    assert "not a machine" in _post(url, "/check", host="big-meta", config="x")["error"]
    assert "not a machine" in _get(url, "/steps?config=x&host=big-meta")["error"]

