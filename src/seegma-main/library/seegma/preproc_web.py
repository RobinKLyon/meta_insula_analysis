"""`seegma-preproc web`: the pipeline from a page in the browser.

    seegma-preproc web                                   http://127.0.0.1:8765, opened in the browser
    seegma-preproc web --host big-volta --host big-meta  ... and a choice of machine on the page
    seegma-preproc web --port 8800 --no-browser
    ssh -L 8765:127.0.0.1:8765 big-volta   then `seegma-preproc web` there, and the page on the Mac

One page: the machine (this computer, or a host given with --host, reached through ssh from its
shared installation: seegma.preproc_cli.Target), the configuration (the cfg*.py of preprocessing/
here, or any path on the machine chosen), the steps with those the configuration needs ticked and
bold, the runs of step03 and step06, then Check (check_config.py), Run (the steps, in order, the first failure
stopping the rest), Status (status.py) and Stop. The output of the running script shows as it comes;
the logs are where the steps write them. Help explains every control, and each one says what it
does when the mouse rests on it. Exactly what `seegma-preproc` does on the command line (the same
commands, as processes of their own), with the same rules: nothing is changed in the scripts or in
cfg.py, a step that opens a window needs a display on the machine running it.

Standard library only (http.server, threading, json): nothing to install, and it runs where the
jobs run. The server listens on 127.0.0.1 alone and has no password: on a server, reach it through
an ssh tunnel, never bind it to a public address. One job at a time: the steps of one study run
one after the other, as on the command line.
"""

from __future__ import annotations

import collections
import glob
import html
import json
import os
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import preproc_cli as cli
from ._assets import PAGE_CSS, wordmark_svg

__all__ = ["Launcher", "serve", "main"]

MAX_LINES = 20000     # of output kept for the page; the steps' own logs hold everything

# What each control does: the bubble when the mouse rests on it, and the Help panel
HELP = {
    "machine": "This computer, or a server through ssh (its shared installation). On a server, the "
               "configuration is a path there; steps that open a window cannot run.",
    "config": "The configuration file: a cfg*.py of preprocessing/ from the menu, or any path on the chosen "
              "machine (the path wins). Empty: $SEEGMA_CFG, else preprocessing/cfg.py.",
    "steps": "Tick the steps to run; those the configuration needs are ticked and bold. They run in "
             "pipeline order; the first failure stops the rest.",
    "runs": "Only for step03 and step06: the runs to limit them to (01,03). Empty: every run.",
    "dry": "Print the commands without running them.",
    "all": "Status shows every row and column of the tracking table instead of one line per run.",
    "check": "Run check_config.py: check the configuration, the preproc table and the recording headers, "
             "and report every problem at once. Writes nothing.",
    "run": "Run the ticked steps in order. The output shows below; the logs are in the derivatives. A "
           "window opens on the machine running the step.",
    "status": "Run status.py: one line per run with the date each step last ran, `-` where it has not "
              "run or its results were invalidated.",
    "stop": "End the running script, on the server too. Later steps do not run; what the script wrote "
            "so far stays.",
    "log": "The output of the running script; the last 20 000 lines are kept. The log files of each run "
           "are in the derivatives.",
    "history": "The jobs of this session: name, start time, outcome.",
}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>seegma-preproc</title>
<style>%(css)s
 fieldset { border: 1px solid var(--line); border-radius: 8px; margin: 0 0 1em; padding: .8em 1.2em; background: var(--card); }
 legend { color: var(--grey); padding: 0 .4em; font-size: .9em; }
 .row { display: flex; flex-wrap: wrap; align-items: center; gap: .6em 1.2em; }
 .steps { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: .3em 1em; }
 label.step { white-space: nowrap; color: var(--grey); cursor: pointer; }
 label.step b { color: var(--ink); font-weight: normal; } label.step.needed { color: var(--ink); } label.step.needed b { font-weight: 600; color: var(--blue); }
 input.wide { flex: 1; min-width: 20em; }
 .actions { display: flex; gap: .6em; align-items: center; margin: .4em 0; flex-wrap: wrap; }
 .actions .help { margin-left: auto; }
 #state { margin: .6em 0; color: var(--grey); } #state.running { color: var(--blue); } #state.failed { color: var(--accent); } #state.ok { color: #2a7a4b; }
 pre#log { background: #1e2b38; color: #e6edf3; padding: .9em 1em; border-radius: 8px; height: 30em; overflow: auto; font-size: 12.5px; white-space: pre-wrap; margin: 0 0 1em; }
 #error, #cfgnote { color: var(--accent); white-space: pre-wrap; font-size: .9em; }
 table.history { font-size: .9em; color: var(--grey); } table.history td { padding: .1em 1em .1em 0; }
 #helpcard { display: none; } #helpcard.on { display: block; } #helpcard dt { font-weight: 600; margin-top: .6em; } #helpcard dd { margin: .1em 0 0; color: var(--grey); }
</style></head><body>
<header class="top">%(wordmark)s<h1>seegma-preproc</h1><span class="meta">%(pipeline)s</span></header>
<main>
<fieldset><legend>Machine and configuration</legend>
 <div class="row">
  <label title="%(help_machine)s">machine <select id="host">%(hosts)s</select></label>
  <label title="%(help_config)s">configuration <select id="cfgsel">%(options)s</select></label>
  <label title="%(help_config)s" style="flex:1; display:flex; gap:.5em; align-items:center">or a path <input type="text" id="cfgpath" class="wide" placeholder="/path/to/cfg_brno.py, on the machine chosen"></label>
 </div>
 <div id="cfgnote"></div>
</fieldset>
<fieldset title="%(help_steps)s"><legend>Steps</legend>
 <div class="steps">%(steps)s</div>
 <div class="row" style="margin-top:.8em">
  <label title="%(help_runs)s">runs of step03 / step06 <input type="text" id="runs" size="8" placeholder="01,03"></label>
  <label title="%(help_dry)s"><input type="checkbox" id="dry"> dry run</label>
  <label title="%(help_all)s"><input type="checkbox" id="all"> status: every row and column</label>
 </div>
</fieldset>
<div class="actions">
 <button onclick="post('/check')" title="%(help_check)s">Check</button>
 <button class="primary" onclick="post('/run')" title="%(help_run)s">Run</button>
 <button onclick="post('/status')" title="%(help_status)s">Status</button>
 <button class="danger" id="stop" onclick="post('/stop')" disabled title="%(help_stop)s">Stop</button>
 <span id="error"></span>
 <button class="help" onclick="document.getElementById('helpcard').classList.toggle('on')" title="What each control does">Help</button>
</div>
<div class="card" id="helpcard"><h3>What each control does</h3><dl>%(help)s</dl></div>
<div id="state">idle</div>
<pre id="log" title="%(help_log)s"></pre>
<table class="history" id="history" title="%(help_history)s"></table>
</main>
<script>
 const $ = id => document.getElementById(id);
 let seen = 0, polling = null;
 function cfg() { return $('cfgpath').value.trim() || ($('host').value ? '' : $('cfgsel').value); }
 function steps() { return [...document.querySelectorAll('input.step:checked')].map(e => e.value); }
 function onHost() { const remote = !!$('host').value; $('cfgsel').disabled = remote; loadSteps(); }
 async function loadSteps() {
   $('cfgnote').textContent = 'reading the configuration...';
   const r = await fetch('/steps?config=' + encodeURIComponent(cfg()) + '&host=' + encodeURIComponent($('host').value)); const d = await r.json();
   document.querySelectorAll('label.step').forEach(l => l.classList.remove('needed'));
   if (d.error) { $('cfgnote').textContent = d.error; return; }
   $('cfgnote').textContent = '';
   for (const [s, needed] of Object.entries(d.needed)) { const l = $('label_' + s); if (needed) l.classList.add('needed'); $('step_' + s).checked = needed; }
 }
 async function post(path) {
   $('error').textContent = '';
   const body = {host: $('host').value, config: cfg(), steps: steps(), runs: $('runs').value.trim(), dry_run: $('dry').checked, all: $('all').checked};
   const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
   const d = await r.json();
   if (d.error) { $('error').textContent = d.error; return; }
   if (path !== '/stop') { $('log').textContent = ''; seen = 0; }
   poll();
   if (!polling) polling = setInterval(poll, 1000);
 }
 async function poll() {
   const r = await fetch('/log?since=' + seen); const d = await r.json();
   if (d.lines.length) { $('log').textContent += d.lines.join('\\n') + '\\n'; $('log').scrollTop = $('log').scrollHeight; }
   seen = d.total;
   const s = $('state'); s.className = d.state; s.textContent = d.text;
   $('stop').disabled = d.state !== 'running';
   $('history').innerHTML = d.history.map(h => '<tr><td>' + h.join('</td><td>') + '</td></tr>').join('');
   if (d.state !== 'running' && polling) { clearInterval(polling); polling = null; }
 }
 $('host').addEventListener('change', onHost); $('cfgsel').addEventListener('change', loadSteps); $('cfgpath').addEventListener('change', loadSteps);
 loadSteps(); poll();
</script></body></html>
"""


class Job:
    """One command, or several in a row, run in a thread; their output, line by line."""

    def __init__(self, name, commands, target, dry_run=False):
        self.name = name
        self.commands = commands          # [(label, argv, pidfile or None)]
        self.target = target
        self.dry_run = dry_run
        self.lines = collections.deque(maxlen=MAX_LINES)
        self.n_dropped = 0
        self.started = time.time()
        self.finished = None
        self.status = None                # the exit status of the last command run
        self.stopped = False
        self.current = None               # the label of the command running
        self._process = None
        self._pidfile = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def running(self):
        return self.finished is None

    def add(self, line):
        with self._lock:
            if len(self.lines) == self.lines.maxlen:
                self.n_dropped += 1
            self.lines.append(line.rstrip("\n"))

    def since(self, n):
        """The lines from the n-th one on (n counts the dropped ones), and the total so far."""
        with self._lock:
            total = self.n_dropped + len(self.lines)
            start = max(0, n - self.n_dropped)
            return list(self.lines)[start:], total

    def stop(self):
        self.stopped = True
        process, pidfile = self._process, self._pidfile
        if pidfile:                       # the process on the host first, then the ssh carrying it
            subprocess.run(self.target.stop_command(pidfile), capture_output=True, timeout=60)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()

    def _run(self):
        done = []
        for label, argv, pidfile in self.commands:
            if self.stopped:
                break
            self.current, self._pidfile = label, pidfile
            self.add(f"== {self.target.describe(argv)}")
            if self.dry_run:
                self.add("   (dry run)")
                done.append(label)
                continue
            started = time.time()
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            self._process = subprocess.Popen(argv, cwd=self.target.cwd, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True, env=env,
                                             errors="replace", bufsize=1)
            for line in self._process.stdout:
                self.add(line)
            self.status = self._process.wait()
            minutes = (time.time() - started) / 60
            if self.stopped:
                self.add(f"-- {label} stopped after {minutes:.1f} min")
                break
            if self.status != 0:
                left = [lab for lab, _, _ in self.commands if lab not in done and lab != label]
                self.add(f"-- {label} failed (status {self.status}) after {minutes:.1f} min"
                         + (f"; not run: {', '.join(left)}" if left else ""))
                break
            self.add(f"-- {label} done in {minutes:.1f} min")
            done.append(label)
        else:
            self.status = 0 if self.status is None else self.status
        self.current = None
        self.finished = time.time()
        self.add(f"-- finished: {', '.join(done) if done else 'nothing done'}")


class Launcher:
    """What the page does: the machines, the configurations, the commands, the one job at a time."""

    def __init__(self, pipeline, hosts=(), remote_pipeline=None, remote_python=None):
        self.pipeline = pipeline
        self.hosts = list(hosts)
        self.remote_pipeline = remote_pipeline
        self.remote_python = remote_python
        self.job = None
        self.history = []                 # the jobs of this session, newest last

    def target(self, host=None):
        """The :class:`seegma.preproc_cli.Target` of `host` ('' or None: this computer)."""
        if host:
            if host not in self.hosts:
                raise ValueError(f"{host}: not a machine this page was started with ({', '.join(self.hosts) or 'none'})")
            return cli.Target(host, self.remote_pipeline, self.remote_python)
        return cli.Target(pipeline=self.pipeline)

    def configs(self):
        """The cfg*.py of the pipeline's folder here (its templates left out)."""
        files = sorted(glob.glob(os.path.join(self.pipeline, "cfg*.py")))
        return [os.path.basename(f) for f in files]

    def steps_needed(self, config, host=None):
        """The steps a configuration needs ({step: True/False}), or the error loading it."""
        target = self.target(host)
        argv = target.command(("-c", cli.QUERY_STEPS), target.config_args(config))
        proc = subprocess.run(argv, cwd=target.cwd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = proc.stderr.strip() or proc.stdout.strip()
            return None, err.splitlines()[-1] if err else "cannot load the configuration"
        needed = proc.stdout.split()
        return {s: s in needed for s in cli.STEPS}, None

    def start(self, name, commands, target, dry_run=False):
        """`commands`: [(label, argv)] or [(label, argv, pidfile)]."""
        if self.job is not None and self.job.running:
            raise RuntimeError(f"{self.job.name} is still running: stop it, or wait")
        commands = [(c[0], c[1], c[2] if len(c) > 2 else None) for c in commands]
        self.job = Job(name, commands, target, dry_run)
        self.history.append(self.job)
        return self.job

    def _one(self, host, script, args, name):
        target = self.target(host)
        pidfile = target.new_pidfile()
        return self.start(name + (f" on {host}" if host else ""),
                          [(script, target.command(script, args, pidfile), pidfile)], target)

    def check(self, config, host=None):
        return self._one(host, "check_config.py", self.target(host).config_args(config), "check")

    def status(self, config, host=None, step=None, show_all=False):
        args = self.target(host).config_args(config)
        if step:
            args += ["--step", cli.step_name(step)[len("step"):]]
        if show_all:
            args.append("--all")
        return self._one(host, "status.py", args, "status")

    def run(self, config, steps, runs=None, dry_run=False, host=None):
        wanted = [cli.step_name(s) for s in steps]
        steps = [s for s in cli.STEPS if s in wanted]
        if not steps:
            raise ValueError("no step chosen")
        if runs and any(s not in cli.TAKE_RUNS for s in steps):
            raise ValueError(f"only {' and '.join(cli.TAKE_RUNS)} take the runs: run the other steps without them")
        target = self.target(host)
        commands = []
        for step in steps:
            args = target.config_args(config) + (["--runs", runs] if runs and step in cli.TAKE_RUNS else [])
            pidfile = target.new_pidfile()
            commands.append((step, target.command(cli.STEP_SCRIPTS[step], args, pidfile), pidfile))
        name = "run " + " ".join(s[len("step"):] for s in steps) + (f" on {host}" if host else "")
        return self.start(name, commands, target, dry_run)


def _page(launcher):
    configs = launcher.configs()
    options = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in configs) \
              or '<option value="">(no cfg*.py in preprocessing/)</option>'
    hosts = '<option value="">this computer</option>' + "".join(
        f'<option value="{html.escape(h)}">{html.escape(h)}</option>' for h in launcher.hosts)
    steps = "".join(
        f'<label class="step" id="label_{s}" title="{html.escape(cli.WHEN[s])}">'
        f'<input type="checkbox" class="step" id="step_{s}" value="{s}"> '
        f'<b>{s[len("step"):]}</b> {html.escape(cli.SHORT[s])}</label>' for s in cli.STEPS)
    help_items = "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in HELP.items())
    fields = {"pipeline": html.escape(launcher.pipeline), "options": options, "hosts": hosts, "steps": steps,
              "css": PAGE_CSS, "wordmark": wordmark_svg(), "help": help_items}
    fields.update({f"help_{k}": html.escape(v) for k, v in HELP.items()})
    return PAGE % fields


def _state(launcher):
    job = launcher.job
    if job is None:
        return {"lines": [], "total": 0, "state": "idle", "text": "idle", "history": []}
    history = [[h.name, time.strftime("%H:%M:%S", time.localtime(h.started)),
                "running" if h.running else ("stopped" if h.stopped else f"status {h.status}")]
               for h in launcher.history]
    if job.running:
        state, text = "running", f"{job.name}: {job.current or '...'} running for {(time.time() - job.started) / 60:.1f} min"
    elif job.stopped:
        state, text = "failed", f"{job.name}: stopped"
    elif job.status == 0:
        state, text = "ok", f"{job.name}: done in {(job.finished - job.started) / 60:.1f} min"
    else:
        state, text = "failed", f"{job.name}: failed (status {job.status})"
    return {"state": state, "text": text, "history": history}


class Handler(BaseHTTPRequestHandler):
    launcher: Launcher = None

    def log_message(self, *args):       # quiet: the page polls every second
        pass

    def _send(self, body, content_type="application/json", status=200):
        data = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        launcher = self.launcher
        if url.path == "/":
            self._send(_page(launcher), "text/html")
        elif url.path == "/steps":
            try:
                needed, error = launcher.steps_needed(query.get("config", [""])[0], query.get("host", [""])[0])
            except ValueError as err:
                needed, error = None, str(err)
            self._send({"needed": needed, "error": error})
        elif url.path == "/log":
            since = int(query.get("since", ["0"])[0])
            out = _state(launcher)
            if launcher.job is not None:
                out["lines"], out["total"] = launcher.job.since(since)
            self._send(out)
        else:
            self._send({"error": "not found"}, status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        launcher = self.launcher
        host = body.get("host") or None
        try:
            if self.path == "/check":
                launcher.check(body.get("config"), host)
            elif self.path == "/run":
                launcher.run(body.get("config"), body.get("steps", []), body.get("runs"), body.get("dry_run", False), host)
            elif self.path == "/status":
                launcher.status(body.get("config"), host, show_all=body.get("all", False))
            elif self.path == "/stop":
                if launcher.job is not None:
                    launcher.job.stop()
            else:
                return self._send({"error": "not found"}, status=404)
        except (RuntimeError, ValueError) as error:
            return self._send({"error": str(error)})
        self._send({"ok": True})


def serve(pipeline, port=8765, open_browser=True, ready=None, hosts=(), remote_pipeline=None, remote_python=None):
    """Serves the page on 127.0.0.1:`port` until Ctrl+C (port 0: a free one). `ready`, when given,
    is called with the server and the launcher once it listens (the tests)."""
    launcher = Launcher(pipeline, hosts, remote_pipeline, remote_python)
    handler = type("LauncherHandler", (Handler,), {"launcher": launcher})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    if ready is not None:
        ready(server, launcher)
    print(f"seegma-preproc web: {url} (Ctrl+C stops it; on a server, reach it through ssh -L)", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if launcher.job is not None and launcher.job.running:
            launcher.job.stop()
        server.server_close()


def main(a):
    """`seegma-preproc web` (seegma.preproc_cli adds the parser)."""
    serve(cli.pipeline_dir(a.pipeline), port=a.port, open_browser=not a.no_browser, hosts=a.host,
          remote_pipeline=a.remote_pipeline, remote_python=a.remote_python)
