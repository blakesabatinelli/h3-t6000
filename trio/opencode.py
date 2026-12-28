"""
opencode.py - OpenCode with a model on this Mac

    llm code MODEL            in the folder of a project: starts the model, opens OpenCode, and stops the model when OpenCode is closed
    llm code MODEL --always   the same, and from then on OpenCode starts the model by itself, however it is opened (opencode.js)

OpenCode gets one provider more in its settings, "This Mac (Trio)". Everything else in there stays as it is, comments too, and the file as it was is
kept once, as opencode.json.before-trio. If the settings cannot be read, nothing is changed and the lines to add are printed. Works with OpenCode 1
and 2.
"""
import argparse, json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def tokens(t):
    """what matters in JSON with comments: (kind, from, to) of strings and signs"""
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if c == '"':
            j = i + 1
            while j < n and t[j] != '"':
                j += 2 if t[j] == "\\" else 1
            yield "text", i, j + 1
            i = j + 1
        elif t.startswith("//", i):
            i = t.find("\n", i) % (n + 1)
        elif t.startswith("/*", i):
            i = t.find("*/", i) + 2
            if i == 1:
                raise ValueError("a comment does not end")
        else:
            if c in "{}[]:,":
                yield c, i, i + 1
            elif not c.isspace():
                j = i
                while j < n and t[j] not in '{}[]:,"/' and not t[j].isspace():
                    j += 1
                yield "word", i, max(j, i + 1)
                i = max(j, i + 1) - 1
            i += 1


def loads(t):
    """JSON with comments and commas at the end"""
    out, all_ = [], list(tokens(t))
    for k, (kind, a, b) in enumerate(all_):
        if kind == "," and k + 1 < len(all_) and all_[k + 1][0] in "}]":
            continue
        out.append(t[a:b])
    return json.loads(" ".join(out))


def find(t, path, start=0):
    """where the value at this path of keys begins and ends in the text, or None"""
    all_ = [x for x in tokens(t) if x[1] >= start]
    if not all_ or all_[0][0] != "{":
        return None
    depth, k = 0, 0
    while k < len(all_):
        kind, a, b = all_[k]
        if kind in "{[":
            depth += 1
        elif kind in "}]":
            depth -= 1
            if not depth:
                return None
        elif kind == "text" and depth == 1 and k + 1 < len(all_) and all_[k + 1][0] == ":" and json.loads(t[a:b]) == path[0]:
            first = all_[k + 2]
            if len(path) > 1:
                return find(t, path[1:], first[1])
            if first[0] not in "{[":
                return first[1], first[2]
            d = 0
            for kind, a, b in all_[k + 2:]:
                d += (kind in "{[") - (kind in "}]")
                if not d:
                    return first[1], b
        k += 1
    return None


def put(t, group, name, value):
    """t with value under group.name"""
    def shown(v, by):
        return json.dumps(v, indent=2, ensure_ascii=False).replace("\n", "\n" + " " * by)

    def first(at, text):
        """as the first thing of the object that begins here"""
        empty = next(x for x in tokens(t) if x[1] > at)[0] == "}"
        return t[:at + 1] + text + ("\n" + " " * (text.index('"') - 3) if empty else ",") + t[at + 1:]
    old = find(t, [group, name])
    if old:
        return t[:old[0]] + shown(value, 4) + t[old[1]:]
    there = find(t, [group])
    if there:
        return first(there[0], "\n    " + json.dumps(name) + ": " + shown(value, 4))
    return first(next(tokens(t))[1], "\n  " + json.dumps(group) + ": " + shown({name: value}, 2))


def settings(path, model, port, context):
    """one provider more. Returns False if somebody has to do it by hand"""
    t = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    t = t if t.strip() else '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'
    url, limit = f"http://127.0.0.1:{port}/v1", dict(context=context, output=8192)
    title = os.path.basename(model.rstrip("/")).replace("-MLX", "").replace("-", " ")
    one = dict(npm="@ai-sdk/openai-compatible", name="This Mac (Trio)", options=dict(baseURL=url), models={model: dict(name=title, limit=limit)})
    two = dict(name="This Mac (Trio)", package="@opencode/ai/providers/openai-compatible", settings=dict(baseURL=url), models={model: dict(name=title, capabilities=dict(tools=True), limit=limit)})
    try:
        was = loads(t)
        group = "providers" if "providers" in was and "provider" not in was else "provider"      # as OpenCode 2 writes it, or as 1 does, which both understand
        value = two if group == "providers" else one
        if was.get(group, {}).get("trio") == value:
            return True
        new = put(t, group, "trio", value)
        if loads(new) != dict(was, **{group: dict(was.get(group, {}), trio=value)}):
            raise ValueError("it did not come out right")
    except (ValueError, KeyError, StopIteration, TypeError, AttributeError) as e:
        print(f"{path} cannot be changed safely ({e}). Please add this yourself:\n" + json.dumps(dict(provider=dict(trio=one)), indent=2))
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and not os.path.exists(path + ".before-trio"):
        shutil.copy2(path, path + ".before-trio")
    real = os.path.realpath(path)
    with open(real + ".part", "w", encoding="utf-8") as f:
        f.write(new)
    os.replace(real + ".part", real)
    print(f"added {title} to {path}")
    return True


def always(folder, port, env):
    """a plugin that starts the model when OpenCode needs it"""
    to, uv = os.path.join(folder, "plugins", "trio.js"), shutil.which("uv", path=env["PATH"]) or shutil.which("uv")
    about = dict(llm=os.path.join(HERE, "llm"), log=os.path.join(HERE, "build", "server.log"), port=port, path=os.path.dirname(uv) if uv else "")
    text = open(os.path.join(HERE, "opencode.js"), encoding="utf-8").read().replace("SETTINGS", json.dumps(about, ensure_ascii=False), 1)
    os.makedirs(os.path.dirname(to), exist_ok=True)
    os.makedirs(os.path.dirname(about["log"]), exist_ok=True)
    if not os.path.exists(to) or open(to, encoding="utf-8").read() != text:
        with open(to + ".part", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(to + ".part", to)
        print(f"from now on OpenCode starts the model by itself: {to}")


def surroundings():
    """the environment as it was before uv added its Python: what OpenCode runs in a project has to find the project's own"""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV", "UV_RUN_RECURSION_DEPTH", "TRIO_PATH", "TRIO_VENV")}
    env["PATH"] = os.environ.get("TRIO_PATH") or env.get("PATH", "")
    if os.environ.get("TRIO_VENV"):
        env["VIRTUAL_ENV"] = os.environ["TRIO_VENV"]
    return env


def ask(port, path, body=None, wait=5):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=wait) as f:
        return json.load(f)


def running(port):
    try:
        return ask(port, "/health").get("status") == "ok"
    except (OSError, ValueError, AttributeError):
        return False


def serve(model, port, log, more):
    """starts the model and waits until it can answer. Returns the process"""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen(["bash", os.path.join(HERE, "llm"), "serve", model, "--port", str(port), *more], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    s, done = time.time(), []

    def first():
        while p.poll() is None and not running(port):
            time.sleep(0.5)
        try:                                                             # the first question gets everything ready
            done.append(ask(port, "/v1/chat/completions", dict(model=model, messages=[dict(role="user", content="Hi")], max_tokens=1), 900))
        except (OSError, ValueError) as e:
            done.append(e)
    t = threading.Thread(target=first, daemon=True)
    t.start()
    try:
        while t.is_alive() and p.poll() is None:
            print(f"\rgetting the model ready ... {time.time() - s:.0f} s ", end="", flush=True)
            t.join(1)
    except BaseException:
        stop(p)
        raise
    print("\r" + " " * 50 + "\r", end="", flush=True)
    if p.poll() is None and done and isinstance(done[0], dict):
        return p
    stop(p)
    print(f"the model did not start{f' ({done[0]})' if done else ''}. The end of {log}:\n" + "".join(open(log, errors="replace").readlines()[-15:]))
    return None


def stop(p):
    """what serve() started, and nothing else"""
    for s in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, s)
            p.wait(10)
            return
        except (ProcessLookupError, PermissionError):
            return
        except subprocess.TimeoutExpired:
            pass


def main():
    ap = argparse.ArgumentParser(description="OpenCode with a model on this Mac. What is not known here goes to OpenCode.", prog="llm code")
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8437)
    ap.add_argument("--context", type=int, default=32768, help="how many tokens a talk may have before OpenCode shortens it")
    ap.add_argument("--think", action="store_true", help="the model thinks before it answers: slower, sometimes better")
    ap.add_argument("--settings", help="OpenCode's settings, if they are not where they usually are")
    ap.add_argument("--always", action="store_true", help="from now on OpenCode starts the model by itself, however it is opened: adds one plugin next to its settings")
    ap.add_argument("--only-settings", action="store_true", help="adds the model to OpenCode's settings and ends")
    a, more = ap.parse_known_args()
    folder = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "opencode")
    path = a.settings or next((p for p in (os.path.join(folder, n) for n in ("opencode.json", "opencode.jsonc")) if os.path.exists(p)), os.path.join(folder, "opencode.json"))
    home, env = os.path.expanduser("~/.opencode/bin"), surroundings()
    if a.only_settings:
        if not settings(path, a.model, a.port, a.context):
            return 1
        if a.always:
            always(os.path.dirname(path), a.port, env)
        return 0
    program = shutil.which("opencode", path=env["PATH"]) or shutil.which("opencode", path=os.pathsep.join([home, "/opt/homebrew/bin", "/usr/local/bin"]))
    if not program:
        print("OpenCode is not on this Mac yet: https://opencode.ai")
        return 1
    version = re.search(r"(\d+)\.\d+", subprocess.run([program, "--version"], capture_output=True, text=True, env=env).stdout)
    new = bool(version) and int(version[1]) >= 2
    if not settings(path, a.model, a.port, a.context):
        return 1
    if a.always:
        always(os.path.dirname(path), a.port, env)
    mine = None
    if not running(a.port):
        mine = serve(a.model, a.port, os.path.join(HERE, "build", "server.log"), ["--think"] * a.think)
        if not mine:
            return 1

    def end(*_):
        raise SystemExit(1)
    try:
        for s in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(s, end)
        if new:                                                          # its server may run already, with the settings from before
            subprocess.run([program, "reload"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, env=env)
        named = any(x in ("-m", "--model") or x.startswith("--model=") for x in more)
        if new and not named:
            print("choose the model once with /models: This Mac (Trio)")
            time.sleep(2)
        signal.signal(signal.SIGINT, signal.SIG_IGN)                     # Ctrl-C is for OpenCode
        return subprocess.call([program, *([] if new or named else ["-m", f"trio/{a.model}"]), *more], env=env, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    except subprocess.TimeoutExpired:
        return 1
    finally:
        if mine:
            stop(mine)


if __name__ == "__main__":
    sys.exit(main())
