#!/usr/bin/env python3
"""An update without interruption, end to end (src/handover.rs).

Mixer A runs with three `mxl-pattern` inputs, a programme and a keyer on
air. Mixer B starts as a standby on the same output domain, seed and state
directory (as the orchestrator starts the new version), takes over A's state
and A's flows at a grain, and A stops. `mxl-grab --sums` reads every
programme grain meanwhile: none may be missing or invalid.

    BIN=target/release LD_LIBRARY_PATH=/opt/mxl/lib python3 tests/handover_e2e.py [/Volumes/mxl/lmho]

BIN_A (default BIN) is where mixer A's binary is: an older version handing
over to this one (e.g. 2.8.3, whose state still has TSL receivers).

Exit status 0 when every check passes. Needs libmxl and a tmpfs (the
default is a directory below /dev/shm).
"""
import json, math, os, shutil, signal, subprocess, sys, time, urllib.request

BIN = os.environ.get("BIN", "target/release")
BIN_A = os.environ.get("BIN_A", BIN)
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/lm-mxl-mixer-handover"
FMT = os.environ.get("E2E_FORMAT", "720p50")
PORTS = {"a": (18281, 13433), "b": (18282, 13435)}
procs, failures = [], []


def call(method, url, body=None, ok=(200,)):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"content-type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw.decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if e.code in ok:
            return e.code, json.loads(body) if body[:1] == "{" else body
        raise RuntimeError(f"{method} {url}: {e.code} {body}")


def api(m, path):
    return f"http://127.0.0.1:{PORTS[m][0]}/api/v1{path}"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def wait(what, f, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        try:
            v = f()
            if v:
                return v
        except Exception:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {what}")


def mixer(name, env, extra=None):
    e = dict(env)
    e.update({"WEB_PORT": str(PORTS[name][0]), "NMOS_PORT": str(PORTS[name][1])})
    e.update(extra or {})
    p = subprocess.Popen([f"{BIN_A if name == 'a' else BIN}/lm-mxl-mixer"], env=e, stderr=open(f"{ROOT}/{name}.log", "w"))
    procs.append(p)
    wait(f"mixer {name}", lambda: call("GET", api(name, "/health"))[0] == 200)
    return p


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(f"{ROOT}/state")
    pat = subprocess.Popen([f"{BIN}/mxl-pattern", f"{ROOT}/pattern", "--flows", "3", "--format", FMT,
                            "--label", "HO"], stdout=subprocess.PIPE, text=True)
    procs.append(pat)
    flows = [pat.stdout.readline().split()[0] for _ in range(3)]
    env = dict(os.environ)
    for k in ["NMOS_REGISTRY_ADDRESS", "NMOS_REGISTRY_PORT", "PREVIEW_PUBLISH_URL", "LM_HANDOVER"]:
        env.pop(k, None)
    env.update({
        "MXL_DOMAIN_SCAN_PATH": ROOT, "MXL_OUTPUT_DOMAIN_DIR": f"{ROOT}/mixer", "MIXER_STATE_DIR": f"{ROOT}/state",
        "MIXER_FORMAT": FMT, "MIXER_INPUTS": "3", "MIXER_MES": "1", "MIXER_KEYERS_PER_ME": "1", "MIXER_DSKS": "1",
        "NMOS_SEED": "handover-mixer", "MIXER_THREADS": "2", "LOG_LEVEL": "info", "MXL_CLEANUP_ON_EXIT": "true",
        # Set on instances of 2.8 and older; ignored since 2.9 (no TSL out).
        "TSL_TARGETS": "127.0.0.1:8900",
    })
    # A standby with nobody writing its flows starts active.
    lonely = mixer("b", env, {"LM_HANDOVER": "standby"})
    check("a standby without another writer starts active",
          call("GET", api("b", "/handover"))[1]["phase"] in ("active", "activating"))
    lonely.send_signal(signal.SIGTERM)
    lonely.wait(10)
    procs.remove(lonely)
    shutil.rmtree(f"{ROOT}/state")
    os.makedirs(f"{ROOT}/state")

    a = mixer("a", env)
    domain = json.load(open(f"{ROOT}/pattern/domain_def.json"))["id"]
    node = f"http://127.0.0.1:{PORTS['a'][1]}"
    receivers = {r["label"]: r for r in call("GET", f"{node}/x-nmos/node/v1.3/receivers")[1]}
    senders = {s["label"]: s for s in call("GET", f"{node}/x-nmos/node/v1.3/senders")[1]}
    for i in range(3):
        r = receivers[f"VM In {i + 1} Video"]
        call("PATCH", f"{node}/x-nmos/connection/v1.2/single/receivers/{r['id']}/staged", {
            "master_enable": True, "activation": {"mode": "activate_immediate"},
            "transport_params": [{"mxl_domain_id": domain, "mxl_flow_id": flows[i]}]})
    pgm = call("GET", f"{node}/x-nmos/connection/v1.2/single/senders/{senders['VM PGM Video']['id']}/active")[1][
        "transport_params"][0]["mxl_flow_id"]
    call("POST", api("a", "/mixer/program"), {"source": "in-2"})
    call("POST", api("a", "/mixer/preview"), {"source": "in-3"})
    call("PATCH", api("a", "/keyers/me-1-key-1"), {"source": "in-1"})
    call("POST", api("a", "/keyers/me-1-key-1/cut"), {"on": True})
    # A 2.8 mixer keeps TSL receivers in its state (and the snapshot); 404 since 2.9.
    call("PUT", api("a", "/tally/receivers"), {"targets": ["127.0.0.1:8901"]}, ok=(200, 404))
    time.sleep(1.5)
    before = call("GET", api("a", "/state"))[1]["mes"][0]

    # Every programme grain from now on, over the whole handover.
    sums = subprocess.Popen([f"{BIN}/mxl-grab", f"{ROOT}/mixer", pgm, "--sums", "12"], stdout=subprocess.PIPE,
                            text=True)
    procs.append(sums)
    time.sleep(1)

    check("A holds its presence lock", os.path.exists(f"{ROOT}/state/.mxl-handover.lock"))
    b = mixer("b", env, {"LM_HANDOVER": "standby"})
    st = call("GET", api("b", "/handover"))[1]
    check("B is a standby", st["phase"] == "standby", st["phase"])
    code, _ = call("POST", api("b", "/mixer/cut"), {}, ok=(503,))
    check("a standby refuses control", code == 503, code)
    check("A is active", call("GET", api("a", "/handover"))[1]["phase"] == "active")

    # Something moving: no freeze until it ended.
    call("POST", api("a", "/keyers/me-1-key-1/auto"), {})
    code, body = call("POST", api("a", "/handover/freeze"), {}, ok=(409,))
    check("no freeze while a keyer fades", code == 409 and body.get("code") == "busy", body)
    wait("the fade to end", lambda: not call("GET", api("a", "/handover"))[1]["busy"])
    call("POST", api("a", "/keyers/me-1-key-1/cut"), {"on": True})
    time.sleep(0.2)

    t0 = time.time()
    snap = wait("freeze", lambda: call("POST", api("a", "/handover/freeze"), {"timeout_ms": 20000})[1])
    code, _ = call("POST", api("a", "/mixer/cut"), {}, ok=(503,))
    check("a frozen mixer refuses control", code == 503, code)
    loaded = call("POST", api("b", "/handover/load"), snap["snapshot"])[1]
    check("state loaded without warnings", loaded["warnings"] == [], loaded["warnings"])
    wait("B ready", lambda: call("GET", api("b", "/handover"))[1]["ready"])
    st = call("GET", api("a", "/handover"))[1]
    rate = st["grain_rate"]
    at = st["index"] + math.ceil(rate["numerator"] / rate["denominator"])
    call("POST", api("a", "/handover/release"), {"at": at})
    call("POST", api("b", "/handover/activate"), {"at": at})
    wait("B writes", lambda: call("GET", api("b", "/handover"))[1]["last_written"] >= at)
    st_a = call("GET", api("a", "/handover"))[1]
    check("A released at the grain", st_a["phase"] == "released" and st_a["last_written"] == at - 1, st_a)
    a.send_signal(signal.SIGTERM)
    a.wait(15)
    procs.remove(a)
    call("POST", api("b", "/handover/register"), {})
    took = time.time() - t0
    check("B is active", call("GET", api("b", "/handover"))[1]["phase"] == "active")
    check("the output domain stayed", os.path.isdir(f"{ROOT}/mixer"))
    print(f"     handover at grain {at}, {took:.2f} s from freeze to register")

    after = call("GET", api("b", "/state"))[1]["mes"][0]
    check("B has A's programme and preview", (after["program"], after["preview"]) == (before["program"], before["preview"]),
          f"{after['program']} {after['preview']}")
    check("B has A's keyer on air", after["keyers"][0]["on"] and before["keyers"][0]["on"],
          json.dumps(after["keyers"][0])[:200])
    tally = {t["id"]: t for t in call("GET", api("b", "/tally"))[1]}
    check("B's tally: the programme and the keyer's source red, the preview green",
          tally["in-2"]["program"] and tally["in-1"]["program"] and tally["in-3"]["preview"],
          json.dumps(tally)[:200])
    check("B's state has no TSL receivers", "tally_targets" not in call("GET", api("b", "/state"))[1])

    out, _ = sums.communicate(timeout=30)
    procs.remove(sums)
    rows = [l.split() for l in out.splitlines() if l.strip() and l.split()[0].isdigit()]
    idx = [int(r[0]) for r in rows]
    gaps = [(p, n) for p, n in zip(idx, idx[1:]) if n != p + 1]
    bad = [r for r in rows if len(r) != 3 or r[2] != "0"]
    check("programme grains around the handover", idx and idx[0] < at - 10 and idx[-1] > at + 10,
          f"{idx[:1]}..{idx[-1:]} at {at}")
    check("no programme grain missing", not gaps, gaps[:5])
    check("no programme grain invalid", not bad, bad[:5])
    # mxl-pattern repeats every 50 grains: B's first grains are the picture
    # A drew 50 grains earlier (the same state, the same inputs).
    h = {int(r[0]): r[1] for r in rows if len(r) == 3}
    pairs = [(i, h.get(i), h.get(i - 50)) for i in range(at, at + 100)]
    check("B draws what A drew", all(x and x == y for _, x, y in pairs), [p for p in pairs if p[1] != p[2]][:3])

    code, _ = call("POST", api("b", "/mixer/cut"), {})
    check("B takes control", code == 200)
    log = open(f"{ROOT}/a.log").read()
    check("A left the state to B", "leaving the state and the output domain" in log)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        failures.append(str(e))
        print(f"FAIL {e}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(10)
            except Exception:
                p.kill()
    print(f"{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)
