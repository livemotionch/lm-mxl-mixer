#!/usr/bin/env python3
"""GPU copies of flows (2.6, docs/gpu-backend.md §13) end to end, on a host
with an NVIDIA GPU, everything in containers.

Two mixers draw the same show from the same 16 input flows at the same
time: mixer A with MIXER_GPU_FLOWS=auto (inputs from their GPU copies, which
`mxl-gpu-agent` fills; outputs published as GPU copies), mixer B with
MIXER_GPU_FLOWS=off (2.5). Inputs: 12 `mxl-gpu-test host-writer` flows (each
grain one 32-bit tag of its index), 3 `mxl-pattern` flows and one v210a
`mxl-pattern --key` flow (distinct pictures per flow and index).

    python3 tests/gpu_flows_e2e.py [--image gfm-mixer:dev] [--agent mxl-gpu-agent] \\
        [--root /dev/shm/gfm] [--prefix gfm] [--secs 20]

Checks:

  1. A's inputs come from their GPU copies (counters), B's from host memory;
  2. A's and B's outputs are bit-identical grain by grain (mxl-grab --sums
     on PGM, PVW, clean, both scenes over the same indices);
  3. the GPU copy of A's PGM equals its host grain (`mxl-gpu-test gpu-reader
     --verify host`: host_same > 0, host_diff 0);
  4. the agent killed in the middle of a capture: A falls back to host
     memory (fallback counters), its outputs stay identical to B's, no
     output grain missed beyond B's; the agent started again: A takes the
     copies again (a new generation, imported again).

Every container is named `<prefix>-…` and labelled `<prefix>=1`; they are
removed at the end. The read offset is 3 grains (the host writers commit a
grain at the end of its period; frames skipped under load), so both mixers draw the same input grains.
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="gfm-mixer:dev")
ap.add_argument("--agent", default="mxl-gpu-agent")
ap.add_argument("--root", default="/dev/shm/gfm")
ap.add_argument("--prefix", default="gfm")
ap.add_argument("--secs", type=float, default=20)
ap.add_argument("--keep", action="store_true", help="leave the containers running")
ap.add_argument("--mode-a", default="auto", help="MIXER_GPU_FLOWS of mixer A (off: a control run, both as 2.5)")
ap.add_argument("--host-a", default="always", help="MIXER_GPU_FLOWS_HOST of mixer A (on-demand: checked too)")
ap.add_argument("--only-compare", action="store_true", help="only the comparison of A and B (no agent kill)")
args = ap.parse_args()
P, ROOT = args.prefix, args.root
GPU = ["--runtime", "nvidia", "--gpus", "all"]
failures = []


def sh(cmd, check=True, capture=True):
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {r.returncode} {r.stderr}")
    return r.stdout if capture else ""


def docker(*a, check=True):
    return sh(["sudo", "docker", *a], check=check)


def run(name, *a, gpu=False, image=None, env=None, ports=(), entry=None):
    cmd = ["run", "-d", "--name", f"{P}-{name}", "--label", f"{P}=1", "--user", "1000:1000", "-v", f"{ROOT}:/mxg"]
    if gpu:
        cmd += GPU
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    for host, cont in ports:
        cmd += ["-p", f"127.0.0.1:{host}:{cont}"]
    if entry:
        cmd += ["--entrypoint", entry]
    docker(*cmd, image, *a)


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def call(port, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1{path}", data, {"content-type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=10) as r:
        raw = r.read()
        return json.loads(raw) if raw[:1] in (b"{", b"[") else raw.decode()


def cleanup():
    ids = docker("ps", "-aq", "--filter", f"label={P}=1").split()
    if ids:
        docker("rm", "-f", *ids, check=False)


def flow_of(domain, label):
    for d in os.listdir(f"{ROOT}/{domain}"):
        if d.endswith(".mxl-flow"):
            if json.load(open(f"{ROOT}/{domain}/{d}/flow_def.json"))["label"] == label:
                return d[: -len(".mxl-flow")]
    return None


def sums(domain, flow, secs, out):
    """mxl-grab --sums in a container: {index: hash or 'missing'}."""
    name = f"{P}-sums-{uuid.uuid4().hex[:6]}"
    r = subprocess.run(["sudo", "docker", "run", "--rm", "--name", name, "--label", f"{P}=1", "--user", "1000:1000",
                        "-v", f"{ROOT}:/mxg", "--entrypoint", "/usr/local/bin/mxl-grab", args.image,
                        f"/mxg/{domain}", flow, "--sums", str(secs)], capture_output=True, text=True)
    d = {}
    for l in r.stdout.split("\n"):
        p = l.split()
        if len(p) >= 2:
            d[int(p[0])] = p[1] if len(p) == 2 or p[2] == "0" else "invalid"
    out[(domain, flow)] = d


def compare(label, a, b):
    """Over the indices both wrote: the same hash. A grain one of them
    missed (a frame skipped under load) is counted apart."""
    bad = ("missing", "overrun", "invalid")
    common = sorted(set(a) & set(b))
    both = [i for i in common if a[i] not in bad and b[i] not in bad]
    same = sum(1 for i in both if a[i] == b[i])
    diff = [i for i in both if a[i] != b[i]]
    missing_a = sum(1 for i in common if a[i] in bad)
    missing_b = sum(1 for i in common if b[i] in bad)
    check(f"{label}: A's grains are B's", len(both) > 0 and not diff,
          f"{same} identical of {len(both)} both wrote, {len(diff)} differ (first {diff[:3]}); "
          f"of {len(common)} indices A missed {missing_a}, B {missing_b}")
    return same, len(diff), missing_a, missing_b


def counters(port):
    st = call(port, "GET", "/state")
    return {i["id"]: i["counters"] for i in st["engine"]["inputs"]}, st["engine"]


def main():
    cleanup()
    sh(["sudo", "rm", "-rf", ROOT])
    sh(["sudo", "install", "-d", "-o", "1000", "-g", "1000", "-m", "2775", ROOT])
    for d in ["src", "state-a", "state-b"]:
        os.makedirs(f"{ROOT}/{d}", exist_ok=True)
    src_domain = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{P}-src"))
    json.dump({"id": src_domain, "label": f"{P} host writers"}, open(f"{ROOT}/src/domain_def.json", "w"))

    # Inputs: 12 host writers, 3 patterns, 1 v210a pattern.
    hw = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{P}-hw-{k}")) for k in range(12)]
    loop = "".join(f"/opt/mxl-gpu/bin/mxl-gpu-test host-writer --domain /mxg/src --flow {f} > /dev/null & " for f in hw)
    run("writers", "-c", loop + "wait", image=args.agent, entry="/bin/sh")
    run("pattern", "/mxg/pat", "--flows", "3", "--format", "1080p50", "--label", "GFM", "--seed", f"{P}-pat",
        image=args.image, entry="/usr/local/bin/mxl-pattern")
    run("keysrc", "/mxg/key", "--flows", "1", "--format", "1080p50", "--key", "--label", "GFM Key", "--seed", f"{P}-key",
        image=args.image, entry="/usr/local/bin/mxl-pattern")
    time.sleep(3)
    pat = [d[: -len(".mxl-flow")] for d in sorted(os.listdir(f"{ROOT}/pat")) if d.endswith(".mxl-flow")]
    key = [d[: -len(".mxl-flow")] for d in sorted(os.listdir(f"{ROOT}/key")) if d.endswith(".mxl-flow")]
    # The patterns' video flows (their domains also have none else).
    pat = [f for f in pat if "video" in json.load(open(f"{ROOT}/pat/{f}.mxl-flow/flow_def.json")).get("format", "")]
    key = [f for f in key if "video" in json.load(open(f"{ROOT}/key/{f}.mxl-flow/flow_def.json")).get("format", "")]
    dom = lambda d: json.load(open(f"{ROOT}/{d}/domain_def.json"))["id"]
    routes = [(src_domain, f) for f in hw] + [(dom("pat"), f) for f in pat] + [(dom("key"), f) for f in key]
    check("16 input flows", len(routes) == 16, f"{len(hw)} host writers, {len(pat)} patterns, {len(key)} v210a")
    run("agent", "--domain", "/mxg/src", "--domain", "/mxg/pat", "--domain", "/mxg/key", "--stats-s", "5",
        gpu=True, image=args.agent)

    ports = {"a": (18291, 13391), "b": (18292, 13392)}
    for m, mode in [("a", args.mode_a), ("b", "off")]:
        json.dump([{"role": "receiver", "key": f"in-{k + 1}", "master_enable": True, "peer_id": None,
                    "mxl_domain_id": d, "mxl_flow_id": f} for k, (d, f) in enumerate(routes)],
                  open(f"{ROOT}/state-{m}/connections.json", "w"))
        run(f"mixer-{m}", gpu=True, image=args.image, ports=[(ports[m][0], 8180), (ports[m][1], 3332)], env={
            "NVIDIA_DRIVER_CAPABILITIES": "compute,graphics,utility",
            "MXL_DOMAIN_SCAN_PATH": "/mxg", "MXL_OUTPUT_DOMAIN_DIR": f"/mxg/mixer-{m}", "MIXER_STATE_DIR": f"/mxg/state-{m}",
            "NMOS_SEED": f"{P}-mixer-{m}", "MIXER_INPUTS": "16", "MIXER_SCENES": "2", "MIXER_MES": "1",
            "MIXER_BACKEND": "gpu", "MIXER_GPU_FLOWS": mode, "MIXER_GPU_FLOWS_HOST": args.host_a if m == "a" else "always", "MIXER_READ_OFFSET_GRAINS": "3", "MIXER_THREADS": "4",
            "LOG_LEVEL": "info"})
    web = {m: p[0] for m, p in ports.items()}
    for m in web:
        for _ in range(100):
            try:
                call(web[m], "GET", "/health")
                break
            except Exception:
                time.sleep(0.2)
        h = call(web[m], "GET", "/health")
        check(f"mixer {m.upper()} up on the GPU", h["backend"] == "gpu", f"{h['backend']} {h['adapter']}")

    # The show: scene 1 a 4x4 grid of the 16 inputs (PGM), scene 2 input 13
    # with two boxes and the v210a input keyed over it (PVW).
    grid = [{"source": f"in-{k + 1}", "x": (k % 4) / 4, "y": (k // 4) / 4, "w": 0.25, "h": 0.25, "fit": "stretch", "rate_ms": 0}
            for k in range(16)]
    pip = [{"source": "in-13", "rate_ms": 0},
           {"source": "in-1", "x": 0.6, "y": 0.06, "w": 0.35, "h": 0.35, "fit": "stretch", "rate_ms": 0,
            "border": {"width": 4, "color": "#ffffff"}},
           {"source": "in-14", "x": 0.05, "y": 0.06, "w": 0.3, "h": 0.3, "fit": "stretch", "rate_ms": 0},
           {"source": "in-16", "key": "alpha", "rate_ms": 0}]
    for m in web:
        call(web[m], "PUT", "/scenes/scene-1/layers", grid)
        call(web[m], "PUT", "/scenes/scene-2/layers", pip)
        call(web[m], "POST", "/mixer/program", {"me": 1, "source": "scene-1"})
        call(web[m], "POST", "/mixer/preview", {"me": 1, "source": "scene-2"})
    print("waiting for the GPU copies (agent) and the readers", flush=True)
    time.sleep(8)

    # 1. Where the inputs come from.
    ca0, ea0 = counters(web["a"])
    cb0, eb0 = counters(web["b"])
    time.sleep(5)
    ca1, ea1 = counters(web["a"])
    cb1, eb1 = counters(web["b"])
    # (The inputs' counters are published every 25 frames: each against its own.)
    frames = {k: ca1[k]["frames"] - ca0[k]["frames"] for k in ca1}
    gpu = {k: ca1[k]["gpu_copy"] - ca0[k]["gpu_copy"] for k in ca1}
    fb = {k: ca1[k]["gpu_copy_fallback"] - ca0[k]["gpu_copy_fallback"] for k in ca1}
    check("A: every input from its GPU copy", all(frames[k] > 0 and gpu[k] >= frames[k] - 2 for k in ca1),
          f"{min(frames.values())}–{max(frames.values())} frames per input; {min(gpu.values())}–{max(gpu.values())} from GPU copies, "
          f"{sum(fb.values())} fallbacks in all")
    check("B: no GPU copies", all(c["gpu_copy"] == 0 for c in cb1.values()) and eb1["gpu_flows"].startswith("off"), eb1["gpu_flows"])
    check("A: GPU flows on", ea1["gpu_flows"] == "on", ea1["gpu_flows"])
    outs = {o["key"]: o for o in ea1["outputs"]}
    check("A: every output published as a GPU copy", all(o["gpu_copy"] > 0 for o in outs.values()),
          ", ".join(f"{k} {o['gpu_copy']}" for k, o in outs.items()))

    if args.host_a == "on-demand":
        # No core reader reads A's outputs yet: host grains without payload.
        st = {o["key"]: o for o in call(web["a"], "GET", "/state")["engine"]["outputs"]}
        check("on-demand: A's host grains skipped while no core reader reads them",
              all(o["host_skipped"] > 0 for o in st.values()),
              ", ".join(f"{k} {o['host_skipped']} of {o['frames']}" for k, o in st.items()))
        before = st

    # 2. Bit-identical outputs (and 3. the GPU copy of PGM is its host grain).
    labels = {"pgm": "VM PGM Video", "pvw": "VM PVW Video", "clean": "VM Clean Video",
              "scene-1": "VM Scene 1 Video", "scene-2": "VM Scene 2 Video"}
    flows = {m: {k: flow_of(f"mixer-{m}", l) for k, l in labels.items()} for m in web}
    got = {}
    ts = [threading.Thread(target=sums, args=(f"mixer-{m}", flows[m][k], args.secs, got)) for m in web for k in labels]
    gr = subprocess.Popen(["sudo", "docker", "run", "--rm", "--name", f"{P}-gpu-reader", "--label", f"{P}=1", "--user", "1000:1000",
                           *GPU, "-v", f"{ROOT}:/mxg", "--entrypoint", "/opt/mxl-gpu/bin/mxl-gpu-test", args.agent,
                           "gpu-reader", "--domain", "/mxg/mixer-a", "--flow", flows["a"]["pgm"], "--verify", "host"],
                          stdout=subprocess.PIPE, text=True)
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    docker("stop", "-t", "1", f"{P}-gpu-reader", check=False)
    lines = [json.loads(l) for l in gr.stdout.read().split("\n") if l.startswith("{")]
    tot = lambda k: sum(l.get(k, 0) for l in lines)
    for k in labels:
        compare(k, got[(f"mixer-a", flows["a"][k])], got[(f"mixer-b", flows["b"][k])])
    if args.host_a == "on-demand":
        # Read by mxl-grab meanwhile: valid host grains after the first ones.
        for k in labels:
            g = got[(f"mixer-a", flows["a"][k])]
            invalid = sum(1 for v in g.values() if v == "invalid")
            check(f"on-demand: {k} read by a core reader: valid host grains", invalid <= 50 and len(g) - invalid > 0,
                  f"{len(g) - invalid} valid, {invalid} invalid (before the reader was seen)")
    check("A's PGM: its GPU copy is its host grain", tot("host_same") > 0 and tot("host_diff") == 0 and tot("corrupt") == 0,
          f"host_same {tot('host_same')}, host_diff {tot('host_diff')}, corrupt {tot('corrupt')}, from the GPU copy {tot('dev_ok')}, "
          f"host fallbacks {tot('fb_ok')}")
    if not lines:
        print("gpu-reader said nothing", flush=True)

    if args.only_compare:
        if not args.keep:
            cleanup()
        print("OK" if not failures else f"FAILED: {failures}")
        sys.exit(1 if failures else 0)

    # 4. The agent killed in the middle, started again.
    h0 = {m: call(web[m], "GET", "/health") for m in web}
    ca0, _ = counters(web["a"])
    got = {}
    ts = [threading.Thread(target=sums, args=(f"mixer-{m}", flows[m][k], 3 * args.secs / 2, got)) for m in web for k in ["pgm", "scene-2"]]
    for t in ts:
        t.start()
    time.sleep(args.secs / 2)
    docker("kill", f"{P}-agent")
    print("agent killed", flush=True)
    time.sleep(args.secs / 2)
    ca1, _ = counters(web["a"])
    docker("start", f"{P}-agent")
    print("agent started again", flush=True)
    for t in ts:
        t.join()
    time.sleep(3)
    ca2, _ = counters(web["a"])
    h1 = {m: call(web[m], "GET", "/health") for m in web}
    fb = sum(ca1[k]["gpu_copy_fallback"] - ca0[k]["gpu_copy_fallback"] for k in ca1)
    back = min(ca2[k]["gpu_copy"] - ca1[k]["gpu_copy"] for k in ca1)
    check("agent killed: A's inputs from host memory meanwhile", fb > 0, f"{fb} input frames from host memory instead")
    check("agent started again: A's inputs from GPU copies again", back > 0, f"at least {back} frames per input from GPU copies after")
    for k in ["pgm", "scene-2"]:
        compare(f"{k} through the kill", got[(f"mixer-a", flows["a"][k])], got[(f"mixer-b", flows["b"][k])])
    for m in web:
        print(f"mixer {m.upper()}: missed {h1[m]['missed'] - h0[m]['missed']}, late {h1[m]['late'] - h0[m]['late']} during the kill run",
              flush=True)
    check("A missed no more output grains than B",
          h1["a"]["missed"] - h0["a"]["missed"] <= h1["b"]["missed"] - h0["b"]["missed"],
          f"A {h1['a']['missed'] - h0['a']['missed']}, B {h1['b']['missed'] - h0['b']['missed']}")

    # GPU time per frame (both mixers share the GPU, as does anything else on it).
    for m in web:
        g = call(web[m], "GET", "/state")["engine"]["gpu"]
        n = max(g["frames"], 1)
        print(f"mixer {m.upper()}: GPU per frame: uploads done {g['upload_ms'] / n:.2f} ms, drawing {g['draw_ms'] / n:.2f}, "
              f"downloads {g['download_ms'] / n:.2f}; uploaded {g['uploaded_bytes'] / n / 1e6:.1f} MB, "
              f"copied on the GPU {g['device_copied_bytes'] / n / 1e6:.1f} MB", flush=True)

    if not args.keep:
        cleanup()
    print("OK" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)


try:
    main()
except Exception:
    if not args.keep:
        cleanup()
    raise
