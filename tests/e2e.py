#!/usr/bin/env python3
"""End-to-end test with real MXL flows on a tmpfs.

Starts `mxl-pattern` (3 colour sources and one v210a fill+key source) and the
mixer in a scan directory on a tmpfs, routes the mixer's receivers over its own
IS-05 API, drives it over its REST API and checks the pixels of its PGM, PVW and
clean-feed flows with `mxl-grab`:

  cut, mix (T-bar halfway), hard wipe (T-bar), auto mix to the end, DSK (linear
  key from the v210a source) on PGM but not on the clean feed, a premultiplied
  fill+key source (its flow's tag, the state, the override), FTB, the
  programme of a second ME re-entered into ME 1, a PiP box, an input and an
  ME added and removed at run time (receivers, senders, pictures), a scene
  (layers keyed with their alpha, its own output, on PGM, tally), no missed
  output grains, metrics, NMOS resources, config export/import.

    BIN=target/release LD_LIBRARY_PATH=/opt/mxl/lib python3 tests/e2e.py [/Volumes/mxl/lmtest]

Exit status 0 when every check passes. Needs libmxl (LD_LIBRARY_PATH) and a
tmpfs (the default is a directory below /dev/shm).
"""
import json, os, shutil, signal, struct, subprocess, sys, time, urllib.request, zlib

BIN = os.environ.get("BIN", "target/release")
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/lm-mxl-mixer-e2e"
WEB, NMOS = int(os.environ.get("E2E_WEB_PORT", "18181")), int(os.environ.get("E2E_NMOS_PORT", "13333"))
FMT = os.environ.get("E2E_FORMAT", "720p50")
W, H = {"720p50": (1280, 720), "1080p50": (1920, 1080)}[FMT]
API = f"http://127.0.0.1:{WEB}/api/v1"
procs, failures = [], []


def call(method, url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"content-type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read()
            return json.loads(raw) if raw[:1] in (b"{", b"[") else raw.decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url}: {e.code} {e.read().decode()}")


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def ycbcr(r, g, b):
    """BT.709 video range, 10 bit (as the mixer converts fills)."""
    r, g, b = r / 255, g / 255, b / 255
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (round(64 + 876 * y), round(512 + 896 * (b - y) / 1.8556), round(512 + 896 * (r - y) / 1.5748))


COLOURS = [0xC02020, 0x20A020, 0x2040C0, 0xC0C020]
C = [ycbcr(c >> 16, (c >> 8) & 255, c & 255) for c in COLOURS]
BLACK = (64, 512, 512)


def grab(domain, flow, *points):
    out = subprocess.run([f"{BIN}/mxl-grab", domain, flow] + [f"{x},{y}" for x, y in points],
                         capture_output=True, text=True, timeout=10).stdout.split("\n")
    vals = [tuple(int(v) for v in l.split()[1:]) for l in out[1:] if l.strip()]
    return vals


def near(a, b, tol=3):
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def mid(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


def png(w, h, rgba_of):
    """An RGBA PNG (no imaging library): rgba_of(x, y) -> (r, g, b, a)."""
    rows = b"".join(b"\x00" + b"".join(bytes(rgba_of(x, y)) for x in range(w)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def upload(url, data):
    req = urllib.request.Request(url, data, {"content-type": "image/png"}, method="PUT")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def labels_of(node, kind):
    return {r["label"] for r in call("GET", f"{node}/x-nmos/node/v1.3/{kind}")}


def settle():
    time.sleep(0.3)


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    os.makedirs(f"{ROOT}/state")
    env = dict(os.environ)
    pat = subprocess.Popen([f"{BIN}/mxl-pattern", f"{ROOT}/pattern", "--flows", "3", "--format", FMT, "--label", "E2E",
                            "--audio"], stdout=subprocess.PIPE, text=True)
    procs.append(pat)
    key = subprocess.Popen([f"{BIN}/mxl-pattern", f"{ROOT}/keysrc", "--flows", "1", "--format", FMT, "--key",
                            "--label", "E2E Key", "--seed", "e2e-key"], stdout=subprocess.PIPE, text=True)
    procs.append(key)
    keypm = subprocess.Popen([f"{BIN}/mxl-pattern", f"{ROOT}/keypm", "--flows", "1", "--format", FMT, "--key",
                              "--premultiplied", "--label", "E2E PM", "--seed", "e2e-keypm"], stdout=subprocess.PIPE, text=True)
    procs.append(keypm)
    lines = [pat.stdout.readline().split() for _ in range(6)]
    flows = [l[0] for l in lines if l[-1] != "Audio"]
    audio_flows = [l[0] for l in lines if l[-1] == "Audio"]
    key_flow = key.stdout.readline().split()[0]
    keypm_flow = keypm.stdout.readline().split()[0]
    env.update({
        "MXL_DOMAIN_SCAN_PATH": ROOT, "MXL_OUTPUT_DOMAIN_DIR": f"{ROOT}/mixer", "MIXER_STATE_DIR": f"{ROOT}/state",
        "MIXER_FORMAT": FMT, "MIXER_INPUTS": "4", "MIXER_KEY_INPUTS": "1", "MIXER_MES": "2",
        "MIXER_KEYERS_PER_ME": "2", "MIXER_DSKS": "1", "NMOS_SEED": "e2e-mixer",
        "WEB_PORT": str(WEB), "NMOS_PORT": str(NMOS), "MIXER_THREADS": "2", "LOG_LEVEL": "info",
        # TSL receivers of 2.8 and older: ignored since 2.9 (tally over IS-07).
        "TSL_TARGETS": "127.0.0.1:8900",
    })
    # A mixer of 1.1 with a key input routed to the key source: 1.2 makes it
    # input 4 and keeps its route. Its SuperSource (inputs 1 and 2 side by
    # side): 2.0 makes it scene 1, the boxes' sources in its slots.
    key_domain = json.load(open(f"{ROOT}/keysrc/domain_def.json"))["id"]
    json.dump({"topology": {"inputs": [1, 2, 3], "key_inputs": [1], "mes": [{"keyers": [1, 2], "dsks": [1]}] * 2,
                            "super_sources": [1], "media_players": [1, 2]},
               "super_sources": [{"background": "#000000", "rate_ms": 0, "boxes": [
                   {"enabled": True, "source": "in-1", "x": 0, "y": 0, "w": 0.5, "h": 1, "fit": "stretch"},
                   {"enabled": True, "source": "in-2", "x": 0.5, "y": 0, "w": 0.5, "h": 1, "fit": "stretch"}]}],
               "labels": {"key-1": "Key 1", "ssrc-1": "Split"}, "tally_targets": ["127.0.0.1:8900"]},
              open(f"{ROOT}/state/state.json", "w"))
    json.dump([{"role": "receiver", "key": "key-1", "master_enable": True, "peer_id": None,
                "mxl_domain_id": key_domain, "mxl_flow_id": key_flow}], open(f"{ROOT}/state/connections.json", "w"))
    for k in ["NMOS_REGISTRY_ADDRESS", "NMOS_REGISTRY_PORT", "PREVIEW_PUBLISH_URL"]:
        env.pop(k, None)
    mixer = subprocess.Popen([f"{BIN}/lm-mxl-mixer"], env=env, stderr=open(f"{ROOT}/mixer.log", "w"))
    procs.append(mixer)
    for _ in range(50):
        try:
            call("GET", f"{API}/health")
            break
        except Exception:
            time.sleep(0.1)
    health = call("GET", f"{API}/health")
    check("mixer up", health["format"] == FMT, health["format"])

    # NMOS: receivers and senders of the node; route over IS-05.
    node = f"http://127.0.0.1:{NMOS}"
    receivers = {r["label"]: r for r in call("GET", f"{node}/x-nmos/node/v1.3/receivers")}
    senders = {s["label"]: s for s in call("GET", f"{node}/x-nmos/node/v1.3/senders")}
    check("NMOS receivers: the key input of 1.1 is input 4", {"VM In 1 Video", "VM In 4 Video"} <= set(receivers)
          and not any(r.startswith("VM Key") for r in receivers), sorted(receivers))
    check("NMOS senders", {"VM PGM Video", "VM PVW Video", "VM Clean Video", "VM ME2 PGM Video"} <= set(senders),
          sorted(senders))
    pattern_domain = json.load(open(f"{ROOT}/pattern/domain_def.json"))["id"]

    def route(label, domain, flow):
        r = receivers[label]
        call("PATCH", f"{node}/x-nmos/connection/v1.2/single/receivers/{r['id']}/staged", {
            "master_enable": True, "activation": {"mode": "activate_immediate"},
            "transport_params": [{"mxl_domain_id": domain, "mxl_flow_id": flow}]})

    for i in range(3):
        route(f"VM In {i + 1} Video", pattern_domain, flows[i])
    for i in range(3):
        route(f"VM In {i + 1} Audio", pattern_domain, audio_flows[i])
    out = {}
    for key_, label in [("pgm", "VM PGM Video"), ("pvw", "VM PVW Video"), ("clean", "VM Clean Video"),
                        ("audio", "VM PGM Audio")]:
        tp = call("GET", f"{node}/x-nmos/connection/v1.2/single/senders/{senders[label]['id']}/active")["transport_params"][0]
        out[key_] = tp["mxl_flow_id"]
    mixer_dir = f"{ROOT}/mixer"
    time.sleep(1.5)

    c = (W // 2, H // 2)
    left, right = (W // 8, H // 2), (W * 7 // 8, H // 2)
    pgm = lambda *p: grab(mixer_dir, out["pgm"], *p)
    pvw = lambda *p: grab(mixer_dir, out["pvw"], *p)
    clean = lambda *p: grab(mixer_dir, out["clean"], *p)

    def level():
        out_ = subprocess.run([f"{BIN}/mxl-grab", mixer_dir, out["audio"], "--audio", "20"], capture_output=True,
                              text=True, timeout=10).stdout.split()
        return [float(v) for v in out_[out_.index("mean") + 1:out_.index("rms_dbfs")]] if "mean" in out_ else None

    check("PGM shows input 1", near(pgm(c)[0], C[0]), f"{pgm(c)} vs {C[0]}")
    lv = level()
    check("PGM audio is input 1's", lv is not None and all(abs(v - 0.1) < 1e-3 for v in lv), str(lv))
    check("PVW shows input 2", near(pvw(c)[0], C[1]), f"{pvw(c)} vs {C[1]}")

    call("POST", f"{API}/mixer/cut", {"me": 1}); settle()
    check("cut: PGM input 2, PVW input 1", near(pgm(c)[0], C[1]) and near(pvw(c)[0], C[0]))
    lv = level()
    check("audio follows the cut", lv is not None and all(abs(v - 0.2) < 1e-3 for v in lv), str(lv))

    call("POST", f"{API}/mixer/preview", {"me": 1, "source": "in-3"})
    call("PATCH", f"{API}/panels/me-1/transition", {"type": "mix", "duration_ms": 400}); settle()
    call("POST", f"{API}/mixer/position", {"me": 1, "position": 0.5}); settle()
    check("T-bar halfway mixes 50/50", near(pgm(c)[0], mid(C[1], C[2]), 2), f"{pgm(c)} vs {mid(C[1], C[2])}")
    lv = level()
    want = 0.5 ** 0.5 * (0.2 + 0.3)
    check("audio halfway: equal power", lv is not None and all(abs(v - want) < 2e-3 for v in lv), f"{lv} vs {want:.4f}")
    call("POST", f"{API}/mixer/position", {"me": 1, "position": 0.0}); settle()
    check("T-bar back cancels", near(pgm(c)[0], C[1]))

    call("PATCH", f"{API}/panels/me-1/transition", {"type": "wipe", "wipe": {"pattern": "horizontal", "soft": 0}})
    call("POST", f"{API}/mixer/position", {"me": 1, "position": 0.5}); settle()
    l, r = pgm(left, right)
    check("hard wipe halfway: left new, right old", near(l, C[2]) and near(r, C[1]), f"{l} {r}")
    call("POST", f"{API}/mixer/position", {"me": 1, "position": 0.0}); settle()

    call("PATCH", f"{API}/panels/me-1/transition", {"type": "mix", "duration_ms": 400})
    t0 = time.time()
    call("POST", f"{API}/mixer/auto", {"me": 1})
    time.sleep(0.15)
    during = pgm(c)[0]
    time.sleep(0.6)
    st = call("GET", f"{API}/state")
    check("auto mix runs and ends on input 3", near(pgm(c)[0], C[2]) and st["mes"][0]["program"] == "in-3"
          and not near(during, C[1]) and not near(during, C[2]), f"during {during}")

    # DSK: the v210a source (a browser graphic) on input 4, its route kept from
    # 1.1; the key type Auto (its alpha), nothing else set; on PGM, not on the clean feed.
    st = call("GET", f"{API}/state")
    check("the key input's route kept on input 4", next(i for i in st["engine"]["inputs"] if i["id"] == "in-4")["state"] == "ok",
          str([(i["id"], i["state"]) for i in st["engine"]["inputs"]]))
    check("a new DSK is Auto", st["mes"][0]["dsks"][0]["config"]["mode"] == "auto", str(st["mes"][0]["dsks"][0]["config"]))
    call("PATCH", f"{API}/keyers/me-1-dsk-1", {"source": "in-4"})
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": True}); settle()
    third = (W // 2, H * 4 // 5)
    p_third, p_c = pgm(third, c)
    cl_third = clean(third)[0]
    check("DSK keyed in the lower third", near(p_third, C[0]) and near(p_c, C[2]), f"{p_third} {p_c}")
    check("clean feed without the DSK", near(cl_third, C[2]), f"{cl_third}")
    band = (W // 2, H * 37 // 40)
    p_band = pgm(band)[0]
    check("DSK: the straight key's band at half", near(p_band, mid(C[0], C[2]), 3), f"{p_band} vs {mid(C[0], C[2])}")
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": False}); settle()

    # 2.1: a premultiplied fill+key source (a CG through mxl-decklink): its
    # flow is tagged; the DSK composites it as premultiplied, the same picture.
    keypm_domain = json.load(open(f"{ROOT}/keypm/domain_def.json"))["id"]
    route("VM In 4 Video", keypm_domain, keypm_flow)
    time.sleep(1.5)
    st = call("GET", f"{API}/state")
    in4 = next(i for i in st["engine"]["inputs"] if i["id"] == "in-4")
    src4 = next(s for s in st["sources"] if s["id"] == "in-4")
    check("premultiplied: the flow's tag read, in the state", in4["flow"]["alpha"] == "premultiplied"
          and in4["alpha"] == "premultiplied" and in4["alpha_setting"] == "auto" and src4["alpha"] == "auto", f"{in4} {src4}")
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": True}); settle()
    p_third, p_band, p_c = pgm(third, band, c)
    check("premultiplied DSK: opaque, half and transparent as the straight one",
          near(p_third, C[0]) and near(p_band, mid(C[0], C[2]), 3) and near(p_c, C[2]), f"{p_third} {p_band} {p_c}")
    # The override: drawn straight, the shaped fill shows darker in the band.
    call("PATCH", f"{API}/sources/in-4", {"alpha": "straight"}); time.sleep(0.8)
    p_band = pgm(band)[0]
    # Straight over input 3: (fill + canvas) / 2, the fill shaped to half.
    want = tuple((b + (x - b) / 2 + y) / 2 for x, y, b in zip(C[0], C[2], BLACK))
    st = call("GET", f"{API}/state")
    in4 = next(i for i in st["engine"]["inputs"] if i["id"] == "in-4")
    check("alpha override: straight", near(p_band, want, 3) and in4["alpha"] == "straight"
          and next(s for s in st["sources"] if s["id"] == "in-4")["alpha"] == "straight", f"{p_band} vs {want}; {in4['alpha']}")
    try:
        call("PATCH", f"{API}/sources/in-1", {"alpha": "sometimes"})
        check("alpha: a wrong value is refused", False)
    except RuntimeError as e:
        check("alpha: a wrong value is refused", " 4" in str(e)[:40] or "422" in str(e) or "400" in str(e), str(e))
    try:
        call("PATCH", f"{API}/sources/me-2", {"alpha": "straight"})
        check("alpha: only inputs", False)
    except RuntimeError as e:
        check("alpha: only inputs", ": 400 " in str(e), str(e))
    call("PATCH", f"{API}/sources/in-4", {"alpha": "auto"})
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": False})
    route("VM In 4 Video", key_domain, key_flow)
    time.sleep(1.5)

    # A still straight on a key (no media player): left half opaque yellow, right half transparent.
    yellow = COLOURS[3]
    data = png(W // 4, H // 4, lambda x, y: (yellow >> 16, (yellow >> 8) & 255, yellow & 255, 255 if x < W // 8 else 0))
    upload(f"{API}/media/stills/3?name=half.png", data)
    call("PATCH", f"{API}/keyers/me-1-dsk-1", {"source": "still-3"})
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": True}); settle()
    l, r = pgm(left, right)
    check("a still keyed straight with its alpha (Auto)", near(l, C[3], 4) and near(r, C[2]), f"{l} {r}")
    call("POST", f"{API}/keyers/me-1-dsk-1/cut", {"on": False}); settle()

    # Upstream keyer as a PiP box (input 1, top right quarter).
    call("PATCH", f"{API}/keyers/me-1-key-1", {"mode": "pip", "source": "in-1",
                                                 "dme": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 0.5, "border": {"width": 0}}})
    call("POST", f"{API}/keyers/me-1-key-1/cut", {"on": True}); settle()
    box, outside = pgm((W * 3 // 4, H // 4 + H // 10), (W // 4, H * 3 // 4))
    check("PiP box shows input 1 over the programme", near(box, C[0]) and near(outside, C[2]), f"{box} {outside}")
    call("POST", f"{API}/keyers/me-1-key-1/cut", {"on": False})

    # Re-entry: ME 2 programme (input 2) into ME 1.
    call("POST", f"{API}/mixer/program", {"me": 2, "source": "in-2"})
    call("POST", f"{API}/mixer/program", {"me": 1, "source": "me-2"}); settle()
    check("ME 2 re-entered into ME 1", near(pgm(c)[0], C[1]), f"{pgm(c)}")
    tally = {t["id"]: t for t in call("GET", f"{API}/tally")}
    check("tally follows re-entry", tally["in-2"]["program"] and tally["me-2"]["program"] and not tally["in-3"]["program"])

    call("POST", f"{API}/mixer/fade-to-black", {"me": 1, "on": True, "cut": True}); settle()
    check("FTB: black", near(pgm(c)[0], BLACK, 1), f"{pgm(c)}")
    lv = level()
    check("FTB: silence", lv is not None and all(abs(v) < 1e-4 for v in lv), str(lv))
    call("POST", f"{API}/mixer/fade-to-black", {"me": 1, "on": False, "cut": True})

    # Scenes (1.1): layers keyed with their alpha; every scene is an output.
    sc = call("POST", f"{API}/scenes", {"layers": [{"source": "in-3", "key": "none"}, {"source": "in-4"}]})
    check("scene: made", sc["id"] == "scene-2" and [l["id"] for l in sc["config"]["layers"]] == [1, 2], str(sc))
    time.sleep(1.0)
    senders = {s["label"]: s for s in call("GET", f"{node}/x-nmos/node/v1.3/senders")}
    check("scene: sender VM Scene 2 Video", "VM Scene 2 Video" in senders, sorted(senders))
    scene_flow = call("GET", f"{node}/x-nmos/connection/v1.2/single/senders/{senders['VM Scene 2 Video']['id']}/active")["transport_params"][0]["mxl_flow_id"]
    scene = lambda *p: grab(mixer_dir, scene_flow, *p)
    s_third, s_c = scene(third, c)
    check("scene output: the key source's alpha over input 3", near(s_third, C[0]) and near(s_c, C[2]), f"{s_third} {s_c}")
    call("PATCH", f"{API}/scenes/scene-2/layers/2", {"on": False, "jump": True}); settle()
    check("scene output: layer off", near(scene(third)[0], C[2]), f"{scene(third)}")
    call("PATCH", f"{API}/scenes/scene-2/layers/2", {"on": True, "rate_ms": 0}); settle()
    call("POST", f"{API}/mixer/program", {"me": 1, "source": "scene-2"}); settle()
    tally = {t["id"]: t for t in call("GET", f"{API}/tally")}
    check("scene on PGM, its layers on air", near(pgm(third)[0], C[0]) and near(pgm(c)[0], C[2])
          and tally["scene-2"]["program"] and tally["in-4"]["program"] and tally["in-3"]["program"], f"{pgm(third, c)}")
    try:
        call("DELETE", f"{API}/scenes/scene-2")
        check("scene: on air is not taken away", False)
    except RuntimeError as e:
        check("scene: on air is not taken away", ": 409 " in str(e), str(e))
    call("POST", f"{API}/mixer/program", {"me": 1, "source": "me-2"}); settle()
    sc2 = call("POST", f"{API}/scenes", {})
    r = call("DELETE", f"{API}/scenes/{sc2['id']}")
    time.sleep(0.5)
    check("scene: added and taken away", r["topology"]["scenes"] == [1, 2] and "VM Scene 3 Video" not in labels_of(node, "senders"), str(r))

    # 2.0: the SuperSource of 1.1 is scene 1 (its name kept), its boxes
    # layers of slots 1 and 2. Layouts move the slots' layers; a slot's
    # source is switched; a scene shows another.
    st = call("GET", f"{API}/state")
    s1 = st["scenes"][0]
    check("SuperSource → scene 1 with its slots", s1["id"] == "scene-1" and s1["config"]["slots"] == ["in-1", "in-2"]
          and not any(x["id"].startswith("ssrc") for x in st["sources"])
          and next(x for x in st["sources"] if x["id"] == "scene-1")["label"] == "Split", str(s1))
    senders = {s["label"]: s for s in call("GET", f"{node}/x-nmos/node/v1.3/senders")}
    split_flow = call("GET", f"{node}/x-nmos/connection/v1.2/single/senders/{senders['VM Scene 1 Video']['id']}/active")["transport_params"][0]["mxl_flow_id"]
    split = lambda *p: grab(mixer_dir, split_flow, *p)
    l, r = split(left, right)
    check("scene 1 draws the SuperSource's boxes", near(l, C[0]) and near(r, C[1]), f"{l} {r}")
    call("POST", f"{API}/scenes/scene-1/layout", {"layout": "full", "jump": True}); settle()
    l, r = split(left, right)
    check("layout full: slot 1 full frame", near(l, C[0]) and near(r, C[0]), f"{l} {r}")
    call("PUT", f"{API}/scenes/scene-1/slots/1", {"source": "in-3"}); settle()
    check("slot 1 switched to input 3", near(split(c)[0], C[2]), f"{split(c)}")
    sc = call("POST", f"{API}/scenes/scene-1/layout", {"layout": "side", "jump": True}); settle()
    l, r = split(left, right)
    check("layout 2-up: the slots kept", near(l, C[2]) and near(r, C[1]) and sc["config"]["slots"][:2] == ["in-3", "in-2"]
          and sc["config"]["layout"] == "side" and not sc["layout_changed"], f"{l} {r} {sc['config']}")
    r_ = call("POST", f"{API}/layouts", {"from": "scene-1", "name": "Mine"})
    check("a scene saved as a layout", r_["layout"] == "layout-1" and r_["scenes"][0]["config"]["layout"] == "layout-1"
          and any(x["id"] == "layout-1" and x["name"] == "Mine" for x in call("GET", f"{API}/layouts")), str(r_.get("layout")))
    nested = call("POST", f"{API}/scenes", {"layers": [{"source": "scene-1", "key": "none"}]})
    time.sleep(1.0)
    senders = {s["label"]: s for s in call("GET", f"{node}/x-nmos/node/v1.3/senders")}
    n_flow = call("GET", f"{node}/x-nmos/connection/v1.2/single/senders/{senders['VM Scene 3 Video']['id']}/active")["transport_params"][0]["mxl_flow_id"]
    l, r = grab(mixer_dir, n_flow, left, right)
    check("a scene in a scene", nested["id"] == "scene-3" and near(l, C[2]) and near(r, C[1]), f"{l} {r}")
    try:
        call("PUT", f"{API}/scenes/scene-1/slots/2", {"source": "scene-3"})
        check("a scene can't show one that shows it", False)
    except RuntimeError as e:
        check("a scene can't show one that shows it", ": 400 " in str(e), str(e))
    call("DELETE", f"{API}/scenes/scene-3")

    # Output timing: every grain of PGM over 3 s.
    watch = subprocess.run([f"{BIN}/mxl-grab", mixer_dir, out["pgm"], "--watch", "3"], capture_output=True, text=True).stdout
    check("PGM: no missing grains in 3 s", "missing 0 " in watch, watch.strip())
    metrics = call("GET", f"http://127.0.0.1:{WEB}/metrics")
    missed = [l for l in metrics.splitlines() if l.startswith("lm_mixer_frames_missed_total")]
    check("metrics: no missed frames", missed == ["lm_mixer_frames_missed_total 0"], str(missed))
    check("metrics: mix time per output", 'lm_mixer_mix_seconds_count{output="pgm"}' in metrics)

    # Topology at run time: an input and an ME added, routed and on air,
    # without a restart; an ME on air is not taken away; ME 3 removed.
    def labels(kind):
        return {r["label"] for r in call("GET", f"{node}/x-nmos/node/v1.3/{kind}")}
    topo = call("GET", f"{API}/topology")["topology"]
    # 1.0: lists of numbers (a count is still taken: 1…n).
    check("topology: lists", topo["inputs"] == [1, 2, 3, 4], str(topo))
    topo["inputs"] = [1, 2, 3, 4, 5]
    topo["mes"].append({"keyers": [1], "dsks": []})
    r = call("PUT", f"{API}/topology", topo)
    check("topology: in-5 and ME 3 added", r["topology"]["inputs"] == [1, 2, 3, 4, 5] and len(r["topology"]["mes"]) == 3, str(r))
    time.sleep(0.5)
    check("topology: receiver VM In 5 Video", "VM In 5 Video" in labels("receivers"))
    check("topology: senders of ME 3", {"VM ME3 PGM Video", "VM ME3 PVW Video"} <= labels("senders"), sorted(labels("senders")))
    receivers = {r["label"]: r for r in call("GET", f"{node}/x-nmos/node/v1.3/receivers")}
    route("VM In 5 Video", pattern_domain, flows[2])
    time.sleep(0.5)
    call("POST", f"{API}/mixer/program", {"me": 3, "source": "in-5"})
    call("POST", f"{API}/mixer/program", {"me": 1, "source": "me-3"}); settle()
    check("topology: in-5 through ME 3 on PGM", near(pgm(c)[0], C[2]), f"{pgm(c)}")
    try:
        call("PATCH", f"{API}/topology", {"mes": topo["mes"][:2]})
        check("topology: ME 3 on air is not taken away", False)
    except RuntimeError as e:
        check("topology: ME 3 on air is not taken away", ": 409 " in str(e), str(e))
    call("POST", f"{API}/mixer/program", {"me": 1, "source": "me-2"}); settle()
    r = call("PATCH", f"{API}/topology", {"mes": topo["mes"][:2]})
    time.sleep(0.5)
    check("topology: ME 3 removed", len(r["topology"]["mes"]) == 2 and "VM ME3 PGM Video" not in labels("senders"),
          str(r["warnings"]))
    check("topology: PGM unchanged", near(pgm(c)[0], C[1]), f"{pgm(c)}")
    # Any input goes, not only the last: one that is on no bus.
    st = call("GET", f"{API}/state")
    used = {m[b] for m in st["mes"] for b in ("program", "preview")}
    spare = next(s["id"] for s in st["sources"] if s["id"].startswith("in-") and s["id"] not in used and s["id"] not in ("in-4", "in-5"))
    n = int(spare.split("-")[1])
    keep = [i for i in r["topology"]["inputs"] if i != n]
    r = call("PATCH", f"{API}/topology", {"inputs": keep})
    time.sleep(0.5)
    check(f"topology: {spare} taken away, in-5 kept", r["topology"]["inputs"] == keep
          and f"VM In {n} Video" not in labels("receivers") and "VM In 5 Video" in labels("receivers"), str(r))
    check("topology: PGM unchanged after", near(pgm(c)[0], C[1]), f"{pgm(c)}")
    metrics = call("GET", f"http://127.0.0.1:{WEB}/metrics")
    missed = [l for l in metrics.splitlines() if l.startswith("lm_mixer_frames_missed_total")]
    check("topology: no missed frames", missed == ["lm_mixer_frames_missed_total 0"], str(missed))

    exported = call("GET", f"{API}/config/export")
    imported = call("POST", f"{API}/config/import", exported)
    check("config export/import", imported.get("warnings") == [], str(imported.get("warnings")))
    # An export of 2.8 has TSL receivers: ignored, no warning; no TSL API any more.
    imported = call("POST", f"{API}/config/import", dict(exported, tally_targets=["127.0.0.1:8900"]))
    check("config import with TSL receivers (2.8)", imported.get("warnings") == []
          and "tally_targets" not in call("GET", f"{API}/state"), str(imported.get("warnings")))
    try:
        call("PUT", f"{API}/tally/receivers", {"targets": ["127.0.0.1:8900"]})
        check("no TSL receivers API", False)
    except RuntimeError as e:
        check("no TSL receivers API", ": 404 " in str(e) or ": 405 " in str(e), str(e))
    log = open(f"{ROOT}/mixer.log").read()
    check("TSL_TARGETS: one info line, no warning", log.count("TSL_TARGETS") == 1
          and not any("WARN" in l and ("TSL" in l or "tally_targets" in l) for l in log.splitlines()))

    # Restart: the routes (IS-05) and the state come back.
    mixer.send_signal(signal.SIGTERM)
    code = mixer.wait(15)
    check("SIGTERM exits 143", code == 143, str(code))
    mixer2 = subprocess.Popen([f"{BIN}/lm-mxl-mixer"], env=env, stderr=open(f"{ROOT}/mixer2.log", "w"))
    procs.append(mixer2)
    time.sleep(2.5)
    st = call("GET", f"{API}/state")
    check("restart restores state and routes", st["mes"][0]["program"] == "me-2" and near(pgm(c)[0], C[1]),
          f"{st['mes'][0]['program']} {pgm(c)}")
    check("restart keeps the scenes and their output", st["topology"]["scenes"] == [1, 2]
          and st["scenes"][0]["config"]["layout"] == "layout-1" and st["scenes"][0]["config"]["slots"][:2] == ["in-3", "in-2"]
          and near(grab(mixer_dir, scene_flow, third)[0], C[0]), str(st["topology"]))
    check("restart keeps the topology (not MIXER_INPUTS)", st["topology"]["inputs"] == keep
          and "VM In 5 Video" in labels("receivers"), str(st["topology"]))


if __name__ == "__main__":
    try:
        main()
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(10)
            except Exception:
                p.kill()
    print(f"{len(failures)} failure(s)" if failures else "all passed")
    sys.exit(1 if failures else 0)
