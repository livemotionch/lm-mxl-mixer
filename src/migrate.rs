//! Saved states and connections of older mixers, made current.
//!
//! 1.2: there are no key inputs of their own. Every input takes video with a
//! key (v210a), so a key input `key-<n>` of before becomes the next input
//! `in-<m>` (after the highest input, in the order of the key inputs): in
//! the topology, every reference to it (buses, keyers and DSKs, SuperSource
//! boxes and art, scene layers, labels, the buttons' order) and its IS-05
//! connection (`connections.json`), so its route stays.
//!
//! 2.0: there are no SuperSources: each SuperSource `ssrc-<n>` becomes the
//! next scene `scene-<m>` (after the highest) with every reference to it.
//! Its boxes are layers showing slots 1–4 (the boxes' sources in the
//! scene's slots), its art a layer of its own, its layout the scene's; the
//! SuperSource layouts are layouts of slot layers ([`crate::engine::scenes`]).

use serde_json::{json, Value};

/// The key inputs of a saved state (JSON) as inputs: the state is changed
/// in place; returns each `(key-<n>, in-<m>)`. A state without key inputs
/// is left as it is.
pub fn key_inputs(state: &mut Value) -> Vec<(String, String)> {
    let Some(t) = state.get_mut("topology").and_then(Value::as_object_mut) else {
        return Vec::new();
    };
    let keys = numbers(t.get("key_inputs"));
    t.remove("key_inputs");
    if keys.is_empty() {
        return Vec::new();
    }
    let mut inputs = numbers(t.get("inputs"));
    let mut next = inputs.iter().max().copied().unwrap_or(0) + 1;
    let mut map = Vec::new();
    for k in keys {
        map.push((format!("key-{k}"), format!("in-{next}")));
        inputs.push(next);
        next += 1;
    }
    t.insert("inputs".into(), Value::from(inputs));
    rename(state, &map);
    // A key input's own name ("Key 1") is no name it was given: the input
    // gets its own ("In 9").
    if let Some(labels) = state.get_mut("labels").and_then(Value::as_object_mut) {
        for (old, new) in &map {
            let own = format!("Key {}", old.trim_start_matches("key-"));
            if labels.get(new).and_then(Value::as_str) == Some(own.as_str()) {
                labels.remove(new);
            }
        }
    }
    map
}

/// A list (1.0) or a count (0.9 and older: 1…n) of a topology's numbers.
fn numbers(v: Option<&Value>) -> Vec<u64> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
        Some(Value::Number(n)) => (1..=n.as_u64().unwrap_or(0)).collect(),
        _ => Vec::new(),
    }
}

/// The SuperSources of a saved state (JSON) as scenes, its SuperSource
/// layouts as layouts: changed in place; returns each `(ssrc-<n>,
/// scene-<m>)`. A state without SuperSources is left as it is (but for an
/// empty `super_sources`, which goes).
pub fn super_sources(state: &mut Value) -> Vec<(String, String)> {
    let Some(obj) = state.as_object_mut() else {
        return Vec::new();
    };
    let configs = match obj.remove("super_sources") {
        Some(Value::Array(a)) => a,
        _ => Vec::new(),
    };
    if let Some(Value::Array(layouts)) = obj.remove("ss_layouts") {
        let mut out: Vec<Value> = layouts.iter().map(layout).collect();
        if !out.iter().any(|l| l["id"] == "full") {
            out.insert(
                0,
                json!({"id": "full", "name": "Full", "layers": [{"slot": 1, "key": "none"}]}),
            );
        }
        obj.insert("layouts".into(), Value::Array(out));
    }
    // A state of 0.6 or older has no topology: its SuperSources are 1…n.
    let t = obj.get_mut("topology").and_then(Value::as_object_mut);
    let ss = match &t {
        Some(t) => numbers(t.get("super_sources")),
        None => (1..=configs.len() as u64).collect(),
    };
    let had_list = obj
        .get("scenes")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let t = obj.get_mut("topology").and_then(Value::as_object_mut);
    let mut scenes = match &t {
        Some(t) => numbers(t.get("scenes")),
        None => (1..=had_list as u64).collect(),
    };
    if let Some(t) = t {
        t.remove("super_sources");
    }
    if ss.is_empty() {
        return Vec::new();
    }
    let had = scenes.len();
    let mut next = scenes.iter().max().copied().unwrap_or(0) + 1;
    let mut map = Vec::new();
    for n in &ss {
        map.push((format!("ssrc-{n}"), format!("scene-{next}")));
        scenes.push(next);
        next += 1;
    }
    if let Some(t) = obj.get_mut("topology").and_then(Value::as_object_mut) {
        t.insert("scenes".into(), Value::from(scenes));
    }
    let mut list = match obj.remove("scenes") {
        Some(Value::Array(a)) => a,
        _ => Vec::new(),
    };
    list.resize(had, json!({}));
    for j in 0..ss.len() {
        list.push(configs.get(j).map_or_else(|| json!({}), scene));
    }
    obj.insert("scenes".into(), Value::Array(list));
    rename(state, &map);
    // A SuperSource's own name ("SuperSource 1") is no name it was given.
    if let Some(labels) = state.get_mut("labels").and_then(Value::as_object_mut) {
        for (old, new) in &map {
            let n = old.trim_start_matches("ssrc-");
            if let Some(l) = labels.get(new).and_then(Value::as_str) {
                if l == "SuperSource" || l == format!("SuperSource {n}") {
                    labels.remove(new);
                }
            }
        }
    }
    map
}

/// A SuperSource box as a layer showing slot `n` (1-based).
fn box_layer(b: &Value, n: usize, rate: &Value) -> Value {
    let mut l = json!({"slot": n, "key": "none", "on": b.get("enabled").cloned().unwrap_or(Value::Bool(false)), "rate_ms": rate});
    for k in ["x", "y", "w", "h", "crop", "fit", "border"] {
        if let Some(v) = b.get(k) {
            l[k] = v.clone();
        }
    }
    l
}

/// Boxes as layers, bottom first: bigger ones under smaller ones (a PiP's
/// small box on top), else box 1 on top.
fn box_layers(boxes: &[Value], keep: impl Fn(&Value) -> bool, rate: &Value) -> Vec<Value> {
    let area = |b: &Value| b["w"].as_f64().unwrap_or(0.5) * b["h"].as_f64().unwrap_or(0.5);
    let mut order: Vec<usize> = (0..boxes.len())
        .filter(|&i| keep(&boxes[i]))
        .rev()
        .collect();
    order.sort_by(|&a, &b| area(&boxes[b]).total_cmp(&area(&boxes[a])));
    order
        .into_iter()
        .map(|i| box_layer(&boxes[i], i + 1, rate))
        .collect()
}

/// A SuperSource's settings as a scene's.
fn scene(ss: &Value) -> Value {
    let rate = ss.get("rate_ms").cloned().unwrap_or(json!(500));
    let boxes = ss["boxes"].as_array().cloned().unwrap_or_default();
    let art = &ss["art"];
    let art_source = art.get("source").filter(|s| s.is_string());
    let foreground = art["place"] == "foreground";
    let mut layers = Vec::new();
    if let (Some(src), false) = (art_source, foreground) {
        layers.push(
            json!({"source": src, "key": "none", "fit": "stretch", "name": "Art", "rate_ms": rate}),
        );
    }
    layers.extend(box_layers(&boxes, |_| true, &rate));
    if let (Some(src), true) = (art_source, foreground) {
        let mut l = json!({"source": src, "fit": "stretch", "name": "Art", "rate_ms": rate});
        if art["key"] == "linear" {
            l["key"] = json!("alpha");
            l["clip"] = art.get("clip").cloned().unwrap_or(json!(0.0));
            l["gain"] = art.get("gain").cloned().unwrap_or(json!(1.0));
        } else {
            l["key"] = json!("luma");
            l["clip"] = art.get("clip").cloned().unwrap_or(json!(0.5));
            l["soft"] = art.get("soft").cloned().unwrap_or(json!(0.1));
        }
        l["invert"] = art.get("invert").cloned().unwrap_or(json!(false));
        layers.push(l);
    }
    json!({
        "background": ss.get("background").cloned().unwrap_or(json!("#1a1a1a")),
        "layers": layers,
        "slots": boxes.iter().map(|b| b.get("source").cloned().unwrap_or(Value::Null)).collect::<Vec<_>>(),
        "layout": ss.get("layout").cloned().unwrap_or(Value::Null),
    })
}

/// A SuperSource layout as a layout: its boxes that are on as slot layers.
fn layout(l: &Value) -> Value {
    let boxes = l["boxes"].as_array().cloned().unwrap_or_default();
    json!({
        "id": l["id"],
        "name": l["name"],
        "layers": box_layers(&boxes, |b| b["enabled"] == true, &json!(500)),
    })
}

/// The IS-05 connections (`connections.json`) of the key inputs moved to
/// the inputs they became.
pub fn connections(saved: &mut [mxl_nmos::SavedConnection], map: &[(String, String)]) {
    for c in saved.iter_mut() {
        if let Some((_, new)) = map.iter().find(|(old, _)| *old == c.key) {
            c.key = new.clone();
        }
    }
}

/// Every string and object key equal to an old id, renamed (ids are whole
/// strings: `key-1` is never part of `me-1-key-1`).
fn rename(v: &mut Value, map: &[(String, String)]) {
    match v {
        Value::String(s) => {
            if let Some((_, new)) = map.iter().find(|(old, _)| old == s) {
                *s = new.clone();
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| rename(x, map)),
        Value::Object(o) => {
            let entries: Vec<(String, Value)> = std::mem::take(o).into_iter().collect();
            for (k, mut x) in entries {
                rename(&mut x, map);
                let k = map
                    .iter()
                    .find(|(old, _)| *old == k)
                    .map_or(k, |(_, new)| new.clone());
                o.insert(k, x);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_inputs_become_the_next_inputs() {
        let mut s = json!({
            "topology": {"inputs": [1, 2, 5], "key_inputs": [1, 2], "mes": [{"keyers": [1], "dsks": [1]}]},
            "labels": {"in-1": "Cam 1", "key-1": "Key 1", "key-2": "Graphics"},
            "order": ["in-1", "key-2", "in-2", "in-5", "key-1"],
            "mes": [{"program": "key-2", "keyers": [{"label": "Key 1", "source": "key-1"}], "dsks": [{"label": "DSK 1", "source": "key-2"}]}],
            "scenes": [{"layers": [{"source": "key-1"}]}],
        });
        let map = key_inputs(&mut s);
        assert_eq!(
            map,
            vec![
                ("key-1".into(), "in-6".into()),
                ("key-2".into(), "in-7".into())
            ]
        );
        assert_eq!(s["topology"]["inputs"], json!([1, 2, 5, 6, 7]));
        assert!(s["topology"].get("key_inputs").is_none());
        assert_eq!(s["order"], json!(["in-1", "in-7", "in-2", "in-5", "in-6"]));
        assert_eq!(s["mes"][0]["program"], "in-7");
        assert_eq!(
            s["mes"][0]["keyers"][0],
            json!({"label": "Key 1", "source": "in-6"}),
            "a keyer's label is not an id"
        );
        assert_eq!(s["mes"][0]["dsks"][0]["source"], "in-7");
        assert_eq!(s["scenes"][0]["layers"][0]["source"], "in-6");
        // Its own name goes (the input's is "In 6"); a name it was given stays.
        assert_eq!(s["labels"], json!({"in-1": "Cam 1", "in-7": "Graphics"}));
        // Its route stays.
        let mut c: Vec<mxl_nmos::SavedConnection> = serde_json::from_value(json!([
            {"role": "receiver", "key": "key-2", "master_enable": true, "peer_id": null, "mxl_domain_id": null, "mxl_flow_id": null},
            {"role": "receiver", "key": "in-1", "master_enable": true, "peer_id": null, "mxl_domain_id": null, "mxl_flow_id": null},
        ]))
        .unwrap();
        connections(&mut c, &map);
        assert_eq!((c[0].key.as_str(), c[1].key.as_str()), ("in-7", "in-1"));
    }

    #[test]
    fn counts_and_none() {
        let mut s = json!({"topology": {"inputs": 4, "key_inputs": 1}});
        assert_eq!(key_inputs(&mut s), vec![("key-1".into(), "in-5".into())]);
        assert_eq!(s["topology"]["inputs"], json!([1, 2, 3, 4, 5]));
        let mut s = json!({"topology": {"inputs": [1], "key_inputs": []}});
        assert!(key_inputs(&mut s).is_empty());
        assert!(s["topology"].get("key_inputs").is_none());
        let mut s = json!({"labels": {}});
        assert!(key_inputs(&mut s).is_empty());
    }

    #[test]
    fn super_sources_become_the_next_scenes() {
        let bx = |enabled: bool, source: &str, x: f64, w: f64| json!({"enabled": enabled, "source": source, "x": x, "y": 0.1, "w": w, "h": w, "fit": "letterbox"});
        let mut s = json!({
            "topology": {"inputs": [1, 2], "mes": [{"keyers": [1], "dsks": []}], "media_players": [1], "super_sources": [1, 2], "scenes": [3]},
            "labels": {"ssrc-1": "SuperSource 1", "ssrc-2": "Split"},
            "order": ["in-1", "ssrc-2", "ssrc-1"],
            "mes": [{"program": "ssrc-1", "keyers": [{"source": "ssrc-2"}]}],
            "scenes": [{"layers": [{"source": "ssrc-1"}]}],
            "super_sources": [
                {"background": "#102030", "rate_ms": 300, "layout": "pip",
                 "art": {"source": "mp-1", "place": "foreground", "key": "luma", "clip": 0.4, "soft": 0.2, "invert": false},
                 "boxes": [bx(true, "in-1", 0.0, 1.0), bx(true, "in-2", 0.6, 0.3), bx(false, "in-1", 0.0, 0.5)]},
                {"art": {"source": "still-2", "place": "background"}, "boxes": []},
            ],
            "ss_layouts": [{"id": "pip", "name": "PiP", "boxes": [bx(true, "", 0.0, 1.0), bx(true, "", 0.6, 0.3), bx(false, "", 0.0, 0.5)]}],
        });
        let map = super_sources(&mut s);
        assert_eq!(
            map,
            vec![
                ("ssrc-1".into(), "scene-4".into()),
                ("ssrc-2".into(), "scene-5".into())
            ]
        );
        assert_eq!(s["topology"]["scenes"], json!([3, 4, 5]));
        assert!(
            s["topology"].get("super_sources").is_none()
                && s.get("super_sources").is_none()
                && s.get("ss_layouts").is_none()
        );
        assert_eq!(s["order"], json!(["in-1", "scene-5", "scene-4"]));
        assert_eq!(s["mes"][0]["program"], "scene-4");
        assert_eq!(s["mes"][0]["keyers"][0]["source"], "scene-5");
        assert_eq!(
            s["scenes"][0]["layers"][0]["source"], "scene-4",
            "a scene that showed it shows the scene"
        );
        assert_eq!(s["labels"], json!({"scene-5": "Split"}));
        let sc = &s["scenes"][1];
        assert_eq!(sc["background"], "#102030");
        assert_eq!(sc["layout"], "pip");
        assert_eq!(sc["slots"], json!(["in-1", "in-2", "in-1"]));
        let layers = sc["layers"].as_array().unwrap();
        let slots: Vec<Value> = layers.iter().map(|l| l["slot"].clone()).collect();
        assert_eq!(
            slots,
            vec![json!(1), json!(3), json!(2), Value::Null],
            "big under small, the art on top"
        );
        assert_eq!(layers[1]["on"], false, "an off box: a layer that is off");
        assert_eq!(layers[0]["rate_ms"], 300);
        assert_eq!(layers[3]["key"], "luma");
        assert_eq!(layers[3]["clip"], 0.4);
        let sc2 = &s["scenes"][2];
        assert_eq!(
            sc2["layers"][0],
            json!({"source": "still-2", "key": "none", "fit": "stretch", "name": "Art", "rate_ms": 500})
        );
        let l = &s["layouts"];
        assert_eq!(l[0]["id"], "full");
        assert_eq!(l[1]["id"], "pip");
        assert_eq!(
            l[1]["layers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["slot"].clone())
                .collect::<Vec<_>>(),
            vec![json!(1), json!(2)]
        );
        // It parses as a state.
        let saved: crate::control::Saved = serde_json::from_value(s).unwrap();
        assert_eq!(saved.scenes.len(), 3);
        assert_eq!(saved.scenes[1].slots.len(), 3);
    }

    #[test]
    fn no_super_sources() {
        let mut s = json!({"topology": {"inputs": [1], "super_sources": []}, "super_sources": []});
        assert!(super_sources(&mut s).is_empty());
        assert_eq!(s, json!({"topology": {"inputs": [1]}}));
    }
}
