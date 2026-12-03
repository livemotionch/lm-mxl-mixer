//! Saved states and connections of older mixers, made current.
//!
//! 1.2: there are no key inputs of their own. Every input takes video with a
//! key (v210a), so a key input `key-<n>` of before becomes the next input
//! `in-<m>` (after the highest input, in the order of the key inputs): in
//! the topology, every reference to it (buses, keyers and DSKs, SuperSource
//! boxes and art, scene layers, labels, the buttons' order) and its IS-05
//! connection (`connections.json`), so its route stays.

use serde_json::Value;

/// The key inputs of a saved state (JSON) as inputs: the state is changed
/// in place; returns each `(key-<n>, in-<m>)`. A state without key inputs
/// is left as it is.
pub fn key_inputs(state: &mut Value) -> Vec<(String, String)> {
    let Some(t) = state.get_mut("topology").and_then(Value::as_object_mut) else { return Vec::new() };
    // A list (1.0) or a count (0.9 and older: 1…n).
    let numbers = |v: Option<&Value>| -> Vec<u64> {
        match v {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).collect(),
            Some(Value::Number(n)) => (1..=n.as_u64().unwrap_or(0)).collect(),
            _ => Vec::new(),
        }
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
                let k = map.iter().find(|(old, _)| *old == k).map_or(k, |(_, new)| new.clone());
                o.insert(k, x);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
        assert_eq!(map, vec![("key-1".into(), "in-6".into()), ("key-2".into(), "in-7".into())]);
        assert_eq!(s["topology"]["inputs"], json!([1, 2, 5, 6, 7]));
        assert!(s["topology"].get("key_inputs").is_none());
        assert_eq!(s["order"], json!(["in-1", "in-7", "in-2", "in-5", "in-6"]));
        assert_eq!(s["mes"][0]["program"], "in-7");
        assert_eq!(s["mes"][0]["keyers"][0], json!({"label": "Key 1", "source": "in-6"}), "a keyer's label is not an id");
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
}
