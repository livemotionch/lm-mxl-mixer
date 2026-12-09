//! IS-07 tally out: an nmos-events client (as the orchestrator) subscribes to
//! the mixer's tally sources over the node's WebSocket and sees a cut.

use std::time::Duration;

use lm_mxl_mixer::config::Config;
use lm_mxl_mixer::control::Control;
use lm_mxl_mixer::engine::Shared;
use lm_mxl_mixer::{nmos, tally, topology::Topology};
use mxl_nmos::nmos_events::{EventsClient, Link, SubscriptionState};
use serde_json::Value;
use uuid::Uuid;

fn free_port() -> u16 {
    std::net::TcpListener::bind("0.0.0.0:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn get(url: &str) -> Value {
    reqwest::get(url)
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap()
}

async fn wait(
    client: &EventsClient,
    key: &str,
    what: &str,
    pred: impl FnMut(&SubscriptionState) -> bool,
) -> SubscriptionState {
    let mut rx = client.watch(key);
    let found = match tokio::time::timeout(Duration::from_secs(10), rx.wait_for(pred)).await {
        Ok(Ok(s)) => Some(s.clone()),
        _ => None,
    };
    found.unwrap_or_else(|| {
        panic!(
            "timed out waiting for {what}; state {:?}",
            client.state(key)
        )
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cut_reaches_a_subscriber() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = Config::from_env().unwrap();
    config.inputs = 3;
    config.mes = 1;
    config.nmos_port = free_port();
    config.seed = format!("is07-test-{}", config.nmos_port);
    config.state_dir = dir.path().to_path_buf();
    let topology = Topology::from_config(&config);
    let control = Control::with_topology(&config, topology.clone());
    let shared = Shared::new(control, 0);
    {
        let mut c = shared.control();
        c.program(1, Some("in-1")).unwrap();
        c.preview(1, Some("in-2")).unwrap();
        c.frame(0);
    }
    let node = nmos::build(
        &config,
        &topology,
        shared.clone(),
        dir.path().join("connections.json"),
    )
    .unwrap();
    let server = node
        .bind(([0, 0, 0, 0], config.nmos_port).into())
        .await
        .unwrap();
    tokio::spawn(server.run());
    tally::spawn_is07(node.clone(), shared.clone());

    // The senders as registered: two per input, labelled as the stack reads them.
    let base = format!("http://127.0.0.1:{}", config.nmos_port);
    let senders = get(&format!("{base}/x-nmos/node/v1.3/senders/")).await;
    let sender = |label: &str| -> Value {
        senders
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["label"] == label)
            .unwrap_or_else(|| panic!("no sender {label}"))
            .clone()
    };
    for n in 1..=3 {
        for kind in ["Program", "Preview"] {
            let s = sender(&format!("In {n} Tally {kind}"));
            assert_eq!(s["transport"], "urn:x-nmos:transport:websocket");
        }
    }
    let scene_pvw = format!("{} Scene 1 Tally Preview", config.label);
    // Each tally sender names the resource whose picture it is about.
    let receivers = get(&format!("{base}/x-nmos/node/v1.3/receivers/")).await;
    let id_of = |list: &Value, label: &str| -> String {
        list.as_array()
            .unwrap()
            .iter()
            .find(|r| r["label"] == label)
            .unwrap_or_else(|| panic!("no {label}"))["id"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let tally_of = |label: &str| {
        sender(label)["tags"][tally::TALLY_OF][0]
            .as_str()
            .unwrap_or_default()
            .to_string()
    };
    assert_eq!(
        tally_of("In 2 Tally Program"),
        id_of(&receivers, &format!("{} In 2 Video", config.label)),
        "an input: its receiver"
    );
    assert_eq!(
        tally_of(&scene_pvw),
        id_of(&senders, &format!("{} Scene 1 Video", config.label)),
        "a scene: its output sender"
    );
    // IS-05 active: the four parameters of §4.2.1.
    let mut subs = Vec::new();
    for (key, label) in [
        ("p1", "In 1 Tally Program"),
        ("p2", "In 2 Tally Program"),
        ("v1", "In 1 Tally Preview"),
        ("s1", scene_pvw.as_str()),
    ] {
        let id = sender(label)["id"].as_str().unwrap().to_string();
        let active = get(&format!(
            "{base}/x-nmos/connection/v1.2/single/senders/{id}/active"
        ))
        .await;
        assert_eq!(active["master_enable"], true);
        let t = &active["transport_params"][0];
        let uri = t["connection_uri"].as_str().unwrap().to_string();
        assert!(
            uri.starts_with("ws://") && uri.ends_with("/x-nmos/events/ws"),
            "{uri}"
        );
        assert_eq!(t["connection_authorization"], false);
        let source: Uuid = t["ext_is_07_source_id"].as_str().unwrap().parse().unwrap();
        assert_eq!(
            t["ext_is_07_rest_api_url"].as_str().unwrap(),
            format!(
                "http://{}/x-nmos/events/v1.0/sources/{source}/",
                uri.trim_start_matches("ws://")
                    .trim_end_matches("/x-nmos/events/ws")
            )
        );
        subs.push((key, uri, source));
    }

    let client = EventsClient::new();
    for (key, uri, source) in &subs {
        client.subscribe(*key, uri.clone(), *source);
    }
    // Late join: the state comes with the subscription.
    wait(&client, "p1", "in-1 on program", |s| {
        s.value == Some(true) && s.link == Link::Ok
    })
    .await;
    wait(&client, "p2", "in-2 off program", |s| {
        s.value == Some(false)
    })
    .await;
    wait(&client, "v1", "in-1 off preview", |s| {
        s.value == Some(false)
    })
    .await;
    wait(&client, "s1", "scene 1 off preview", |s| {
        s.value == Some(false)
    })
    .await;

    // A cut on the grain at `t`.
    let t: u64 = 1_800_000_000 * 1_000_000_000 + 20_000_000;
    {
        let mut c = shared.control();
        c.cut(1).unwrap();
        c.frame(t);
    }
    let p2 = wait(&client, "p2", "in-2 on program", |s| s.value == Some(true)).await;
    assert_eq!(
        p2.origin_timestamp,
        Some(tally::timestamp(t)),
        "origin: the grain of the cut"
    );
    wait(&client, "p1", "in-1 off program", |s| {
        s.value == Some(false)
    })
    .await;
    let v1 = wait(&client, "v1", "in-1 on preview", |s| s.value == Some(true)).await;
    assert_eq!(v1.origin_timestamp, Some(tally::timestamp(t)));

    // A scene on preview: its own tally source (labelled after its output) goes green.
    {
        let mut c = shared.control();
        c.preview(1, Some("scene-1")).unwrap();
        c.frame(t + 20_000_000);
    }
    wait(&client, "s1", "scene 1 on preview", |s| {
        s.value == Some(true)
    })
    .await;
}
