//! The mixer's output flows (writers in its own MXL domain).

use std::path::Path;
use std::sync::Arc;

use uuid::Uuid;

use crate::config::Config;
use crate::mxlio::{flowdef, Api, Instance, RawWriter};
use crate::topology::Topology;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    Program,
    Preview,
    /// The programme without DSKs and FTB
    Clean,
    /// A scene (`me` is its index, 0-based)
    Scene,
}

/// One output: a v210 flow and its NMOS sender.
pub struct Output {
    /// NMOS key: `pgm`, `pvw`, `clean`, `me2-pgm`, ...
    pub key: String,
    pub label: String,
    pub description: String,
    pub me: usize,
    pub kind: OutputKind,
    pub flow_id: Uuid,
    pub writer: RawWriter,
}

pub struct Outputs {
    pub list: Vec<Output>,
    instance: Arc<Instance>,
    seed: String,
    /// The keys the topology has, in order
    want: Vec<String>,
    /// Outputs being opened on another thread
    opened: Option<std::sync::mpsc::Receiver<Output>>,
}

/// The outputs of a configuration and topology: `(key, me, kind, label,
/// description)` (for a scene, `me` is the scene's index).
pub fn plan(config: &Config, t: &Topology) -> Vec<(String, usize, OutputKind, String, String)> {
    let mes = t.mes.len();
    let p = &config.label;
    let mut v = vec![
        (
            "pgm".to_string(),
            0,
            OutputKind::Program,
            format!("{p} PGM Video"),
            "Programme of ME 1".to_string(),
        ),
        (
            "pvw".to_string(),
            0,
            OutputKind::Preview,
            format!("{p} PVW Video"),
            "Preview of ME 1".to_string(),
        ),
    ];
    if config.clean_feed {
        v.push((
            "clean".into(),
            0,
            OutputKind::Clean,
            format!("{p} Clean Video"),
            "Clean feed of ME 1 (programme without DSKs and FTB)".into(),
        ));
    }
    if config.me_outputs {
        for m in 1..mes {
            v.push((
                format!("me{}-pgm", m + 1),
                m,
                OutputKind::Program,
                format!("{p} ME{} PGM Video", m + 1),
                format!("Programme of ME {}", m + 1),
            ));
            v.push((
                format!("me{}-pvw", m + 1),
                m,
                OutputKind::Preview,
                format!("{p} ME{} PVW Video", m + 1),
                format!("Preview of ME {}", m + 1),
            ));
        }
    }
    // Every scene is an output.
    for (j, n) in t.scenes.iter().enumerate() {
        v.push((
            format!("scene-{n}"),
            j,
            OutputKind::Scene,
            format!("{p} Scene {n} Video"),
            format!("Scene {n}"),
        ));
    }
    v
}

/// The MXL flow id of an output (stable: from the seed).
pub fn flow_id(seed: &str, key: &str) -> Uuid {
    mxl_nmos::ids::derive_id(seed, &format!("{key}/mxl-flow"))
}

impl Outputs {
    /// Create (or open) every output flow of the topology in the output domain.
    pub fn new(api: &Api, config: &Config, domain: &Path, t: &Topology) -> Result<Outputs, String> {
        let instance = Instance::new(api, domain)?;
        let mut o = Outputs {
            list: Vec::new(),
            instance,
            seed: config.seed.clone(),
            want: Vec::new(),
            opened: None,
        };
        for p in plan(config, t) {
            let out = o.open(config, p)?;
            o.want.push(out.key.clone());
            o.list.push(out);
        }
        Ok(o)
    }

    fn open(
        &self,
        config: &Config,
        (key, me, kind, label, description): (String, usize, OutputKind, String, String),
    ) -> Result<Output, String> {
        let id = flow_id(&self.seed, &key);
        let def = flowdef::video(
            id,
            &label,
            &description,
            flowdef::group_role(&label).0,
            &config.format,
            false,
        );
        let (writer, created) = self
            .instance
            .writer(&def)
            .map_err(|e| format!("output flow {key} ({id}): {e}"))?;
        tracing::info!(
            "{} output {key}: flow {id} ({label})",
            if created { "created" } else { "opened" }
        );
        Ok(Output {
            key,
            label,
            description,
            me,
            kind,
            flow_id: writer.id(),
            writer,
        })
    }

    /// The outputs of a topology, without holding up the engine: those of
    /// removed MEs leave the list at once and are closed on another thread,
    /// those of new MEs are opened on another thread and join the list at a
    /// later [`Outputs::take_opened`] (creating a flow takes longer than a
    /// frame). Their flows stay in the domain until it is removed.
    pub fn sync(&mut self, config: &Config, t: &Topology) {
        let want = plan(config, t);
        let (keep, gone): (Vec<Output>, Vec<Output>) = self
            .list
            .drain(..)
            .partition(|o| want.iter().any(|w| w.0 == o.key));
        self.list = keep;
        self.want = want.iter().map(|w| w.0.clone()).collect();
        if !gone.is_empty() {
            tracing::info!("closing {} output(s)", gone.len());
            std::thread::spawn(move || drop(gone));
        }
        let new: Vec<_> = want
            .into_iter()
            .filter(|w| !self.list.iter().any(|o| o.key == w.0))
            .collect();
        if new.is_empty() {
            return;
        }
        let opener = Outputs {
            list: Vec::new(),
            instance: self.instance.clone(),
            seed: self.seed.clone(),
            want: Vec::new(),
            opened: None,
        };
        let config = config.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for w in new {
                match opener.open(&config, w) {
                    Ok(o) => {
                        if tx.send(o).is_err() {
                            return;
                        }
                    }
                    Err(e) => tracing::error!("{e}"),
                }
            }
        });
        self.opened = Some(rx);
    }

    /// Outputs opened since the last call join the list (in the plan's
    /// order; one no longer wanted is closed): `true` when the list changed.
    pub fn take_opened(&mut self) -> bool {
        let Some(rx) = &self.opened else { return false };
        let mut changed = false;
        loop {
            match rx.try_recv() {
                Ok(o) => {
                    if self.want.contains(&o.key) && !self.list.iter().any(|x| x.key == o.key) {
                        self.list.push(o);
                        changed = true;
                    } else {
                        std::thread::spawn(move || drop(o));
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.opened = None;
                    break;
                }
            }
        }
        if changed {
            let want = &self.want;
            self.list
                .sort_by_key(|o| want.iter().position(|k| *k == o.key).unwrap_or(usize::MAX));
        }
        changed
    }

    /// Every output of the topology is open (none still being opened).
    pub fn all_open(&self) -> bool {
        self.opened.is_none()
            && self
                .want
                .iter()
                .all(|k| self.list.iter().any(|o| &o.key == k))
    }

    pub fn find(&self, me: usize, kind: OutputKind) -> Option<usize> {
        self.list.iter().position(|o| o.me == me && o.kind == kind)
    }

    pub fn has(&self, me: usize, kind: OutputKind) -> bool {
        self.find(me, kind).is_some()
    }
}
