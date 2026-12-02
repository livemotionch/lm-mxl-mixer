//! The mixer's output flows (writers in its own MXL domain).

use std::path::Path;
use std::sync::Arc;

use uuid::Uuid;

use crate::config::Config;
use crate::mxlio::{flowdef, Api, Instance, RawWriter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputKind {
    Program,
    Preview,
    /// The programme without DSKs and FTB
    Clean,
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
}

/// The outputs a configuration with `mes` MEs has: `(key, me, kind, label,
/// description)`.
pub fn plan(config: &Config, mes: usize) -> Vec<(String, usize, OutputKind, String, String)> {
    let p = &config.label;
    let mut v = vec![
        ("pgm".to_string(), 0, OutputKind::Program, format!("{p} PGM Video"), "Programme of ME 1".to_string()),
        ("pvw".to_string(), 0, OutputKind::Preview, format!("{p} PVW Video"), "Preview of ME 1".to_string()),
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
    v
}

/// The MXL flow id of an output (stable: from the seed).
pub fn flow_id(seed: &str, key: &str) -> Uuid {
    mxl_nmos::ids::derive_id(seed, &format!("{key}/mxl-flow"))
}

impl Outputs {
    /// Create (or open) every output flow of `mes` MEs in the output domain.
    pub fn new(api: &Api, config: &Config, domain: &Path, mes: usize) -> Result<Outputs, String> {
        let instance = Instance::new(api, domain)?;
        let mut o = Outputs {
            list: Vec::new(),
            instance,
            seed: config.seed.clone(),
        };
        for p in plan(config, mes) {
            let out = o.open(config, p)?;
            o.list.push(out);
        }
        Ok(o)
    }

    fn open(&self, config: &Config, (key, me, kind, label, description): (String, usize, OutputKind, String, String)) -> Result<Output, String> {
        let id = flow_id(&self.seed, &key);
        let def = flowdef::video(id, &label, &description, flowdef::group_role(&label).0, &config.format, false);
        let (writer, created) = self
            .instance
            .writer(&def)
            .map_err(|e| format!("output flow {key} ({id}): {e}"))?;
        tracing::info!("{} output {key}: flow {id} ({label})", if created { "created" } else { "opened" });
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

    /// The outputs of `mes` MEs: those of new MEs opened, those of removed
    /// ones closed (their flows stay in the domain until it is removed).
    pub fn sync(&mut self, config: &Config, mes: usize) {
        let want = plan(config, mes);
        let before = self.list.len();
        self.list.retain(|o| want.iter().any(|w| w.0 == o.key));
        if self.list.len() != before {
            tracing::info!("closed {} output(s)", before - self.list.len());
        }
        let mut list: Vec<Output> = Vec::new();
        for w in want {
            if let Some(i) = self.list.iter().position(|o| o.key == w.0) {
                list.push(self.list.remove(i));
                continue;
            }
            match self.open(config, w) {
                Ok(o) => list.push(o),
                Err(e) => tracing::error!("{e}"),
            }
        }
        self.list = list;
    }

    pub fn find(&self, me: usize, kind: OutputKind) -> Option<usize> {
        self.list.iter().position(|o| o.me == me && o.kind == kind)
    }

    pub fn has(&self, me: usize, kind: OutputKind) -> bool {
        self.find(me, kind).is_some()
    }
}
