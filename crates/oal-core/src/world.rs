//! World state and its construction from a resolved scenario.

use crate::comms::{ByteCounters, Channel, Link};
use crate::compute::Compute;
use crate::decision::DecideState;
use crate::ids::{AttemptId, JobId, LinkIx, NodeIx, SortedMap};
use crate::knowledge::{ForecastKnown, Knowledge, PeerKnown, StationKnown};
use crate::loads::Loads;
use crate::ops::Ops;
use crate::power::Power;
use crate::protocol::Proto;
use crate::scenario::{ContactSource, ContactWindow, Hardware, NodeKind, Scenario};
use crate::thermal::Thermal;
use crate::timers::Timers;
use oal_contract::{AssetId, LinkState, Time};
use serde::{Deserialize, Serialize};

/// One node: a satellite, relay or ground station.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Node {
    pub asset: AssetId,
    pub kind: NodeKind,
    pub hardware: Hardware,
    pub compute: Compute,
    pub buffer_slots: u8,
    pub storage_cap: u64,
    pub storage_used: u64,
    pub terminals: u8,
    /// Links holding one of this node's terminals.
    pub terminals_used: Vec<LinkIx>,
    /// Incident links and the node at the other end, in scenario link order.
    pub links: Vec<(LinkIx, NodeIx)>,
    /// The link-enable cell, per incident link.
    pub link_enable: Vec<bool>,
    pub proto: Proto,
    pub know: Knowledge,
    pub decide: DecideState,
    pub timers: Timers,
    pub loads: Loads,
    pub power: Power,
    pub thermal: Thermal,
    pub ops: Ops,
    /// Owner-local event sequence.
    pub seq: u64,
}

/// The one credit a job can earn at ground.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Credit {
    pub job: JobId,
    pub attempt: AttemptId,
    pub station: AssetId,
    pub at: Time,
    pub on_time: bool,
    pub value: u32,
}

/// Everything physical, plus each node's knowledge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct World {
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
    pub index: SortedMap<AssetId, NodeIx>,
    pub bytes: ByteCounters,
    /// Valid results credited at ground, one per job ID.
    pub credits: SortedMap<JobId, Credit>,
    /// Results that reached ground after their job was credited.
    pub duplicates: u64,
    /// Results that failed validation at ground.
    pub invalid: u64,
    pub stale: u64,
}

/// Checks that windows are well formed, sorted and do not overlap.
fn check_windows(a: AssetId, b: AssetId, w: &[ContactWindow]) -> Result<(), String> {
    for x in w {
        if x.end < x.start {
            return Err(format!("window {a}-{b} ends before it starts"));
        }
        for s in &x.slots {
            if s.to < s.from || s.from.0 < 0 {
                return Err(format!("slot in window {a}-{b} is malformed"));
            }
        }
    }
    if w.windows(2).any(|p| p[1].start < p[0].end) {
        return Err(format!("windows {a}-{b} overlap or are unsorted"));
    }
    Ok(())
}

impl World {
    /// Builds the world: nodes in scenario order, links in scenario order with windows from
    /// `contacts`, and provisioned knowledge. Peers get aliases in link order. Returns the
    /// number of neighbours each node has beyond the record's peer bound.
    pub fn build(
        sc: &Scenario,
        contacts: &dyn ContactSource,
    ) -> Result<(World, Vec<(NodeIx, usize)>), String> {
        sc.validate()?;
        let mut index = SortedMap::new();
        for (i, n) in sc.nodes.iter().enumerate() {
            index.insert(n.asset, i);
        }
        let mut links = Vec::new();
        let mut incident: Vec<Vec<(LinkIx, NodeIx)>> = vec![Vec::new(); sc.nodes.len()];
        for (l, spec) in sc.links.iter().enumerate() {
            let a = *index.get(&spec.a).expect("validated");
            let b = *index.get(&spec.b).expect("validated");
            let windows = contacts.windows(spec.a, spec.b);
            check_windows(spec.a, spec.b, &windows)?;
            links.push(Link {
                a,
                b,
                a_asset: spec.a,
                b_asset: spec.b,
                dirs: [spec.ab, spec.ba],
                acquisition: spec.acquisition,
                windows,
                next_window: 0,
                open: None,
                allocated: false,
                acquired: false,
                up: false,
                wanting: false,
                gen: 0,
                ch: [Channel::default(), Channel::default()],
                seq: 0,
            });
            incident[a].push((l, b));
            incident[b].push((l, a));
        }
        let mut nodes = Vec::new();
        let mut overflow = Vec::new();
        for (i, spec) in sc.nodes.iter().enumerate() {
            let mut peers = Vec::new();
            let mut stations = Vec::new();
            if spec.kind != NodeKind::Ground {
                for &(l, o) in &incident[i] {
                    let link = &links[l];
                    let d = link.dir_from(i);
                    let out = link.dirs[d.index()];
                    let back = link.dirs[d.reverse().index()];
                    let other = &sc.nodes[o];
                    if other.kind == NodeKind::Ground {
                        stations.push(StationKnown {
                            asset: other.asset,
                            node: o,
                            link: l,
                            state: LinkState::Down,
                        });
                    } else {
                        peers.push(PeerKnown {
                            asset: other.asset,
                            node: o,
                            link: l,
                            state: LinkState::Down,
                            rate_out: out.rate,
                            rate_in: back.rate,
                            delay: out.delay,
                            advert: None,
                            last_heard: None,
                        });
                    }
                }
            }
            if peers.len() > oal_contract::MAX_PEERS {
                overflow.push((i, peers.len() - oal_contract::MAX_PEERS));
            }
            let forecasts = sc
                .forecasts
                .iter()
                .filter(|f| f.node == spec.asset)
                .map(|f| ForecastKnown {
                    station: f.station,
                    issued: f.issued,
                    opens: f.opens,
                    closes: f.closes,
                    rate: f.rate,
                })
                .collect();
            let peer_count = peers.len();
            let know =
                Knowledge::provision(spec.asset, peers, stations, forecasts, sc.protocol.history);
            let links_here = incident[i].clone();
            nodes.push(Node {
                asset: spec.asset,
                kind: spec.kind,
                hardware: spec.hardware.clone(),
                compute: Compute::new(spec.workers, spec.service),
                buffer_slots: spec.buffer_slots,
                storage_cap: spec.storage_bytes,
                storage_used: 0,
                terminals: spec.terminals,
                terminals_used: Vec::new(),
                link_enable: vec![true; links_here.len()],
                links: links_here,
                proto: Proto::new(peer_count),
                know,
                decide: DecideState::default(),
                timers: Timers::default(),
                loads: Loads::default(),
                power: Power::new(sc.treatments.power, &spec.hardware),
                thermal: Thermal::new(sc.treatments.thermal),
                ops: Ops {
                    mode: spec.mode,
                    config_gen: spec.config_gen,
                    fault_scale_ppm: oal_contract::PPM,
                },
                seq: 0,
            });
        }
        let world = World {
            nodes,
            links,
            index,
            bytes: ByteCounters::default(),
            credits: SortedMap::new(),
            duplicates: 0,
            invalid: 0,
            stale: 0,
        };
        Ok((world, overflow))
    }
}
