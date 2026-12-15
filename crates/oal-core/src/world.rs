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
use crate::rng;
use crate::scenario::{ContactSource, ContactWindow, Hardware, NodeKind, Scenario};
use crate::thermal::Thermal;
use crate::timers::Timers;
use oal_contract::{AssetId, Dur, LinkState, Time};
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

/// Most peers a node can alias: peer aliases are `u8`. Neighbours beyond this get no alias, are
/// logged at episode start, and never share another peer's alias.
pub const MAX_ALIASED_PEERS: usize = u8::MAX as usize + 1;

/// Neighbours a node has beyond what it can show or name, logged at episode start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerOverflow {
    pub node: NodeIx,
    /// Neighbours beyond the record's peer bound.
    pub beyond_record: usize,
    /// Neighbours beyond the alias space, which get no alias at all.
    pub unaliased: usize,
}

/// The canonical identity of a link: its endpoint assets, lower first.
pub fn canonical_pair(a: AssetId, b: AssetId) -> (AssetId, AssetId) {
    (a.min(b), a.max(b))
}

impl World {
    /// Builds the world: nodes in scenario order, links in canonical order with windows from
    /// `contacts`, and provisioned knowledge. Returns the neighbours each node has beyond the
    /// record's peer bound and beyond the alias space.
    ///
    /// Link identity is the canonical pair, lower asset first, whatever order and orientation
    /// the scenario lists links in: endpoint `a` is the lower asset, and link indices follow the
    /// canonical pairs. Event keys, ledger subjects and terminal contention (simultaneous window
    /// openings in key order, then retries in index order when a terminal frees) all use it.
    ///
    /// Peer aliases are a keyed permutation of each node's neighbours: they are sorted by a
    /// stateless draw on `(seed, node, peer)`. The order is stable for a run, independent of how
    /// links are listed, and rotates between seeds, so a policy cannot learn a role from an
    /// alias position.
    ///
    /// A forecast issued at or before the epoch is provisioned. One issued later is learned when
    /// it is issued, through [`crate::knowledge::Obs::Forecast`].
    pub fn build(
        sc: &Scenario,
        contacts: &dyn ContactSource,
        seed: u64,
    ) -> Result<(World, Vec<PeerOverflow>), String> {
        sc.validate()?;
        let mut index = SortedMap::new();
        for (i, n) in sc.nodes.iter().enumerate() {
            index.insert(n.asset, i);
        }
        let mut specs: Vec<(AssetId, AssetId, [crate::scenario::DirSpec; 2], Dur)> = sc
            .links
            .iter()
            .map(|spec| {
                if spec.a < spec.b {
                    (spec.a, spec.b, [spec.ab, spec.ba], spec.acquisition)
                } else {
                    (spec.b, spec.a, [spec.ba, spec.ab], spec.acquisition)
                }
            })
            .collect();
        specs.sort_by_key(|(a, b, ..)| (*a, *b));
        let mut links = Vec::new();
        let mut incident: Vec<Vec<(LinkIx, NodeIx)>> = vec![Vec::new(); sc.nodes.len()];
        for (l, (a_asset, b_asset, dirs, acquisition)) in specs.into_iter().enumerate() {
            let a = *index.get(&a_asset).expect("validated");
            let b = *index.get(&b_asset).expect("validated");
            let windows = contacts.windows(a_asset, b_asset);
            check_windows(a_asset, b_asset, &windows)?;
            links.push(Link {
                a,
                b,
                a_asset,
                b_asset,
                dirs,
                acquisition,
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
                injections: Default::default(),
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
            let me = spec.asset.0 as u64;
            peers.sort_by_key(|p| {
                (
                    rng::draw(seed, "peer_alias", me, p.asset.0 as u64, 0),
                    p.asset,
                )
            });
            let neighbours = peers.len();
            peers.truncate(MAX_ALIASED_PEERS);
            if neighbours > oal_contract::MAX_PEERS {
                overflow.push(PeerOverflow {
                    node: i,
                    beyond_record: neighbours - oal_contract::MAX_PEERS,
                    unaliased: neighbours - peers.len(),
                });
            }
            let peer_count = peers.len();
            let mut know =
                Knowledge::provision(spec.asset, peers, stations, Vec::new(), sc.protocol.history);
            for issue in forecast_issues(sc, spec.asset) {
                if issue[0].issued <= Time::ZERO {
                    know.learn_forecasts(issue);
                }
            }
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
                ops: Ops::new(spec.mode, spec.config_gen),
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

/// A node's forecasts grouped into issues, in issue order: every forecast for one station with
/// one issue time is one issue, and a later issue for a station replaces the earlier ones.
pub fn forecast_issues(sc: &Scenario, node: AssetId) -> Vec<Vec<ForecastKnown>> {
    let mut all: Vec<ForecastKnown> = sc
        .forecasts
        .iter()
        .filter(|f| f.node == node)
        .map(|f| ForecastKnown {
            station: f.station,
            issued: f.issued,
            opens: f.opens,
            closes: f.closes,
            rate: f.rate,
        })
        .collect();
    all.sort_by_key(|f| (f.issued, f.station, f.opens, f.closes, f.rate));
    let mut out: Vec<Vec<ForecastKnown>> = Vec::new();
    for f in all {
        match out.last_mut() {
            Some(issue) if (issue[0].issued, issue[0].station) == (f.issued, f.station) => {
                issue.push(f)
            }
            _ => out.push(vec![f]),
        }
    }
    out
}
