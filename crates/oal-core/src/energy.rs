//! Illumination input and per-node power and thermal parameters, carried by the scenario.
//!
//! Illumination is a plain sorted list of steps `(time, node, sunlit ppm)`. Before its first
//! step a node is in full sun. A scripted source ([`ScriptedEclipses`], [`PeriodicSunlight`])
//! produces the list now; a geometric source from `oal-orbit` implements the same
//! [`IlluminationSource`] trait and produces the same list, as [`crate::ContactSource`] does for
//! windows. A source that rounds a geometric edge to the microsecond rounds eclipse entry down
//! (protective) and eclipse exit up (beneficial).
//!
//! Every parameter here is synthetic unless a manifest says otherwise. Nothing in this module
//! is read under an unconstrained treatment.

use crate::scenario::{NodeKind, Scenario};
use oal_contract::{AssetId, Dur, Time, PPM};
use serde::{Deserialize, Serialize};

/// One illumination change: from `at` on, `node` receives `sunlit_ppm` of full-sun input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct IlluminationStep {
    pub at: Time,
    pub node: AssetId,
    pub sunlit_ppm: u32,
}

/// Supplies illumination steps for one node, sorted by time. Implementations must be pure
/// functions of their inputs.
pub trait IlluminationSource {
    fn steps(&self, node: AssetId, horizon: Time) -> Vec<(Time, u32)>;
}

/// Builds the scenario's sorted step list for `nodes` from a source.
pub fn schedule(
    src: &dyn IlluminationSource,
    nodes: &[AssetId],
    horizon: Time,
) -> Vec<IlluminationStep> {
    let mut out: Vec<IlluminationStep> = nodes
        .iter()
        .flat_map(|&node| {
            src.steps(node, horizon)
                .into_iter()
                .map(move |(at, sunlit_ppm)| IlluminationStep {
                    at,
                    node,
                    sunlit_ppm,
                })
        })
        .collect();
    out.sort_by_key(|s| (s.at, s.node));
    out
}

/// One scripted eclipse: the listed nodes receive `sunlit_ppm` from `from` until `to`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Eclipse {
    pub nodes: Vec<AssetId>,
    pub from: Time,
    pub to: Time,
    pub sunlit_ppm: u32,
}

/// Scripted eclipses. Eclipses of one node must not overlap.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptedEclipses {
    pub eclipses: Vec<Eclipse>,
}

impl ScriptedEclipses {
    /// Adds an eclipse of `nodes` from `from` to `to` with no sunlight.
    pub fn add(&mut self, nodes: &[AssetId], from: Time, to: Time) -> &mut Self {
        self.eclipses.push(Eclipse {
            nodes: nodes.to_vec(),
            from,
            to,
            sunlit_ppm: 0,
        });
        self
    }
}

impl IlluminationSource for ScriptedEclipses {
    fn steps(&self, node: AssetId, _horizon: Time) -> Vec<(Time, u32)> {
        let mut spans: Vec<&Eclipse> = self
            .eclipses
            .iter()
            .filter(|e| e.nodes.contains(&node))
            .collect();
        spans.sort_by_key(|e| (e.from, e.to));
        let mut out = Vec::new();
        for e in spans {
            out.push((e.from, e.sunlit_ppm.min(PPM)));
            out.push((e.to, PPM));
        }
        out
    }
}

/// A circular-orbit stand-in: each period starts with `sunlit` of sunlight and ends in eclipse.
/// Periods start at `phase`; before `phase` the node is sunlit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeriodicSunlight {
    pub nodes: Vec<AssetId>,
    pub period: Dur,
    pub sunlit: Dur,
    pub phase: Dur,
}

impl IlluminationSource for PeriodicSunlight {
    fn steps(&self, node: AssetId, horizon: Time) -> Vec<(Time, u32)> {
        let mut out = Vec::new();
        if !self.nodes.contains(&node) || self.period.0 <= 0 || self.sunlit >= self.period {
            return out;
        }
        let mut start = Time(self.phase.0.max(0));
        while start <= horizon {
            let dark = start + self.sunlit;
            let light = start + self.period;
            if dark > horizon {
                break;
            }
            out.push((dark, 0));
            out.push((light, PPM));
            start = light;
        }
        out
    }
}

/// Exit margin above a reserve that manifests bind by default (`payload_margin`, `bus_margin`),
/// ppm of capacity. Synthetic.
pub const DEFAULT_MARGIN_PPM: u32 = 50_000;

/// How long an exit level must hold before a latch clears, as manifests bind by default
/// (`dwell_s`). Synthetic.
pub const DEFAULT_DWELL: Dur = Dur(60_000_000);

/// Battery and protective-load parameters for one node. Integer units; synthetic unless the
/// manifest says otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerParams {
    /// Usable capacity after any treatment multiplier, microjoules.
    pub capacity_uj: u64,
    /// Stored energy at time zero, microjoules.
    pub initial_uj: u64,
    /// Fraction of surplus bus power that reaches the store, ppm.
    pub charge_eff_ppm: u32,
    /// Fraction of energy taken from the store that reaches the bus, ppm.
    pub discharge_eff_ppm: u32,
    /// Most power the store may deliver at its terminals, milliwatts. Zero means no cap.
    pub discharge_cap_mw: u64,
    /// Payload is shed at or below this state of charge, ppm of capacity.
    pub payload_reserve_ppm: u32,
    /// Payload returns at `payload_reserve + payload_margin` after `dwell`.
    pub payload_margin_ppm: u32,
    /// The bus-safe latch engages at or below this state of charge. Zero disables it.
    pub bus_reserve_ppm: u32,
    pub bus_margin_ppm: u32,
    /// How long a latch's exit level must hold before the latch clears.
    pub dwell: Dur,
}

impl PowerParams {
    /// Parameters derived from sampled hardware alone, the fallback for a node without an
    /// energy spec: a full, lossless store with the hardware's payload reserve, no cap, and the
    /// manifest defaults for margins and dwell ([`DEFAULT_MARGIN_PPM`], [`DEFAULT_DWELL`]). The
    /// bus latch stays off, since a hardware reserve may lie below any default bus reserve. The
    /// payload margin is cut to what fits under full charge.
    pub fn from_hardware(hw: &crate::scenario::Hardware) -> PowerParams {
        PowerParams {
            capacity_uj: hw.battery_uj,
            initial_uj: hw.battery_uj,
            charge_eff_ppm: PPM,
            discharge_eff_ppm: PPM,
            discharge_cap_mw: 0,
            payload_reserve_ppm: hw.reserve_ppm,
            payload_margin_ppm: DEFAULT_MARGIN_PPM.min(PPM.saturating_sub(hw.reserve_ppm)),
            bus_reserve_ppm: 0,
            bus_margin_ppm: DEFAULT_MARGIN_PPM,
            dwell: DEFAULT_DWELL,
        }
    }

    fn validate(&self, who: AssetId) -> Result<(), String> {
        if self.initial_uj > self.capacity_uj {
            return Err(format!("node {who}: initial charge exceeds capacity"));
        }
        if self.charge_eff_ppm == 0
            || self.charge_eff_ppm > PPM
            || self.discharge_eff_ppm == 0
            || self.discharge_eff_ppm > PPM
        {
            return Err(format!("node {who}: efficiencies must lie in (0, 1]"));
        }
        let p = self.payload_reserve_ppm as u64 + self.payload_margin_ppm as u64;
        let b = self.bus_reserve_ppm as u64 + self.bus_margin_ppm as u64;
        if p > PPM as u64 || b > PPM as u64 {
            return Err(format!("node {who}: reserve plus margin exceeds capacity"));
        }
        if self.bus_reserve_ppm > self.payload_reserve_ppm {
            return Err(format!(
                "node {who}: bus reserve lies above payload reserve"
            ));
        }
        if self.dwell.0 < 0 {
            return Err(format!("node {who}: negative dwell"));
        }
        // With neither a margin nor a dwell a latch leaves at the level it entered and, once
        // its load is restored, enters again: it would chatter every microsecond.
        if self.dwell.0 == 0
            && ((self.payload_reserve_ppm > 0 && self.payload_margin_ppm == 0)
                || (self.bus_reserve_ppm > 0 && self.bus_margin_ppm == 0))
        {
            return Err(format!(
                "node {who}: a reserve needs an exit margin or a dwell"
            ));
        }
        Ok(())
    }
}

/// One heat store per node: `C dT/dt = Q_internal + Q_external * sunlit - G (T - T_sink)`, with
/// `G = cooling / (T_hot - T_sink)`, the sampled cooling capacity read as rejection at the hot
/// limit. Integer units; synthetic unless the manifest says otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThermalParams {
    pub heat_capacity_j_per_k: u64,
    pub sink_mk: i32,
    /// Throttle at or above this temperature.
    pub hot_mk: i32,
    /// The throttle clears at or below this temperature.
    pub recover_mk: i32,
    /// Payload trips off at or above this temperature; a procedure clears the trip.
    pub crit_mk: i32,
    pub initial_mk: i32,
    /// Absorbed external heat in full sun, milliwatts.
    pub external_mw: u64,
    /// Compute scale while throttled, ppm.
    pub throttle_ppm: u32,
}

impl ThermalParams {
    fn validate(&self, who: AssetId, cooling_mw: u64) -> Result<(), String> {
        if self.heat_capacity_j_per_k == 0 {
            return Err(format!("node {who}: heat capacity must be positive"));
        }
        if !(self.sink_mk < self.recover_mk
            && self.recover_mk < self.hot_mk
            && self.hot_mk < self.crit_mk)
        {
            return Err(format!(
                "node {who}: temperatures must satisfy sink < recover < hot < critical"
            ));
        }
        if cooling_mw == 0 {
            return Err(format!("node {who}: a heat store needs cooling capacity"));
        }
        if self.throttle_ppm > PPM {
            return Err(format!("node {who}: throttle factor exceeds 1"));
        }
        Ok(())
    }
}

/// Power and thermal parameters of one node. `None` leaves that store unmodelled for the node
/// (power then falls back to [`PowerParams::from_hardware`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeEnergy {
    pub asset: AssetId,
    pub power: Option<PowerParams>,
    pub thermal: Option<ThermalParams>,
}

/// Illumination and per-node parameters. Read only under modelled treatments.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnergySpec {
    /// Sorted by `(at, node)`.
    pub illumination: Vec<IlluminationStep>,
    pub nodes: Vec<NodeEnergy>,
}

impl EnergySpec {
    pub fn node(&self, asset: AssetId) -> Option<&NodeEnergy> {
        self.nodes.iter().find(|e| e.asset == asset)
    }

    /// Steps for one node in time order.
    pub fn steps_of(&self, asset: AssetId) -> Vec<(Time, u32)> {
        self.illumination
            .iter()
            .filter(|s| s.node == asset)
            .map(|s| (s.at, s.sunlit_ppm))
            .collect()
    }

    /// Replaces the illumination list with the steps `src` gives for every non-ground node.
    pub fn set_illumination(
        &mut self,
        sc_nodes: &[AssetId],
        src: &dyn IlluminationSource,
        h: Time,
    ) {
        self.illumination = schedule(src, sc_nodes, h);
    }

    pub(crate) fn validate(&self, sc: &Scenario) -> Result<(), String> {
        if self
            .illumination
            .windows(2)
            .any(|w| (w[1].at, w[1].node) < (w[0].at, w[0].node))
        {
            return Err("illumination steps are not sorted by time and node".into());
        }
        for s in &self.illumination {
            if sc.node(s.node).is_none() {
                return Err(format!("illumination names missing node {}", s.node));
            }
            if s.sunlit_ppm > PPM {
                return Err(format!("illumination of {} exceeds full sun", s.node));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for e in &self.nodes {
            let Some(spec) = sc.node(e.asset) else {
                return Err(format!("energy parameters name missing node {}", e.asset));
            };
            if !seen.insert(e.asset) {
                return Err(format!("energy parameters list node {} twice", e.asset));
            }
            if spec.kind == NodeKind::Ground {
                return Err(format!("ground node {} has no modelled stores", e.asset));
            }
            if let Some(p) = &e.power {
                p.validate(e.asset)?;
            }
            if let Some(t) = &e.thermal {
                t.validate(e.asset, spec.hardware.cooling_mw)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_and_periodic_sources_give_sorted_steps() {
        let (a, b) = (AssetId(1), AssetId(2));
        let mut s = ScriptedEclipses::default();
        s.add(&[a, b], Time::secs(100), Time::secs(200))
            .add(&[a], Time::secs(10), Time::secs(20));
        let steps = schedule(&s, &[a, b], Time::secs(1000));
        let a_steps: Vec<_> = steps.iter().filter(|x| x.node == a).map(|x| x.at).collect();
        assert_eq!(
            a_steps,
            [10, 20, 100, 200].map(Time::secs).to_vec(),
            "eclipses of one node in time order"
        );
        assert!(steps
            .windows(2)
            .all(|w| (w[0].at, w[0].node) <= (w[1].at, w[1].node)));
        let p = PeriodicSunlight {
            nodes: vec![a],
            period: Dur::secs(100),
            sunlit: Dur::secs(63),
            phase: Dur::ZERO,
        };
        assert_eq!(
            p.steps(a, Time::secs(250)),
            vec![
                (Time::secs(63), 0),
                (Time::secs(100), PPM),
                (Time::secs(163), 0),
                (Time::secs(200), PPM),
            ]
        );
        assert!(p.steps(b, Time::secs(250)).is_empty());
    }
}
