//! Hardware binding of power and thermal parameters, and the manifest's illumination input.
//!
//! The block lives at `[scenario.energy]` because a battery multiplier, an initial-charge
//! convention or a tighter thermal family is a treatment of one parent population, not a new
//! population. Sampled values (array output, battery energy, cooling, bus and payload draw,
//! reserve fraction) come from the parent fleet by asset ID and are never resampled. Values the
//! sampler lacks come from a per-kind constants table, `[scenario.energy.kinds.<kind>]`. Every
//! one of them is synthetic.
//!
//! ```toml
//! [scenario.energy]
//! battery_factor = 1.25              # applied after sampling, to the same IDs
//! initial_charge = "fixed_fraction"  # or "equal_energy": the fraction of the unscaled battery
//! initial_fraction = 0.9             # default: the fleet file's [eclipse] initial_soc
//! cooling_factor = 1.0               # a tighter thermal family scales sampled cooling down
//!
//! [scenario.energy.kinds.compute]
//! radio_kw = 0.2
//! hot_k = 330.0
//!
//! [[scenario.energy.eclipses]]
//! nodes = ["E"]
//! from_s = 0
//! to_s = 1800
//!
//! [scenario.energy.orbit]            # sunlit first, then eclipse, every period
//! nodes = ["E", "D"]
//! period_s = 5700
//! sunlit_s = 3591
//! ```
//!
//! Nothing here changes the scenario under `power = "unconstrained"` and
//! `thermal = "unconstrained"`: the block is parsed and checked, and then ignored.

use oal_contract::{AssetId, Dur, Time, PPM};
use oal_core::{
    energy::{schedule, DEFAULT_DWELL, DEFAULT_MARGIN_PPM},
    Constraint, NodeEnergy, NodeKind, PeriodicSunlight, PowerParams, Scenario, ScriptedEclipses,
    ThermalParams,
};
use serde::Deserialize;
use std::collections::BTreeMap;

/// `[scenario.energy]`.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnergyBlock {
    #[serde(default = "one_f")]
    pub battery_factor: f64,
    #[serde(default = "one_f")]
    pub cooling_factor: f64,
    #[serde(default)]
    pub initial_charge: InitialCharge,
    pub initial_fraction: Option<f64>,
    #[serde(default)]
    pub kinds: BTreeMap<String, KindConstants>,
    #[serde(default)]
    pub eclipses: Vec<EclipseBlock>,
    pub orbit: Option<OrbitBlock>,
}

fn one_f() -> f64 {
    1.0
}

/// How the store starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitialCharge {
    /// `initial_fraction` of the capacity after the battery factor: a larger battery also
    /// starts with more energy.
    #[default]
    FixedFraction,
    /// `initial_fraction` of the sampled capacity before the factor, the same energy for every
    /// factor, clamped to the scaled capacity where it does not fit.
    EqualEnergy,
}

/// Per-kind constants the sampler lacks. All synthetic; defaults are illustrative.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct KindConstants {
    pub radio_kw: f64,
    /// Zero means no cap.
    pub discharge_cap_kw: f64,
    pub charge_efficiency: f64,
    pub discharge_efficiency: f64,
    /// Exit margin above the payload reserve, fraction of capacity.
    pub payload_margin: f64,
    /// Bus reserve, fraction of capacity. Zero disables the bus-safe latch.
    pub bus_reserve: f64,
    pub bus_margin: f64,
    pub dwell_s: f64,
    pub heat_capacity_kj_per_k: f64,
    pub sink_k: f64,
    pub hot_k: f64,
    pub recover_k: f64,
    pub crit_k: f64,
    pub initial_k: f64,
    /// Absorbed external heat in full sun.
    pub external_kw: f64,
    /// Compute scale while throttled.
    pub throttle_factor: f64,
    /// Multiplies this kind's sampled cooling on top of the block's `cooling_factor`, so a
    /// thermal family can tighten one kind (compute) and leave another (relay) unchanged.
    pub cooling_factor: f64,
}

impl Default for KindConstants {
    fn default() -> Self {
        KindConstants {
            radio_kw: 0.0,
            discharge_cap_kw: 0.0,
            charge_efficiency: 1.0,
            discharge_efficiency: 1.0,
            payload_margin: DEFAULT_MARGIN_PPM as f64 / PPM as f64,
            bus_reserve: 0.10,
            bus_margin: DEFAULT_MARGIN_PPM as f64 / PPM as f64,
            dwell_s: DEFAULT_DWELL.0 as f64 / 1e6,
            heat_capacity_kj_per_k: 2_000.0,
            sink_k: 250.0,
            hot_k: 330.0,
            recover_k: 320.0,
            crit_k: 345.0,
            initial_k: 293.15,
            external_kw: 0.0,
            throttle_factor: 0.5,
            cooling_factor: 1.0,
        }
    }
}

/// One scripted eclipse.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EclipseBlock {
    pub nodes: Vec<String>,
    pub from_s: f64,
    pub to_s: f64,
    #[serde(default)]
    pub sunlit: f64,
}

/// Periodic sunlight: `sunlit_s` of sun at the start of every `period_s`, from `phase_s`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitBlock {
    pub nodes: Vec<String>,
    pub period_s: f64,
    pub sunlit_s: f64,
    #[serde(default)]
    pub phase_s: f64,
}

fn us(s: f64) -> i64 {
    (s * 1e6).round() as i64
}

fn ppm(x: f64) -> Result<u32, String> {
    if !(0.0..=1.0).contains(&x) {
        return Err(format!("fraction {x} lies outside [0, 1]"));
    }
    Ok((x * PPM as f64).round() as u32)
}

fn mk(k: f64) -> i32 {
    (k * 1000.0).round() as i32
}

fn mw(kw: f64) -> u64 {
    (kw * 1e6).round().max(0.0) as u64
}

fn kind_name(k: NodeKind) -> &'static str {
    match k {
        NodeKind::Compute => "compute",
        NodeKind::Relay => "relay",
        NodeKind::Ground => "ground",
    }
}

/// Power parameters for sampled hardware under a treatment.
pub fn power_params(
    battery_uj: u64,
    reserve_ppm: u32,
    c: &KindConstants,
    block: &EnergyBlock,
    initial_fraction: f64,
) -> Result<PowerParams, String> {
    if !(block.battery_factor.is_finite() && block.battery_factor > 0.0) {
        return Err("battery_factor must be positive".into());
    }
    let capacity_uj = (battery_uj as f64 * block.battery_factor).round() as u64;
    let f = ppm(initial_fraction)? as u128;
    let initial_uj = match block.initial_charge {
        InitialCharge::FixedFraction => (capacity_uj as u128 * f / PPM as u128) as u64,
        InitialCharge::EqualEnergy => {
            ((battery_uj as u128 * f / PPM as u128) as u64).min(capacity_uj)
        }
    };
    Ok(PowerParams {
        capacity_uj,
        initial_uj,
        charge_eff_ppm: ppm(c.charge_efficiency)?,
        discharge_eff_ppm: ppm(c.discharge_efficiency)?,
        discharge_cap_mw: mw(c.discharge_cap_kw),
        payload_reserve_ppm: reserve_ppm,
        payload_margin_ppm: ppm(c.payload_margin)?,
        bus_reserve_ppm: ppm(c.bus_reserve)?,
        bus_margin_ppm: ppm(c.bus_margin)?,
        dwell: Dur(us(c.dwell_s)),
    })
}

/// Thermal parameters from the constants table.
pub fn thermal_params(c: &KindConstants) -> Result<ThermalParams, String> {
    // Also refuses NaN.
    if c.heat_capacity_kj_per_k.is_nan() || c.heat_capacity_kj_per_k <= 0.0 {
        return Err("heat_capacity_kj_per_k must be positive".into());
    }
    Ok(ThermalParams {
        heat_capacity_j_per_k: (c.heat_capacity_kj_per_k * 1000.0).round() as u64,
        sink_mk: mk(c.sink_k),
        hot_mk: mk(c.hot_k),
        recover_mk: mk(c.recover_k),
        crit_mk: mk(c.crit_k),
        initial_mk: mk(c.initial_k),
        external_mw: mw(c.external_kw),
        throttle_ppm: ppm(c.throttle_factor)?,
    })
}

/// Binds power and thermal parameters to the scenario's fleet nodes, by parent asset ID, and
/// resolves the illumination input. `role` maps a role name to its asset; `default_fraction`
/// is the fleet file's initial charge. Leaves the scenario untouched unless a treatment is
/// modelled.
pub fn bind(
    sc: &mut Scenario,
    block: Option<&EnergyBlock>,
    default_fraction: Option<f64>,
    role: &dyn Fn(&str) -> Result<AssetId, String>,
) -> Result<(), String> {
    let default_block = EnergyBlock {
        battery_factor: 1.0,
        cooling_factor: 1.0,
        ..EnergyBlock::default()
    };
    let block = block.unwrap_or(&default_block);
    // Resolve names and check the block even when it is ignored.
    let mut eclipses = ScriptedEclipses::default();
    for e in &block.eclipses {
        let nodes = e
            .nodes
            .iter()
            .map(|r| role(r))
            .collect::<Result<Vec<_>, _>>()?;
        if e.to_s < e.from_s {
            return Err("an eclipse ends before it starts".into());
        }
        eclipses.eclipses.push(oal_core::energy::Eclipse {
            nodes,
            from: Time(us(e.from_s)),
            to: Time(us(e.to_s)),
            sunlit_ppm: ppm(e.sunlit)?,
        });
    }
    for a in eclipses.eclipses.iter().flat_map(|e| e.nodes.iter()) {
        let mut spans: Vec<(Time, Time)> = eclipses
            .eclipses
            .iter()
            .filter(|e| e.nodes.contains(a))
            .map(|e| (e.from, e.to))
            .collect();
        spans.sort();
        if spans.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(format!("eclipses of node {a} overlap"));
        }
    }
    let orbit = match &block.orbit {
        Some(o) => {
            if !(o.period_s > 0.0 && (0.0..o.period_s).contains(&o.sunlit_s)) {
                return Err("orbit needs period_s > sunlit_s >= 0".into());
            }
            Some(PeriodicSunlight {
                nodes: o.nodes.iter().map(|r| role(r)).collect::<Result<_, _>>()?,
                period: Dur(us(o.period_s)),
                sunlit: Dur(us(o.sunlit_s)),
                phase: Dur(us(o.phase_s)),
            })
        }
        None => None,
    };
    if !(block.cooling_factor.is_finite() && block.cooling_factor > 0.0) {
        return Err("cooling_factor must be positive".into());
    }
    if block
        .kinds
        .values()
        .any(|c| !(c.cooling_factor.is_finite() && c.cooling_factor > 0.0))
    {
        return Err("a kind's cooling_factor must be positive".into());
    }
    let power = sc.treatments.power == Constraint::Modelled;
    let thermal = sc.treatments.thermal == Constraint::Modelled;
    if !power && !thermal {
        return Ok(());
    }
    let fraction = block.initial_fraction.or(default_fraction).unwrap_or(1.0);
    let defaults = KindConstants::default();
    let mut nodes = Vec::new();
    for n in &mut sc.nodes {
        if n.asset.is_external() || n.kind == NodeKind::Ground {
            continue;
        }
        let c = block.kinds.get(kind_name(n.kind)).unwrap_or(&defaults);
        let hw = &mut n.hardware;
        if hw.radio_mw == 0 {
            hw.radio_mw = mw(c.radio_kw) as u32;
        }
        let p = if power {
            Some(power_params(
                hw.battery_uj,
                hw.reserve_ppm,
                c,
                block,
                fraction,
            )?)
        } else {
            None
        };
        let t = if thermal {
            hw.cooling_mw =
                (hw.cooling_mw as f64 * block.cooling_factor * c.cooling_factor).round() as u64;
            let t = thermal_params(c)?;
            hw.hot_limit_mk = t.hot_mk;
            Some(t)
        } else {
            None
        };
        nodes.push(NodeEnergy {
            asset: n.asset,
            power: p,
            thermal: t,
        });
    }
    sc.energy.nodes = nodes;
    let assets: Vec<AssetId> = sc
        .nodes
        .iter()
        .filter(|n| n.kind != NodeKind::Ground)
        .map(|n| n.asset)
        .collect();
    let mut steps = schedule(&eclipses, &assets, sc.horizon);
    if let Some(o) = &orbit {
        if o.nodes
            .iter()
            .any(|a| eclipses.eclipses.iter().any(|e| e.nodes.contains(a)))
        {
            return Err("a node has both scripted eclipses and an orbit".into());
        }
        steps.extend(schedule(o, &assets, sc.horizon));
        steps.sort_by_key(|s| (s.at, s.node));
    }
    sc.energy.illumination = steps;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oal_core::fixture::Builder;
    use oal_core::Treatments;

    fn scenario(power: Constraint, thermal: Constraint) -> Scenario {
        let mut b = Builder::new("bind", Time::secs(100));
        b.compute(1, "X", 60, 1, 1).ground(0xF000_0000, "G", 1);
        let mut sc = b.build();
        sc.treatments = Treatments { power, thermal };
        let hw = &mut sc.nodes[0].hardware;
        hw.battery_uj = 1_000_000;
        hw.cooling_mw = 1_000;
        sc
    }

    fn role(r: &str) -> Result<AssetId, String> {
        match r {
            "X" => Ok(AssetId(1)),
            _ => Err(format!("no role {r}")),
        }
    }

    fn eclipse(from_s: f64, to_s: f64) -> EclipseBlock {
        EclipseBlock {
            nodes: vec!["X".into()],
            from_s,
            to_s,
            sunlit: 0.0,
        }
    }

    #[test]
    fn unconstrained_treatments_leave_the_scenario_untouched() {
        let block = EnergyBlock {
            battery_factor: 2.0,
            cooling_factor: 0.5,
            eclipses: vec![eclipse(0.0, 50.0)],
            ..EnergyBlock::default()
        };
        let plain = scenario(Constraint::Unconstrained, Constraint::Unconstrained);
        let mut sc = plain.clone();
        bind(&mut sc, Some(&block), Some(0.9), &role).unwrap();
        assert_eq!(
            serde_json::to_string(&sc).unwrap(),
            serde_json::to_string(&plain).unwrap()
        );
        // The block is still checked.
        let bad = EnergyBlock {
            eclipses: vec![eclipse(0.0, 50.0), eclipse(40.0, 60.0)],
            ..block
        };
        let err = bind(&mut sc, Some(&bad), None, &role).unwrap_err();
        assert!(err.contains("overlap"), "{err}");
    }

    #[test]
    fn the_battery_factor_applies_after_sampling_under_both_conventions() {
        for (convention, factor, want_cap, want_initial) in [
            (InitialCharge::FixedFraction, 1.25, 1_250_000, 1_125_000),
            (InitialCharge::FixedFraction, 0.75, 750_000, 675_000),
            (InitialCharge::EqualEnergy, 1.25, 1_250_000, 900_000),
            (InitialCharge::EqualEnergy, 0.75, 750_000, 750_000),
        ] {
            let mut sc = scenario(Constraint::Modelled, Constraint::Unconstrained);
            let block = EnergyBlock {
                battery_factor: factor,
                cooling_factor: 1.0,
                initial_charge: convention,
                ..EnergyBlock::default()
            };
            bind(&mut sc, Some(&block), Some(0.9), &role).unwrap();
            let p = sc.energy.node(AssetId(1)).unwrap().power.clone().unwrap();
            assert_eq!(
                (p.capacity_uj, p.initial_uj),
                (want_cap, want_initial),
                "{convention:?} {factor}"
            );
            // The sampled hardware itself is not rescaled; ground nodes get no store.
            assert_eq!(sc.nodes[0].hardware.battery_uj, 1_000_000);
            assert!(sc.energy.node(AssetId(0xF000_0000)).is_none());
        }
    }

    #[test]
    fn cooling_factor_and_illumination_bind_under_a_modelled_treatment() {
        let mut sc = scenario(Constraint::Unconstrained, Constraint::Modelled);
        let block = EnergyBlock {
            battery_factor: 1.0,
            cooling_factor: 0.85,
            eclipses: vec![eclipse(10.0, 20.0)],
            ..EnergyBlock::default()
        };
        bind(&mut sc, Some(&block), None, &role).unwrap();
        assert_eq!(sc.nodes[0].hardware.cooling_mw, 850);
        assert_eq!(sc.nodes[0].hardware.hot_limit_mk, 330_000);
        let steps: Vec<_> = sc
            .energy
            .illumination
            .iter()
            .map(|s| (s.at, s.sunlit_ppm))
            .collect();
        assert_eq!(steps, vec![(Time::secs(10), 0), (Time::secs(20), PPM)]);
        let both = EnergyBlock {
            orbit: Some(OrbitBlock {
                nodes: vec!["X".into()],
                period_s: 50.0,
                sunlit_s: 30.0,
                phase_s: 0.0,
            }),
            ..block
        };
        let err = bind(&mut sc, Some(&both), None, &role).unwrap_err();
        assert!(err.contains("both"), "{err}");
    }
}
