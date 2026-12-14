//! The operations block (`[scenario.ops]`), link slots, and the operations fault and injection
//! fields.
//!
//! ```toml
//! [scenario.ops.protect]            # protective controller and recovery procedure
//! detect_after_s = 0
//! limited_ppm = 500000
//! settle_s = 1380
//! measurements = 2
//! interval_s = 30
//! self_test_s = 60
//! dwell_s = 300
//! timeout_s = 3600
//! retries = 1
//! retry_after_s = 300
//! monitor_s = 600
//!
//! [scenario.ops.operator]
//! stale_after_s = 3600
//! last_reports = [{ node = "E", station = "G", sampled_s = -600, config_gen = 17, mode = "nominal" }]
//!
//! [[scenario.ops.commands]]
//! id = 1
//! station = "G"
//! target = "E"
//! queue_at_s = 6900
//! valid_until_s = 7800
//! requires_gen = 17                 # optional
//! action = "return_to_full_load"    # or "enter_limited"
//! authority = "operator"            # or "payload"
//!
//! [[scenario.ops.return_plans]]
//! node = "E"
//! station = "G"
//! slots = [{ use = "command", from_s = 0, to_s = 2 }, { use = "health", from_s = 2, to_s = 6 }]
//! ```
//!
//! A link's `slots` (offsets from each window's start, `dir` relative to the link's `a` and `b`)
//! apply to every window of the link. A return plan adds its slots to the windows of the link
//! between its node and station.

use super::Secs;
use oal_contract::{AssetId, Mode};
use oal_core::command::{Authority, CommandAction, CommandSpec};
use oal_core::message::Class;
use oal_core::operator::{OperatorSpec, ProvisionedReport};
use oal_core::ops::OpsSpec;
use oal_core::protect::ProtectSpec;
use oal_core::return_window::{PlanSlot, ReturnPlan, SlotUse};
use oal_core::{Slot, SlotDir};
use serde::Deserialize;

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpsBlock {
    #[serde(default)]
    protect: Option<ProtectBlock>,
    #[serde(default)]
    operator: Option<OperatorBlock>,
    #[serde(default)]
    commands: Vec<CommandBlock>,
    #[serde(default)]
    return_plans: Vec<PlanBlock>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProtectBlock {
    detect_after_s: Option<Secs>,
    limited_ppm: Option<u32>,
    settle_s: Option<Secs>,
    measurements: Option<u8>,
    interval_s: Option<Secs>,
    self_test_s: Option<Secs>,
    dwell_s: Option<Secs>,
    timeout_s: Option<Secs>,
    retries: Option<u8>,
    retry_after_s: Option<Secs>,
    monitor_s: Option<Secs>,
    reserve_margin_ppm: Option<u32>,
    thermal_margin_mk: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorBlock {
    stale_after_s: Option<Secs>,
    #[serde(default)]
    last_reports: Vec<ReportBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReportBlock {
    node: String,
    station: String,
    sampled_s: Secs,
    config_gen: u32,
    mode: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandBlock {
    id: u64,
    station: String,
    target: String,
    queue_at_s: Secs,
    valid_until_s: Secs,
    requires_gen: Option<u32>,
    action: String,
    #[serde(default = "operator")]
    authority: String,
}

fn operator() -> String {
    "operator".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanBlock {
    node: String,
    station: String,
    slots: Vec<PlanSlotBlock>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanSlotBlock {
    #[serde(rename = "use")]
    purpose: String,
    from_s: Secs,
    to_s: Secs,
}

/// A link slot: offsets from the window start, direction relative to the link's `a` and `b`.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SlotBlock {
    from_s: Secs,
    to_s: Secs,
    /// `forward` (a to b), `reverse` (b to a) or `both`.
    dir: String,
    /// `control` or `bulk`; any class when absent.
    class: Option<String>,
}

fn enum_of<T: serde::de::DeserializeOwned>(what: &str, s: &str) -> Result<T, String> {
    serde_json::from_value(serde_json::Value::String(s.to_string()))
        .map_err(|_| format!("unknown {what} `{s}`"))
}

/// The engine's slots for one link.
pub(crate) fn link_slots(blocks: &[SlotBlock]) -> Result<Vec<Slot>, String> {
    blocks
        .iter()
        .map(|s| {
            let dir = match s.dir.as_str() {
                "forward" => SlotDir::Forward,
                "reverse" => SlotDir::Reverse,
                "both" => SlotDir::Both,
                x => {
                    return Err(format!(
                        "slot direction `{x}` is not forward, reverse or both"
                    ))
                }
            };
            let class = match s.class.as_deref() {
                None => None,
                Some("control") => Some(Class::Control),
                Some("bulk") => Some(Class::Bulk),
                Some(x) => return Err(format!("slot class `{x}` is not control or bulk")),
            };
            let (from, to) = (s.from_s.dur(), s.to_s.dur());
            if to <= from {
                return Err("a link slot ends before it starts".into());
            }
            Ok(Slot {
                from,
                to,
                dir,
                class,
            })
        })
        .collect()
}

/// The operations spec, with roles resolved to assets.
pub(crate) fn ops_spec(
    b: &OpsBlock,
    role: &dyn Fn(&str) -> Result<AssetId, String>,
    mode_of: fn(&str) -> Result<Mode, String>,
) -> Result<OpsSpec, String> {
    let d = ProtectSpec::default();
    let p = b.protect.as_ref();
    let dur = |x: Option<Secs>, dflt| x.map_or(dflt, Secs::dur);
    let protect = match p {
        None => d,
        Some(p) => ProtectSpec {
            detect_after: dur(p.detect_after_s, d.detect_after),
            limited_ppm: p.limited_ppm.unwrap_or(d.limited_ppm),
            settle: dur(p.settle_s, d.settle),
            measurements: p.measurements.unwrap_or(d.measurements),
            interval: dur(p.interval_s, d.interval),
            self_test: dur(p.self_test_s, d.self_test),
            dwell: dur(p.dwell_s, d.dwell),
            timeout: dur(p.timeout_s, d.timeout),
            retries: p.retries.unwrap_or(d.retries),
            retry_after: dur(p.retry_after_s, d.retry_after),
            monitor: dur(p.monitor_s, d.monitor),
            reserve_margin_ppm: p.reserve_margin_ppm.unwrap_or(d.reserve_margin_ppm),
            thermal_margin_mk: p.thermal_margin_mk.unwrap_or(d.thermal_margin_mk),
        },
    };
    let mut operator = OperatorSpec::default();
    if let Some(o) = &b.operator {
        if let Some(s) = o.stale_after_s {
            operator.stale_after = s.dur();
        }
        for r in &o.last_reports {
            operator.last_reports.push(ProvisionedReport {
                node: role(&r.node)?,
                station: role(&r.station)?,
                sampled: r.sampled_s.time(),
                config_gen: r.config_gen,
                mode: mode_of(&r.mode)?,
            });
        }
    }
    let mut commands = Vec::new();
    for c in &b.commands {
        commands.push(CommandSpec {
            id: c.id,
            station: role(&c.station)?,
            target: role(&c.target)?,
            queue_at: c.queue_at_s.time(),
            valid_until: c.valid_until_s.time(),
            requires_gen: c.requires_gen,
            action: enum_of::<CommandAction>("command action", &c.action)?,
            authority: enum_of::<Authority>("authority", &c.authority)?,
        });
    }
    let mut return_plans = Vec::new();
    for r in &b.return_plans {
        let mut slots = Vec::new();
        for s in &r.slots {
            slots.push(PlanSlot {
                purpose: enum_of::<SlotUse>("slot use", &s.purpose)?,
                from: s.from_s.dur(),
                to: s.to_s.dur(),
            });
        }
        return_plans.push(ReturnPlan {
            node: role(&r.node)?,
            station: role(&r.station)?,
            slots,
        });
    }
    Ok(OpsSpec {
        protect,
        commands,
        operator,
        return_plans,
    })
}

/// The slots return plans add to the link between `a` and `b`.
pub(crate) fn plan_slots(ops: &OpsSpec, a: AssetId, b: AssetId) -> Vec<Slot> {
    ops.return_plans
        .iter()
        .filter(|p| (p.node, p.station) == (a, b) || (p.node, p.station) == (b, a))
        .flat_map(|p| p.link_slots(a))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_slot_fields_parse() {
        let s: SlotBlock =
            toml::from_str("from_s = 0\nto_s = 300\ndir = \"forward\"\nclass = \"bulk\"").unwrap();
        let v = link_slots(&[s]).unwrap();
        assert_eq!(v[0].dir, SlotDir::Forward);
        assert_eq!(v[0].class, Some(Class::Bulk));
        let s: SlotBlock = toml::from_str("from_s = 5\nto_s = 1\ndir = \"both\"").unwrap();
        assert!(link_slots(&[s]).is_err());
    }
}
