//! Ground-contact forecasts made from estimated elements.
//!
//! This file is the knowledge side of the geometric compiler ([`crate::geometry`]). Its only
//! input about motion is a list of dated estimates; the signature of [`forecasts`] cannot
//! receive the true orbits, and a unit test in `geometry.rs` scans this file's source to keep
//! it that way. A forecast is therefore what ground believed when it planned: shifted by the
//! estimate's along-track error, blind to outages and contention, and possibly predicting a
//! grazing pass that never happens.

use oal_contract::{AssetId, Time};
use oal_core::ForecastSpec;
use oal_orbit::{ground_windows, Asset, Env, EstimatedElements, Refine, Station};

/// Forecast ground contacts for every estimate over `[0, lookahead_us)`.
///
/// Each forecast is issued at its estimate's epoch (`t_est`, at or before zero), lists the
/// predicted pass edges and carries the class rate. Passes shorter than `min_usable_us` are
/// dropped, like true windows. The result is sorted by `(node, opens, station)`, because the
/// local record takes the first two forecasts that have not closed as "earliest first".
pub fn forecasts(
    estimates: &[(AssetId, EstimatedElements)],
    stations: &[Station],
    env: &Env,
    refine: &Refine,
    lookahead_us: i64,
    min_usable_us: i64,
    rate: u64,
) -> Result<Vec<ForecastSpec>, String> {
    if estimates.is_empty() || stations.is_empty() {
        return Ok(Vec::new());
    }
    let mut believed = Vec::with_capacity(estimates.len());
    let mut issued = std::collections::BTreeMap::new();
    for (id, e) in estimates {
        let orbit = e
            .orbit()
            .map_err(|err| format!("estimate of asset {id}: {err}"))?;
        believed.push(Asset { id: id.0, orbit });
        issued.insert(id.0, e.t_est);
    }
    let passes = ground_windows(&believed, stations, env, refine, 0, lookahead_us)
        .map_err(|e| format!("forecast passes: {e}"))?;
    let mut out: Vec<ForecastSpec> = passes
        .iter()
        .filter(|w| w.close - w.open >= min_usable_us)
        .map(|w| ForecastSpec {
            node: AssetId(w.a),
            station: AssetId(w.b),
            issued: Time(issued[&w.a]),
            opens: Time(w.open),
            closes: Time(w.close),
            rate,
        })
        .collect();
    out.sort_by_key(|f| (f.node, f.opens, f.station));
    Ok(out)
}
