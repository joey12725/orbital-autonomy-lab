//! Policy contract: time, identifiers, the local decision record and its codecs. No dependency on the engine.
//!
//! A policy receives a [`LocalRecord`] and returns a [`Choice`]. Nothing else crosses. The record
//! carries only what one node could know: its own state, the job in hand, dated observations of
//! its neighbours under local aliases, its own contact forecasts, recent local events and a
//! bounded candidate menu whose estimates are a pure function of the record
//! ([`estimate::placement_menu`]). Routing keys ([`DecisionKey`]) travel beside the record and are
//! never part of it.
//!
//! Codecs, all deterministic:
//! - [`canonical_bytes`]: stable binary, for byte-identity tests and hashing;
//! - [`to_json`] / [`from_json`]: serde JSON that round-trips;
//! - [`to_text`]: compact prompt text using aliases only;
//! - [`to_tensors`]: the fixed `oal.obs/2` arrays, with [`feature_names`] and [`schema_digest`].

pub mod canonical;
pub mod decision;
pub mod estimate;
pub mod ids;
pub mod record;
pub mod tensor;
#[doc(hidden)]
pub mod testutil;
pub mod text;
pub mod time;

pub use canonical::{canonical_bytes, fnv1a64};
pub use decision::{
    Action, Candidate, Choice, DecisionKey, DecisionRequest, Estimate, Fallback, Policy,
};
pub use ids::{AssetId, JobAlias, PeerAlias};
pub use record::*;
pub use tensor::{feature_names, schema_digest, to_tensors, Tensors};
pub use text::to_text;
pub use time::{Dur, Time, MICROS_PER_SEC};

/// The record as JSON. Deterministic: field order is declaration order.
pub fn to_json(r: &LocalRecord) -> String {
    serde_json::to_string(r).expect("a record always serializes")
}

/// Parses a record from JSON and checks its bounds.
pub fn from_json(s: &str) -> Result<LocalRecord, String> {
    let r: LocalRecord = serde_json::from_str(s).map_err(|e| e.to_string())?;
    r.validate()?;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::sample_record;

    #[test]
    fn json_round_trips() {
        let r = sample_record();
        let s = to_json(&r);
        let back = from_json(&s).unwrap();
        assert_eq!(back, r);
        assert_eq!(canonical_bytes(&back), canonical_bytes(&r));
        assert_eq!(to_json(&back), s);
    }

    #[test]
    fn json_rejects_out_of_bound_records() {
        let mut r = sample_record();
        r.candidates[0].id = 5;
        assert!(from_json(&to_json(&r)).is_err());
    }

    #[test]
    fn record_never_names_assets() {
        // Peers carry aliases only; the JSON has no asset identifiers.
        let s = to_json(&sample_record());
        assert!(!s.contains("asset"));
    }
}
