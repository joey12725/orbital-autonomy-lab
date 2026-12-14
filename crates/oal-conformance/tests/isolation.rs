//! Hidden changes on the far side of the cut leave the island's records and choices identical.

use oal_conformance::split24_with;
use oal_contract::Mode;
use oal_contract::{AssetId, LocalRecord, Time};
use oal_core::message::MsgKind;
use oal_core::{
    Capture, Engine, FaultEffect, FaultSpec, Injection, InjectionEffect, JobId, MsgIdent, Scenario,
};
use std::sync::{Arc, Mutex};

const ISLAND: [AssetId; 3] = [AssetId(999), AssetId(42), AssetId(1)];

type Seen = Arc<Mutex<Vec<(AssetId, LocalRecord)>>>;

struct Spy {
    asset: AssetId,
    inner: Box<dyn oal_contract::Policy>,
    seen: Seen,
}

impl oal_contract::Policy for Spy {
    fn name(&self) -> &str {
        "spy"
    }
    fn decide(&mut self, r: &LocalRecord) -> oal_contract::Choice {
        let c = self.inner.decide(r);
        self.seen.lock().unwrap().push((self.asset, r.clone()));
        c
    }
}

/// Island records without the global sequence and cause numbers, plus island decisions.
fn island_view(
    sc: &Scenario,
    policy: &str,
) -> (Vec<String>, Vec<(AssetId, LocalRecord)>, oal_core::Digest) {
    let seen: Seen = Arc::default();
    let mut e = Engine::new(sc, 7, Capture::Off).unwrap();
    e.run(|info| {
        let inner = oal_policy::by_name(policy).unwrap();
        if ISLAND.contains(&info.asset) {
            Box::new(Spy {
                asset: info.asset,
                inner,
                seen: seen.clone(),
            })
        } else {
            inner
        }
    })
    .unwrap();
    let recs = e
        .ledger()
        .records()
        .iter()
        .filter(|r| r.actor.is_some_and(|a| ISLAND.contains(&a)))
        .map(|r| {
            let mut r = r.clone();
            r.seq = 0;
            r.cause = None;
            serde_json::to_string(&r).unwrap()
        })
        .collect();
    let d = seen.lock().unwrap().clone();
    (recs, d, e.digest())
}

#[test]
fn far_side_changes_leave_the_island_unchanged() {
    let base = split24_with(30, 95, 600);
    let mut changed = base.clone();
    let (a, b, r) = (AssetId(0), AssetId(7), AssetId(0xF000_0001));
    changed.private.faults = vec![
        FaultSpec {
            at: Time::secs(50),
            node: b,
            effect: FaultEffect::Throttle { ppm: 500_000 },
        },
        FaultSpec {
            at: Time::secs(30),
            node: a,
            effect: FaultEffect::LinkEnable {
                peer: b,
                enabled: false,
            },
        },
        FaultSpec {
            at: Time::secs(100),
            node: a,
            effect: FaultEffect::Mode {
                mode: Mode::Safe,
                config_gen: 2,
            },
        },
    ];
    changed.private.injections = vec![Injection {
        sender: a,
        ident: MsgIdent {
            kind: MsgKind::Result,
            to: r,
            job: Some(JobId(101)),
            attempt: Some((a, 1)),
            nth: 0,
        },
        effect: InjectionEffect::Drop,
        probability_ppm: 1_000_000,
    }];
    for p in ["local_only", "static_split", "greedy_pull"] {
        let (r0, d0, g0) = island_view(&base, p);
        let (r1, d1, g1) = island_view(&changed, p);
        assert!(!r0.is_empty() && !d0.is_empty());
        assert_ne!(g0, g1, "{p}: the far-side changes must change the run");
        assert_eq!(r0, r1, "{p}: island records differ");
        assert_eq!(d0, d1, "{p}: island decisions differ");
    }
}
