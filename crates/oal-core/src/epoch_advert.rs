//! Adverts a node already holds at the epoch (`Scenario::epoch_adverts`).
//!
//! Before the epoch the world is its provisioned initial state: no job released, no message
//! sent, every worker idle, provisioned forecasts known. A sample of a node's state at any
//! instant before the epoch is therefore its state at the epoch before the first event. An
//! epoch advert is that genuine advert, dated `sampled` and received at the epoch, so the
//! receiving node can offer to the sender from the start while the advert's age is whatever
//! the scenario sets. Nothing else changes: the sender still sends its own adverts from the
//! epoch on, and any private delay on them still applies.
//!
//! Every sender is sampled before any advert is delivered, so no sample reflects another epoch
//! advert, and with no advert held no route runs through a peer (the poisoned reverse of
//! `advert_to` is the identity). Delivery is a provisioned fact: no decision is triggered, no
//! history event is written, and a sink sees it as provisioned knowledge (`Sink::provisioned`),
//! not as an observation. The advert-expiry timer is armed as for any delivered advert.

use crate::kernel::Kernel;
use crate::knowledge::Obs;
use oal_contract::Dur;

impl Kernel {
    /// Folds every epoch advert into its receiver's knowledge. Called once, at the start.
    pub(crate) fn provision_epoch_adverts(&mut self) {
        if self.sc.epoch_adverts.is_empty() {
            return;
        }
        let ttl = self.sc.protocol.advert_ttl;
        let mut out = Vec::with_capacity(self.sc.epoch_adverts.len());
        for ea in &self.sc.epoch_adverts {
            let (Some(sender), Some(to)) = (self.ix_of(ea.sender), self.ix_of(ea.to)) else {
                continue;
            };
            let Some(alias) = self.w.nodes[to].know.alias_of_peer(ea.sender) else {
                continue;
            };
            let mut adv = self.current_advert(sender);
            adv.sampled = ea.sampled;
            adv.expires = ea.sampled.saturating_add(ttl);
            out.push((to, alias, adv));
        }
        let now = self.now();
        for (to, alias, advert) in out {
            let expires = advert.expires;
            // Provisioned, not observed: a trace records it with the node's starting knowledge.
            let obs = Obs::Advert { alias, advert };
            self.ledger
                .trace_provision(self.w.nodes[to].asset, now, &obs);
            self.w.nodes[to].know.observe(now, obs);
            self.arm_advert_expiry(to, alias, expires.saturating_add(Dur(1)));
        }
    }
}
