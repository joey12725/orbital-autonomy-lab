//! The ground segment: validation, deduplication by job ID and the one credit per job.
//!
//! A ground station checks a result's checksum against the job's model version, credits the
//! first valid result for each job ID once, on time when received at or before the deadline,
//! and acknowledges custody to the sender either way.

use crate::ids::NodeIx;
use crate::kernel::Kernel;
use crate::ledger::{Outcome, Record, RecordKind, Subject};
use crate::message::{Custody, Message, Payload};
use crate::protocol::expected_checksum;
use crate::world::Credit;

impl Kernel {
    pub(crate) fn ground_on_message(&mut self, n: NodeIx, msg: Message) {
        if matches!(
            msg.payload,
            Payload::CommandStatus(_) | Payload::Health(_) | Payload::Incident(_)
        ) {
            return self.operator_on_report(n, msg);
        }
        let Payload::Result {
            attempt,
            model_version,
            checksum,
            created,
            transfer,
        } = msg.payload
        else {
            return;
        };
        let now = self.now();
        let job = attempt.job;
        let spec = self.sc.job(job).cloned();
        let valid = spec.as_ref().is_some_and(|s| {
            s.model_version == model_version && checksum == expected_checksum(job, model_version)
        });
        let outcome = match &spec {
            _ if !valid => Outcome::Invalid,
            _ if self.w.credits.contains_key(&job) => Outcome::Duplicate,
            Some(s) if now <= s.deadline => Outcome::Credited,
            _ => Outcome::Late,
        };
        match outcome {
            Outcome::Invalid => self.w.invalid += 1,
            Outcome::Duplicate => self.w.duplicates += 1,
            _ => {
                let s = spec.expect("valid result has a job");
                self.w.credits.insert(
                    job,
                    Credit {
                        job,
                        attempt,
                        station: self.asset(n),
                        at: now,
                        on_time: outcome == Outcome::Credited,
                        value: s.value,
                    },
                );
            }
        }
        let mut rec = Record::new(RecordKind::GroundReceived, Subject::Attempt(attempt));
        rec.actor = Some(self.asset(n));
        rec.peer = Some(msg.sender);
        rec.bytes = msg.bytes;
        rec.sampled = Some(created);
        rec.received = Some(now);
        rec.outcome = outcome;
        rec.observers = vec![self.asset(n)];
        let seq = self.log(rec);
        let prev = self.cause.replace(seq);
        self.operator_on_result(n, attempt, outcome);
        self.send(
            n,
            msg.from,
            Payload::Receipt {
                custody: Custody::Result(attempt, transfer),
                advert: None,
            },
            0,
        );
        self.cause = prev;
    }
}
