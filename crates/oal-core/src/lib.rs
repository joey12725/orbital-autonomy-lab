//! Engine kernel: one event loop for motion, communications, power, heat, compute and operations.
//!
//! | Module | What it owns |
//! |---|---|
//! | [`scenario`] | The resolved scenario, the [`ContactSource`] trait and scripted contacts |
//! | [`event`] | Typed events, the total order key and the queue |
//! | [`kernel`] | Kernel state and the helpers every subsystem uses |
//! | [`world`] | Nodes, links, ground credits; construction from a scenario |
//! | [`compute`] | Workers, the FIFO queue, exact rational service, the compute-scale cell |
//! | [`comms`] | Windows, terminals, per-direction FIFO channels, transfers, injections |
//! | [`protocol`] | Adverts, offers, inputs, receipts, queries, result routing |
//! | [`knowledge`] | Per-node knowledge, changed only by observations |
//! | [`record`] | Local sensors and the record builder |
//! | [`decision`] | Raising requests at the barrier, revalidation, fallback, application |
//! | [`timers`] | Node-local timers |
//! | [`loads`], [`power`], [`thermal`], [`ops`] | Load registry, energy, heat, mode and cells |
//! | [`energy`] | Illumination sources and per-node power and thermal parameters |
//! | [`protect`] | The protective controller and the recovery procedure |
//! | [`command`] | Ground commands: authority, age, generation and margin checks, lifecycle |
//! | [`operator`] | Ground's operator records, satellite reports and reconciliation |
//! | [`return_window`] | Reserved-slot plans for a return contact |
//! | [`ledger`] | Records, the BLAKE3 chain, capture sinks |
//! | [`engine`] | The public API |
//!
//! Ground validation lives in `ground`, keyed draws in [`rng`], zero-time cycle detection in
//! `cycle`.

pub mod command;
pub mod comms;
pub mod compute;
mod cycle;
pub mod decision;
pub mod energy;
pub mod engine;
mod epoch_advert;
pub mod event;
#[doc(hidden)]
pub mod fixture;
mod ground;
pub mod ids;
pub mod kernel;
pub mod knowledge;
pub mod ledger;
pub mod loads;
pub mod message;
pub mod operator;
pub mod ops;
pub mod power;
pub mod protect;
pub mod protocol;
pub mod record;
pub mod return_window;
pub mod rng;
pub mod scenario;
pub mod thermal;
pub mod timers;
pub mod world;

pub use energy::{
    EnergySpec, IlluminationSource, IlluminationStep, NodeEnergy, PeriodicSunlight, PowerParams,
    ScriptedEclipses, ThermalParams,
};
pub use engine::{Boundary, Engine, EngineError, NodeInfo, Snapshot};
pub use ids::{AttemptId, JobId};
pub use ledger::ObservationTrace;
pub use ledger::{
    Capture, DecisionTrace, Digest, FallbackReason, Fold, Ledger, Outcome, Record, RecordKind,
    Records, Retention, Sink, Subject, KERNEL_KINDS,
};
pub use scenario::{
    Constraint, ContactSource, ContactWindow, DecisionProfile, DirSpec, EpochAdvert, FaultEffect,
    FaultSpec, ForecastSpec, Hardware, Injection, InjectionEffect, JobSpec, Limits, LinkSpec,
    MsgIdent, NodeKind, NodeSpec, Private, ProtocolParams, Scenario, Scoring, ScriptedContacts,
    ServiceRate, Slot, SlotDir, Treatments,
};
pub use world::Credit;
