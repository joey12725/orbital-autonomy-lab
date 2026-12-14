//! A small scenario builder for tests and examples. Manifests go through `oal-scenario`.

use crate::ids::JobId;
use crate::scenario::{
    ContactWindow, DirSpec, ForecastSpec, Hardware, JobSpec, LinkSpec, NodeKind, NodeSpec,
    Scenario, ServiceRate,
};
use oal_contract::{AssetId, Dur, Mode, Time, REFERENCE_JOB_WORK};

/// Builds a [`Scenario`] in code.
#[derive(Clone, Debug)]
pub struct Builder {
    pub sc: Scenario,
}

/// A link direction with zero control airtime, as the fixtures declare.
pub fn dir(rate: u64, delay: Dur) -> DirSpec {
    DirSpec {
        rate,
        delay,
        control_airtime: Some(Dur::ZERO),
    }
}

impl Builder {
    pub fn new(name: &str, horizon: Time) -> Builder {
        Builder {
            sc: Scenario::new(name, horizon),
        }
    }

    fn node(
        &mut self,
        asset: u32,
        role: &str,
        kind: NodeKind,
        secs: u64,
        buffer: u8,
        terminals: u8,
    ) -> &mut Self {
        self.sc.nodes.push(NodeSpec {
            asset: AssetId(asset),
            role: role.into(),
            kind,
            hardware: Hardware::default(),
            workers: u8::from(kind == NodeKind::Compute),
            service: ServiceRate::secs_per_job(secs.max(1)),
            buffer_slots: buffer,
            storage_bytes: 10_000_000_000,
            terminals,
            mode: Mode::Nominal,
            config_gen: 1,
        });
        self
    }

    /// A compute node with one worker at `secs` seconds per reference job.
    pub fn compute(
        &mut self,
        asset: u32,
        role: &str,
        secs: u64,
        buffer: u8,
        terminals: u8,
    ) -> &mut Self {
        self.node(asset, role, NodeKind::Compute, secs, buffer, terminals)
    }

    pub fn relay(&mut self, asset: u32, role: &str, terminals: u8) -> &mut Self {
        self.node(asset, role, NodeKind::Relay, 1, 0, terminals)
    }

    pub fn ground(&mut self, asset: u32, role: &str, terminals: u8) -> &mut Self {
        self.node(asset, role, NodeKind::Ground, 1, 0, terminals)
    }

    /// A symmetric link with the given windows.
    pub fn link(
        &mut self,
        a: u32,
        b: u32,
        rate: u64,
        delay: Dur,
        windows: &[(Time, Time)],
    ) -> &mut Self {
        self.sc.links.push(LinkSpec {
            a: AssetId(a),
            b: AssetId(b),
            ab: dir(rate, delay),
            ba: dir(rate, delay),
            acquisition: Dur::ZERO,
        });
        let w = windows
            .iter()
            .map(|(s, e)| ContactWindow::new(*s, *e))
            .collect();
        self.sc.contacts.add(AssetId(a), AssetId(b), w);
        self
    }

    /// One reference job held by `holder`.
    pub fn job(
        &mut self,
        id: u64,
        holder: u32,
        release: Time,
        deadline: Time,
        input: u64,
        result: u64,
    ) -> &mut Self {
        self.sc.jobs.push(JobSpec {
            id: JobId(id),
            input_bytes: input,
            result_bytes: result,
            work: REFERENCE_JOB_WORK,
            release,
            deadline,
            value: 1,
            holder: AssetId(holder),
            model_version: 1,
        });
        self
    }

    pub fn forecast(
        &mut self,
        node: u32,
        station: u32,
        opens: Time,
        closes: Time,
        rate: u64,
    ) -> &mut Self {
        self.sc.forecasts.push(ForecastSpec {
            node: AssetId(node),
            station: AssetId(station),
            issued: Time::ZERO,
            opens,
            closes,
            rate,
        });
        self
    }

    pub fn build(&self) -> Scenario {
        self.sc.clone()
    }
}
