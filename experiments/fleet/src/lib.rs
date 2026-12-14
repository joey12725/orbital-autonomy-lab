//! Resolve permanent hardware by parent fleet identity, independent of policy, trace or fidelity.
use serde::Deserialize;
use std::f64::consts::TAU;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Spec {
    Fixed(f64),
    Uniform {
        min: f64,
        max: f64,
    },
    Normal {
        min: f64,
        max: f64,
        mean: f64,
        sigma: f64,
    },
}

impl Spec {
    fn check(&self, upper: f64) -> bool {
        let (lo, hi) = match *self {
            Self::Fixed(x) => (x, x),
            Self::Uniform { min, max } if min < max => (min, max),
            Self::Normal {
                min,
                max,
                mean,
                sigma,
            } if sigma.is_finite() && sigma > 0. && min <= mean && mean <= max && max > min => {
                (min, max)
            }
            _ => return false,
        };
        lo > 0. && hi.is_finite() && hi < upper
    }

    fn draw(&self, mut rng: Stream) -> Result<f64, String> {
        match *self {
            Self::Fixed(x) => Ok(x),
            Self::Uniform { min, max } => Ok(min + (max - min) * rng.unit()),
            Self::Normal {
                min,
                max,
                mean,
                sigma,
            } => {
                for _ in 0..1024 {
                    // For narrow cuts sample a uniform candidate and accept in
                    // proportion to its density. Avoid excessive tail retries.
                    if max - min < sigma {
                        let candidate = min + (max - min) * rng.unit();
                        let z = (candidate - mean) / sigma;
                        if rng.unit() <= (-0.5 * z * z).exp() {
                            return Ok(candidate);
                        }
                        continue;
                    }
                    let z = (-2. * rng.unit().ln()).sqrt() * (TAU * rng.unit()).cos();
                    let x = mean + z * sigma;
                    if (min..=max).contains(&x) {
                        return Ok(x);
                    }
                }
                Err("truncated normal did not converge".into())
            }
        }
    }
}

// SplitMix64, separate streams for the shuffle and each (parent ID, field).
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let x = self.0;
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    name: String,
    weight: u32,
    altitude_km: Spec,
    link_mbps: Spec,
    solar_kw: Spec,
    battery_kwh: Spec,
    cooling_kw: Spec,
    bus_kw: Spec,
    payload_kw: Spec,
    reserve_fraction: Spec,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eclipse {
    pub minutes: f64,
    pub initial_soc: f64,
    pub battery_factors: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    seed: u64,
    population: u32,
    types: Vec<Profile>,
    eclipse: Eclipse,
}
pub struct Fleet {
    cfg: Config,
    slots: Vec<u16>,
}

#[derive(Debug, PartialEq, Clone)]
pub struct Satellite<'a> {
    pub id: u32,
    pub kind: &'a str,
    pub altitude_km: f64,
    pub link_mbps: f64,
    pub solar_kw: f64,
    pub battery_kwh: f64,
    pub cooling_kw: f64,
    pub bus_kw: f64,
    pub payload_kw: f64,
    pub reserve_fraction: f64,
}

impl Fleet {
    pub fn parse(text: &str) -> Result<Self, String> {
        let cfg: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        let n = cfg.population as usize;
        let e = &cfg.eclipse;
        if n == 0 || cfg.types.is_empty() || cfg.types.len() > u16::MAX as usize {
            return Err("provide a nonempty population and 1–65535 types".into());
        }
        if !(e.minutes.is_finite() && e.minutes > 0. && e.initial_soc > 0. && e.initial_soc <= 1.)
            || e.battery_factors.is_empty()
            || e.battery_factors.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("invalid eclipse schedule, initial charge or battery multiplier".into());
        }
        let mut names = std::collections::HashSet::new();
        for p in &cfg.types {
            if p.name.trim().is_empty() || !names.insert(&p.name) || p.weight == 0 {
                return Err("each type needs a unique name and positive weight".into());
            }
            for (name, s) in [
                ("altitude_km", &p.altitude_km),
                ("link_mbps", &p.link_mbps),
                ("solar_kw", &p.solar_kw),
                ("battery_kwh", &p.battery_kwh),
                ("cooling_kw", &p.cooling_kw),
                ("bus_kw", &p.bus_kw),
                ("payload_kw", &p.payload_kw),
            ] {
                if !s.check(f64::INFINITY) {
                    return Err(format!("invalid {}.{name}", p.name));
                }
            }
            if !p.reserve_fraction.check(e.initial_soc) {
                return Err(format!(
                    "{} reserve must lie above zero and below initial charge",
                    p.name
                ));
            }
        }
        // Hamilton apportionment, configuration order breaks ties.
        let sum: u64 = cfg.types.iter().map(|p| p.weight as u64).sum();
        let mut slots = Vec::new();
        slots.try_reserve_exact(n).map_err(|e| e.to_string())?;
        let mut remainders = vec![];
        for (i, p) in cfg.types.iter().enumerate() {
            let quota = p.weight as u64 * n as u64;
            slots.extend(std::iter::repeat_n(i as u16, (quota / sum) as usize));
            remainders.push((std::cmp::Reverse(quota % sum), i as u16));
        }
        remainders.sort_unstable();
        for (_, i) in remainders.into_iter().take(n - slots.len()) {
            slots.push(i)
        }
        let mut rng = Stream(cfg.seed);
        for i in (1..n).rev() {
            let j = ((rng.next() as u128 * (i + 1) as u128) >> 64) as usize;
            slots.swap(i, j);
        }
        Ok(Self { cfg, slots })
    }

    pub fn count(&self) -> u32 {
        self.cfg.population
    }
    pub fn eclipse(&self) -> &Eclipse {
        &self.cfg.eclipse
    }
    pub fn sample(&self, id: u32) -> Result<Satellite<'_>, String> {
        let slot = self
            .slots
            .get(id as usize)
            .ok_or("ID outside parent population")?;
        let p = &self.cfg.types[*slot as usize];
        let field = |tag: u64| Stream(Stream(self.cfg.seed ^ ((id as u64) << 16 | tag)).next());
        Ok(Satellite {
            id,
            kind: &p.name,
            altitude_km: p.altitude_km.draw(field(1))?,
            link_mbps: p.link_mbps.draw(field(2))?,
            solar_kw: p.solar_kw.draw(field(3))?,
            battery_kwh: p.battery_kwh.draw(field(4))?,
            cooling_kw: p.cooling_kw.draw(field(5))?,
            bus_kw: p.bus_kw.draw(field(6))?,
            payload_kw: p.payload_kw.draw(field(7))?,
            reserve_fraction: p.reserve_fraction.draw(field(8))?,
        })
    }
}

impl Satellite<'_> {
    /// Idealized constant full load in darkness. No charging, losses or variation in load.
    pub fn minutes_to_reserve(&self, initial_soc: f64, battery_factor: f64) -> f64 {
        60. * self.battery_kwh * battery_factor * (initial_soc - self.reserve_fraction)
            / (self.bus_kw + self.payload_kw)
    }
}
