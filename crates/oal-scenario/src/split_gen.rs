//! The `split` generator: one randomized network-split episode as a five-block manifest.
//!
//! The episode follows `docs/network-split.md`. Three compute nodes with the role labels D, E
//! and F form the island. Labels are names only: which node holds the inputs, which is the
//! bottleneck, which bridges the other two and which regains the first ground contact are drawn
//! independently, and the order in which links are listed (and so every node's peer aliases) is
//! drawn too. A policy cannot win by assuming that E holds the work or the return.
//!
//! ```text
//! far side   G ⇄ R ⇄ A ⇄ B ⇄ C   ×   island (D, E, F; line through the bridge, or a triangle)
//! return     one island node regains a window to G (direct) or to the relay R (relay mode)
//! ```
//!
//! The cut runs from 0 to `outage_s`. Every island job is released at 0 (except the stale
//! peers' own load) and is due at the end of the first return window, inclusive. The far side
//! keeps working and, in relay mode, competes for the relay's gateway link after reconnection.
//!
//! Every value below is a parameter in [`PARAMS`] with a default; a family overrides any of
//! them with a fixed value or a distribution. All numbers are synthetic.
//!
//! The scenario is named `family/regime/seed`, so the parent seed and family travel with every
//! manifest and engine run built from it.

use crate::families::{exogenous_digests, manifest_from_text, Draws, ExoDigests, Family, Rejected};
use crate::{Loaded, Manifest};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::OnceLock;
use toml::Value;

/// Generator parameters and their defaults, as TOML value text. The defaults reproduce the
/// shape of the 24-job fixture with rotated roles.
pub const PARAMS: &[(&str, &str)] = &[
    // Cut and workload.
    ("outage_s", "600"),
    ("load_ppm", "{ min = 700000, max = 1300000 }"),
    ("jobs_min", "6"),
    ("jobs_max", "120"),
    ("service_s", "60"),
    ("bottleneck_ppm", "{ min = 1300000, max = 2000000 }"),
    ("hardware", "\"fixed\""),
    ("placement", "\"concentrated\""),
    ("spread_holder", "{ choice = [\"D\", \"E\", \"F\"] }"),
    // Role rotation.
    ("holder_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("bridge_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("returner_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("bottleneck_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("triangle", "false"),
    ("broken_link", "false"),
    ("broken_index", "{ min = 0, max = 2 }"),
    ("link_order", "{ min = 0, max = 1000000 }"),
    ("second_return", "false"),
    ("second_return_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("second_return_lag_s", "{ min = 5, max = 20 }"),
    // Sizes and links.
    ("result_bytes", "1000000"),
    ("input_ratio", "5"),
    ("island_rate_out", "1000000"),
    ("island_rate_back", "1000000"),
    // Return.
    ("return_rate_milli", "1000"),
    ("return_capacity_ppm", "{ min = 800000, max = 1500000 }"),
    ("cut", "\"cut\""),
    ("relay", "\"direct\""),
    ("gateway_rate_milli", "4000"),
    ("relay_queue_results", "256"),
    ("cut_node", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("bypass_rate", "1000000"),
    ("post_s", "120"),
    // Far side.
    ("far_holders", "\"A\""),
    ("far_jobs", "6"),
    ("far_result_ratio", "1"),
    ("far_release", "\"start\""),
    // Surprise derating, drawn after placement.
    ("derate", "false"),
    ("derate_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("derate_at_ppm", "{ min = 50000, max = 500000 }"),
    ("derate_ppm", "{ min = 300000, max = 700000 }"),
    // Stale advertisements: every advert of the stale role is delayed by the age, and each
    // island neighbour holds its advert sampled at minus the age at the epoch.
    ("stale_age_s", "0"),
    ("stale_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("stale_load_jobs", "{ min = 0, max = 4 }"),
    ("stale_load_at_ppm", "{ min = 50000, max = 400000 }"),
    ("fresh_load_jobs", "{ min = 1, max = 3 }"),
    // Lost receipts and delayed status.
    ("receipt_loss_ppm", "0"),
    ("status_delay_s", "0"),
    ("status_delay_ppm", "0"),
    // A node that leaves and rejoins the island.
    ("rejoin", "false"),
    ("rejoin_role", "{ choice = [\"D\", \"E\", \"F\"] }"),
    ("leave_at_ppm", "{ min = 0, max = 300000 }"),
    ("back_at_ppm", "{ min = 400000, max = 800000 }"),
    // Resource treatments.
    ("power", "\"unconstrained\""),
    ("thermal", "\"unconstrained\""),
    ("radio_mw", "0"),
    // ----- Experiment A of protocol OAL-CPU-01 (docs/preregistration.md, section 2) -----
    // Every default below leaves an existing family's manifest unchanged.
    // Per island role, an independent multiplier on its service time, in ppm.
    ("service_jitter_ppm", "1000000"),
    // Derating time in whole seconds from the start of the cut; negative uses derate_at_ppm.
    ("derate_at_s", "-1"),
    // A private fault takes one usable island link down for the middle third of the cut and
    // restores it. `interrupt_from` picks which endpoint's terminal fails (0 or 1).
    ("interrupt", "false"),
    ("interrupt_index", "{ min = 0, max = 1000000 }"),
    ("interrupt_from", "{ min = 0, max = 1 }"),
    // Delay every island node's adverts by `stale_age_s`, not only the stale role's.
    ("stale_all", "false"),
    // A return window of fixed length; the return rate is sized to carry the capacity.
    // Zero sizes the window from `return_rate_milli` instead.
    ("return_window_s", "0"),
    // Relay mode only: connected-side traffic takes this share of the gross return capacity,
    // and `return_capacity_ppm` then sizes the net capacity left for the island.
    ("competing_ppm", "0"),
    // Relay mode only: the returner-relay link is up from the start and the relay's gateway
    // to ground is what the cut closes, so the island can stage results in the relay's
    // finite store during the cut (a forecast can only describe a direct ground contact).
    ("relay_staging", "false"),
    // The test-only combined configuration: `off`, `on`, or `quarter` (exactly one parent
    // in every aligned block of four seeds, chosen by an independent keyed draw).
    ("combined", "\"off\""),
    // `none`, or `eclipse_cut`: the island is eclipsed for the cut, starts `soc_margin_ppm`
    // of the nominal cut drain above the payload reserve and `temp_headroom_mk` below the hot
    // limit, with sampled cooling scaled by `cooling_ppm`.
    ("energy", "\"none\""),
    ("soc_margin_ppm", "1000000"),
    ("temp_headroom_mk", "36850"),
    ("cooling_ppm", "1000000"),
    // Per island role, when its eclipse ends, in ppm of the cut (`eclipse_cut` only).
    ("eclipse_end_ppm", "1000000"),
    // Simulated decision latency charged to every choice, ms (the manifest's policy delay).
    ("decision_delay_ms", "0"),
    // Forecast sensitivity (exploratory). The relevant forecast is the direct returner's
    // ground contact, or with relay staging the relay's gateway. `forecast_shift_ppm` moves its
    // opening and closing together by that share of the cut length, keeping its duration and
    // rate (not under `cut = "uncut"`, whose return is open from the epoch); `forecast_omit`
    // leaves it out, and with it every ground ETA derived from it.
    // Realized links, deadlines and the other forecasts are unchanged. Both default off.
    ("forecast_shift_ppm", "0"),
    ("forecast_omit", "false"),
    // ----- Experiment F of protocol OAL-CPU-01: the held-out hardware family -----
    // Every default below leaves an existing family's manifest and draws unchanged.
    // The parent fleet file `experiments/fleet/<fleet>.toml` the fleet hardware is drawn from.
    ("fleet", "\"mixed\""),
    // Inclusive range of the island asset draw (`hardware = "fleet"` or `"fleet_stretched"`).
    ("island_asset_min", "0"),
    ("island_asset_max", "999"),
    // Added to the far-side asset IDs 0, 7 and 113.
    ("far_asset_offset", "0"),
];

/// The mixed fleet's compute reserve fraction, nominal full-load draw (bus plus reference
/// payload, kW) and mean battery (kWh): the scale of `soc_margin_ppm`. Synthetic.
const NOMINAL_RESERVE: f64 = 0.2;
const NOMINAL_DRAW_KW: f64 = 135.0;
const NOMINAL_BATTERY_KWH: f64 = 99.0;
/// The compute hot limit, K.
const HOT_K: f64 = 330.0;

/// The default parameter distributions.
pub fn defaults() -> BTreeMap<String, crate::families::Dist> {
    static D: OnceLock<BTreeMap<String, crate::families::Dist>> = OnceLock::new();
    D.get_or_init(|| {
        let mut text = String::new();
        for (k, v) in PARAMS {
            writeln!(text, "{k} = {v}").expect("string write");
        }
        let t: toml::Table = toml::from_str(&text).expect("defaults parse");
        let f = Family::parse(&format!(
            "[family]\nversion = 1\nname = \"defaults\"\n[base]\n{text}\n[[regimes]]\nlabel = \"d\"\nprobability = 1.0\n"
        ))
        .expect("defaults are a valid family");
        debug_assert_eq!(t.len(), f.base.len());
        f.base
    })
    .clone()
}

const ISLAND: [&str; 3] = ["D", "E", "F"];
/// Island assets for `hardware = "fixed"`: the fixture's D, E and F.
const FIXED_ISLAND: [u32; 3] = [999, 42, 1];
/// Far-side assets A, B and C, as in the fixture.
const FAR: [(&str, u32); 3] = [("A", 0), ("B", 7), ("C", 113)];
const RELAY_ASSET: u32 = 0xF000_0001;
const GROUND_ASSET: u32 = 0xF000_0000;
/// Advert injections per delayed sender and neighbour.
pub const ADVERT_INJECTIONS: u32 = 320;
/// Reference payload draw for fleet-derived service rates, kW.
const REFERENCE_PAYLOAD_KW: f64 = 125.0;

/// Which island node plays which part in an episode.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RoleMap {
    /// Island roles that hold inputs at release, ascending.
    pub holders: Vec<String>,
    pub bridge: String,
    pub returner: String,
    pub bottleneck: String,
    pub second_returner: Option<String>,
    pub derated: Option<String>,
    pub stale: Option<String>,
    pub rejoining: Option<String>,
    /// Island links with no windows, as `X-Y`.
    pub broken: Vec<String>,
    /// The island link interrupted for the middle third of the cut, as `X>Y` where X is the
    /// endpoint whose terminal fails.
    pub interrupted: Option<String>,
    /// Whether the test-only combined configuration applies.
    pub combined: bool,
    /// Parent asset ID of each island role.
    pub assets: BTreeMap<String, u32>,
}

/// One generated episode.
#[derive(Clone, Debug)]
pub struct Episode {
    pub family: String,
    pub regime: String,
    pub seed: u64,
    pub manifest: Manifest,
    pub loaded: Loaded,
    pub exo: ExoDigests,
    pub roles: RoleMap,
    /// `cut`, `uncut`, `bypass` or `impossible`.
    pub cut: String,
    pub outage_s: i64,
    pub jobs: usize,
    /// Every parameter value the generator read.
    pub draws: serde_json::Value,
    pub success_floor_ppm: u32,
}

impl Episode {
    /// The manifest with every role decided by one policy, given by name or spec.
    pub fn manifest_for(&self, policy: &str) -> Manifest {
        let mut m = self.manifest.clone();
        m.blocks
            .get_mut("policy")
            .and_then(Value::as_table_mut)
            .expect("policy block")
            .insert("default".into(), Value::String(policy.into()));
        m
    }
}

fn fleet(name: &str) -> Result<&'static fleet_sample::Fleet, String> {
    static F: OnceLock<std::sync::Mutex<BTreeMap<String, &'static fleet_sample::Fleet>>> =
        OnceLock::new();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("fleet `{name}` is not a plain file stem"));
    }
    let mut cache = F
        .get_or_init(Default::default)
        .lock()
        .expect("fleet cache lock");
    if let Some(f) = cache.get(name) {
        return Ok(f);
    }
    let path = crate::scenarios_dir().join(format!("../experiments/fleet/{name}.toml"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let f: &'static fleet_sample::Fleet = Box::leak(Box::new(fleet_sample::Fleet::parse(&text)?));
    cache.insert(name.to_string(), f);
    Ok(f)
}

fn other_role(avoid: &[&str]) -> String {
    ISLAND
        .iter()
        .find(|r| !avoid.contains(r))
        .expect("three roles")
        .to_string()
}

/// Seconds with millisecond precision as TOML.
fn secs_ms(ms: i64) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

/// `a / b` rounded up, for `a >= 0` and `b > 0`.
fn ceil_div_i128(a: i128, b: i128) -> i128 {
    (a + b - 1) / b
}

fn ppm_of(x: i64, ppm: i64) -> i64 {
    (x as i128 * ppm as i128 / 1_000_000) as i64
}

struct LinkOut {
    a: String,
    b: String,
    rate: u64,
    rate_ba: u64,
    windows: Vec<(i64, i64)>,
}

/// Builds one episode. Returns `Rejected` with a reason when the drawn parameters cannot make
/// a valid trial.
pub fn generate(fam: &Family, regime: &str, mut d: Draws) -> Result<Episode, Rejected> {
    let reject = |reason: String| Rejected { reason };
    let seed = d.seed();

    // ----- roles -------------------------------------------------------------------------
    let holder = d.str("holder_role");
    let bridge = d.str("bridge_role");
    let mut returner = d.str("returner_role");
    let bottleneck = d.str("bottleneck_role");
    for r in [&holder, &bridge, &returner, &bottleneck] {
        if !ISLAND.contains(&r.as_str()) {
            return Err(reject(format!("`{r}` is not an island role")));
        }
    }
    let cut = d.str("cut");
    if !["cut", "uncut", "bypass", "impossible"].contains(&cut.as_str()) {
        return Err(reject(format!("cut mode `{cut}` is unknown")));
    }
    let relay = d.str("relay");
    if !["direct", "relay"].contains(&relay.as_str()) {
        return Err(reject(format!("relay mode `{relay}` is unknown")));
    }
    let outage_s = d.int("outage_s");
    if outage_s <= 0 {
        return Err(reject("outage_s must be positive".into()));
    }
    let outage_ms = outage_s * 1000;
    // The test-only combined configuration (D-side return, broken E-F link, mixed-size
    // release batches) overrides the drawn returner, topology and releases.
    let combined = match d.str("combined").as_str() {
        "off" => false,
        "on" => true,
        "quarter" => {
            crate::families::uniform(seed / 4, "combined_slot", 0, 0, 3) as u64 == seed % 4
        }
        x => return Err(reject(format!("combined `{x}` is not off, on or quarter"))),
    };
    if combined {
        returner = "D".into();
    }

    // ----- hardware and service rates ---------------------------------------------------
    let hardware = d.str("hardware");
    let service_ms = d.int("service_s") * 1000;
    if service_ms <= 0 {
        return Err(reject("service_s must be positive".into()));
    }
    let mut assets: BTreeMap<String, u32> = BTreeMap::new();
    let mut svc: BTreeMap<String, i64> = BTreeMap::new();
    let fleet_name = d.str("fleet");
    let far_offset = d.int("far_asset_offset");
    let far: Vec<(&str, u32)> = FAR
        .iter()
        .map(|(r, a)| u32::try_from(i64::from(*a) + far_offset).map(|a| (*r, a)))
        .collect::<Result<_, _>>()
        .map_err(|_| reject("far_asset_offset moves a far asset out of range".into()))?;
    match hardware.as_str() {
        "fixed" => {
            for (r, a) in ISLAND.iter().zip(FIXED_ISLAND) {
                assets.insert(r.to_string(), a);
                svc.insert(r.to_string(), service_ms);
            }
        }
        "fleet" | "fleet_stretched" => {
            let f = fleet(&fleet_name).map_err(reject)?;
            let (lo, hi) = (d.int("island_asset_min"), d.int("island_asset_max"));
            if lo < 0 || hi < lo || hi >= i64::from(f.count()) {
                return Err(reject(format!(
                    "island assets {lo}-{hi} are not inside the fleet's 0-{}",
                    f.count() - 1
                )));
            }
            let taken: Vec<u32> = far.iter().map(|(_, a)| *a).collect();
            for (k, r) in ISLAND.iter().enumerate() {
                let mut tries = 0u64;
                let (id, payload) = loop {
                    let id = crate::families::uniform(
                        seed,
                        "island_asset",
                        k as u64 + 3 * tries,
                        lo,
                        hi,
                    ) as u32;
                    tries += 1;
                    if tries > 10_000 {
                        return Err(reject("no compute asset found in the parent fleet".into()));
                    }
                    if taken.contains(&id) || assets.values().any(|a| *a == id) {
                        continue;
                    }
                    let Ok(s) = f.sample(id) else { continue };
                    if s.kind == "compute" {
                        break (id, s.payload_kw);
                    }
                };
                // A node with more payload power serves proportionally faster. The stretched
                // variant multiplies the spread by five, a synthetic stress on heterogeneity.
                let factor = if hardware == "fleet" {
                    REFERENCE_PAYLOAD_KW / payload
                } else {
                    1.0 + 5.0 * (REFERENCE_PAYLOAD_KW - payload) / REFERENCE_PAYLOAD_KW
                };
                assets.insert(r.to_string(), id);
                svc.insert(r.to_string(), (service_ms as f64 * factor).round() as i64);
            }
        }
        x => {
            return Err(reject(format!(
                "hardware `{x}` is not fixed, fleet or fleet_stretched"
            )))
        }
    }
    for (k, r) in ISLAND.iter().enumerate() {
        let j = d.int_at("service_jitter_ppm", k as u64);
        if j <= 0 {
            return Err(reject("service_jitter_ppm must be positive".into()));
        }
        let s = svc.get_mut(*r).expect("island role");
        *s = ppm_of(*s, j).max(1);
    }
    let bmult = d.int("bottleneck_ppm");
    if bmult <= 0 {
        return Err(reject("bottleneck_ppm must be positive".into()));
    }
    let b = svc.get_mut(&bottleneck).expect("island role");
    *b = ppm_of(*b, bmult).max(1);

    // ----- workload ----------------------------------------------------------------------
    let cap_milli: i64 = ISLAND.iter().map(|r| outage_ms * 1000 / svc[*r]).sum();
    let load = d.int("load_ppm");
    let (jmin, jmax) = (d.int("jobs_min"), d.int("jobs_max"));
    let n = ((cap_milli as i128 * load as i128 / 1_000_000_000) as i64).clamp(jmin, jmax);
    if n <= 0 {
        return Err(reject("the drawn workload is empty".into()));
    }
    let placement = d.str("placement");
    let mut job_holder: Vec<String> = Vec::new();
    for j in 0..n as u64 {
        let h = match placement.as_str() {
            "concentrated" => holder.clone(),
            "spread" => d.str_at("spread_holder", j),
            "pair" => {
                if j % 2 == 0 {
                    holder.clone()
                } else {
                    other_role(&[&holder, &bottleneck])
                }
            }
            x => return Err(reject(format!("placement `{x}` is unknown"))),
        };
        if !ISLAND.contains(&h.as_str()) {
            return Err(reject(format!("`{h}` is not an island role")));
        }
        job_holder.push(h);
    }

    // ----- sizes and the return window ---------------------------------------------------
    let result_bytes = d.int("result_bytes");
    let input_ratio = d.int("input_ratio");
    if result_bytes <= 0 || input_ratio <= 0 {
        return Err(reject(
            "result_bytes and input_ratio must be positive".into(),
        ));
    }
    let input_bytes = result_bytes * input_ratio;
    let rate_milli = d.int("return_rate_milli");
    let cap_ppm = d.int("return_capacity_ppm");
    if rate_milli <= 0 || cap_ppm < 0 {
        return Err(reject("the return rate must be positive".into()));
    }
    let results = (ceil_div_i128(n as i128 * cap_ppm as i128, 1_000_000) as i64).max(1);
    // With competing traffic the capacity above is net; the window carries the gross.
    let competing = d.int("competing_ppm").clamp(0, 999_999);
    if competing > 0 && relay != "relay" {
        return Err(reject(
            "competing_ppm needs relay mode: the traffic competes at the gateway".into(),
        ));
    }
    let gross = if competing > 0 {
        ceil_div_i128(results as i128 * 1_000_000, 1_000_000 - competing as i128) as i64
    } else {
        results
    };
    let fixed_window = d.int("return_window_s");
    let (window_s, mut return_rate) = if fixed_window > 0 {
        (
            fixed_window,
            ceil_div_i128(gross as i128 * result_bytes as i128, fixed_window as i128) as i64,
        )
    } else {
        (
            (ceil_div_i128(gross as i128 * 1000, rate_milli as i128) as i64).max(1),
            (result_bytes as i128 * rate_milli as i128 / 1000) as i64,
        )
    };
    let gross_rate = return_rate;
    let staging = relay == "relay" && d.flag("relay_staging");
    if cut == "impossible" {
        // The window exists but cannot carry one complete result.
        return_rate = result_bytes / (window_s + 1);
    }
    if return_rate <= 0 {
        return Err(reject("the return link has no capacity".into()));
    }
    let cut_end = outage_s;
    let deadline = cut_end + window_s;
    let post = d.int("post_s").max(0);
    let second = d.flag("second_return");
    let lag = if second {
        d.int("second_return_lag_s").max(0)
    } else {
        0
    };
    let horizon = deadline + lag + post;
    let open = if cut == "uncut" { 0 } else { cut_end };

    // ----- island topology ---------------------------------------------------------------
    let others: Vec<&str> = ISLAND.iter().copied().filter(|r| *r != bridge).collect();
    let mut pairs: Vec<(String, String)> = vec![
        (bridge.clone(), others[0].to_string()),
        (bridge.clone(), others[1].to_string()),
    ];
    if d.flag("triangle") || combined {
        pairs.push((others[0].to_string(), others[1].to_string()));
    }
    let broken = if combined {
        pairs
            .iter()
            .position(|(a, b)| (a == "E" && b == "F") || (a == "F" && b == "E"))
    } else if d.flag("broken_link") {
        Some(d.int("broken_index").rem_euclid(pairs.len() as i64) as usize)
    } else {
        None
    };
    let rejoin = d.flag("rejoin");
    let (rejoiner, leave_s, back_s) = if rejoin {
        let z = d.str("rejoin_role");
        let leave = ppm_of(outage_s, d.int("leave_at_ppm"));
        let back = ppm_of(outage_s, d.int("back_at_ppm"));
        if back <= leave {
            return Err(reject(format!(
                "rejoin at {back} s is not after leaving at {leave} s"
            )));
        }
        (Some(z), leave, back)
    } else {
        (None, 0, 0)
    };
    let interrupted = if d.flag("interrupt") {
        let usable: Vec<usize> = (0..pairs.len()).filter(|i| broken != Some(*i)).collect();
        if usable.is_empty() {
            None
        } else {
            let i = usable[d.int("interrupt_index").rem_euclid(usable.len() as i64) as usize];
            let (a, b) = &pairs[i];
            Some(if d.int("interrupt_from").rem_euclid(2) == 0 {
                (a.clone(), b.clone())
            } else {
                (b.clone(), a.clone())
            })
        }
    } else {
        None
    };
    let mut links: Vec<LinkOut> = Vec::new();
    let mut broken_names = Vec::new();
    for (i, (a, b)) in pairs.iter().enumerate() {
        let out = d.int_at("island_rate_out", i as u64);
        let back = d.int_at("island_rate_back", i as u64);
        if out <= 0 || back <= 0 {
            return Err(reject("island link rates must be positive".into()));
        }
        let windows = if broken == Some(i) {
            broken_names.push(format!("{a}-{b}"));
            vec![]
        } else if rejoiner.as_deref().is_some_and(|z| z == a || z == b) {
            let mut w = Vec::new();
            if leave_s > 0 {
                w.push((0, leave_s));
            }
            w.push((back_s, horizon));
            w
        } else {
            vec![(0, horizon)]
        };
        links.push(LinkOut {
            a: a.clone(),
            b: b.clone(),
            rate: out as u64,
            rate_ba: back as u64,
            windows,
        });
    }

    // ----- return path -------------------------------------------------------------------
    let mut forecasts: Vec<(String, i64, i64, i64)> = Vec::new();
    let mut gateway_rate =
        (result_bytes as i128 * d.int("gateway_rate_milli") as i128 / 1000) as i64;
    if competing > 0 {
        // The gateway's gross capacity over the window equals the island link's.
        gateway_rate = return_rate;
    }
    if gateway_rate <= 0 {
        return Err(reject("the gateway rate must be positive".into()));
    }
    let relay_storage = d.int("relay_queue_results").max(1) as u64 * result_bytes as u64;
    // A provisioned forecast states the nominal rate of the planned contact. Under the
    // impossible control only the realized link is starved: the forecast keeps the ample rate,
    // so it reveals nothing about the return that the cut itself does not.
    let forecast_rate = if cut == "impossible" {
        gross_rate
    } else {
        return_rate
    };
    if relay == "direct" {
        links.push(LinkOut {
            a: returner.clone(),
            b: "G".into(),
            rate: return_rate as u64,
            rate_ba: return_rate as u64,
            windows: vec![(open, cut_end + window_s)],
        });
        forecasts.push((returner.clone(), open, cut_end + window_s, forecast_rate));
    } else {
        // The returner reaches ground only through the relay, and learns the route when the
        // relay's advert arrives after the link comes up.
        let (rate, from) = if staging {
            (gross_rate, 0)
        } else {
            (return_rate, open)
        };
        links.push(LinkOut {
            a: returner.clone(),
            b: "R".into(),
            rate: rate as u64,
            rate_ba: rate as u64,
            windows: vec![(from, cut_end + window_s)],
        });
    }
    let second_returner = if second {
        let mut r2 = d.str("second_return_role");
        if r2 == returner {
            r2 = other_role(&[&returner]);
        }
        let s = if cut == "uncut" { 0 } else { cut_end + lag };
        links.push(LinkOut {
            a: r2.clone(),
            b: "G".into(),
            rate: return_rate as u64,
            rate_ba: return_rate as u64,
            windows: vec![(s, cut_end + lag + window_s)],
        });
        forecasts.push((r2.clone(), s, cut_end + lag + window_s, forecast_rate));
        Some(r2)
    } else {
        None
    };
    // The cut link: closed, except as a working bypass.
    let cut_node = d.str("cut_node");
    let bypass_rate = d.int("bypass_rate").max(1);
    links.push(LinkOut {
        a: "C".into(),
        b: cut_node.clone(),
        rate: bypass_rate as u64,
        rate_ba: bypass_rate as u64,
        windows: if cut == "bypass" {
            vec![(0, horizon)]
        } else {
            vec![]
        },
    });
    // Every link touching the island is listed in a drawn order, so peer aliases rotate.
    let order_seed = d.int("link_order") as u64;
    for i in (1..links.len()).rev() {
        let j = crate::families::uniform(order_seed, "link_order", i as u64, 0, i as i64) as usize;
        links.swap(i, j);
    }
    // Far side.
    for (a, b, rate) in [
        ("A", "B", 1_000_000i64),
        ("B", "C", 1_000_000),
        ("A", "R", 1_000_000),
        ("R", "G", gateway_rate),
    ] {
        // With relay staging the cut closes the relay's gateway instead.
        let from = if staging && b == "G" { open } else { 0 };
        links.push(LinkOut {
            a: a.into(),
            b: b.into(),
            rate: rate as u64,
            rate_ba: rate as u64,
            windows: vec![(from, horizon)],
        });
    }
    // With competing traffic the gateway carries the gross return capacity; its forecast
    // states the ample rate under the impossible control too.
    let gateway_forecast_rate = if competing > 0 {
        forecast_rate
    } else {
        gateway_rate
    };
    forecasts.push((
        "R".into(),
        if staging { open } else { 0 },
        horizon,
        gateway_forecast_rate,
    ));
    let shift_ppm = d.int("forecast_shift_ppm");
    if shift_ppm != 0 || d.flag("forecast_omit") {
        let target = if relay == "direct" {
            returner.clone()
        } else if staging {
            "R".to_string()
        } else {
            return Err(reject(
                "a forecast shift or omission needs a direct return or relay staging: the \
                 relay's gateway forecast is otherwise not the return plan"
                    .into(),
            ));
        };
        let i = forecasts
            .iter()
            .position(|f| f.0 == target)
            .expect("the return forecast exists");
        if d.flag("forecast_omit") {
            forecasts.remove(i);
        } else if cut != "uncut" {
            // An uncut return is open from the epoch: there is no reconnection to mistime,
            // and an earlier opening would precede the forecast's issue.
            let dt = ppm_of(outage_s, shift_ppm);
            forecasts[i].1 += dt;
            forecasts[i].2 += dt;
        }
    }

    // ----- jobs --------------------------------------------------------------------------
    struct JobOut {
        holder: String,
        id: u64,
        release: i64,
        deadline: i64,
        input: i64,
        result: i64,
    }
    let mut jobs: Vec<JobOut> = job_holder
        .iter()
        .enumerate()
        .map(|(j, h)| JobOut {
            holder: h.clone(),
            id: 1 + j as u64,
            // Mixed-size batches at the start, a third and two thirds of the cut.
            release: if combined {
                crate::families::uniform(seed, "release_batch", j as u64, 0, 2) * outage_s / 3
            } else {
                0
            },
            deadline,
            input: input_bytes,
            result: result_bytes,
        })
        .collect();
    let stale_age = d.int("stale_age_s").max(0);
    let mut stale_role = None;
    if stale_age > 0 {
        let mut s = d.str("stale_role");
        if s == holder {
            s = other_role(&[&holder]);
        }
        let f = other_role(&[&holder, &s]);
        let k = d.int("stale_load_jobs").max(0);
        let at = ppm_of(outage_s, d.int("stale_load_at_ppm"));
        let fresh = d.int("fresh_load_jobs").max(0);
        let mut next = 1 + jobs.len() as u64;
        for (who, count, release) in [(&s, k, at), (&f, fresh, 0)] {
            for _ in 0..count {
                jobs.push(JobOut {
                    holder: who.clone(),
                    id: next,
                    release,
                    deadline,
                    input: input_bytes,
                    result: result_bytes,
                });
                next += 1;
            }
        }
        stale_role = Some(s);
    }
    let far_jobs = d.int("far_jobs").max(0);
    let far_holders: Vec<&str> = match d.str("far_holders").as_str() {
        "A" => vec!["A"],
        "all" => vec!["A", "B", "C"],
        x => return Err(reject(format!("far_holders `{x}` is not A or all"))),
    };
    let far_release = match d.str("far_release").as_str() {
        "start" => 0,
        // Ready to return when the island reconnects.
        "return" => (cut_end - service_ms / 1000).max(0),
        x => return Err(reject(format!("far_release `{x}` is not start or return"))),
    };
    let mut far_result = result_bytes * d.int("far_result_ratio").max(1);
    if competing > 0 {
        let count = far_holders.len() as i128 * far_jobs as i128;
        if count == 0 {
            return Err(reject("competing_ppm needs far-side jobs".into()));
        }
        let bytes = ceil_div_i128(
            competing as i128 * gross as i128 * result_bytes as i128,
            1_000_000,
        );
        far_result = ceil_div_i128(bytes, count).max(1) as i64;
    }
    let mut far_id = 10_001u64;
    for h in &far_holders {
        for _ in 0..far_jobs {
            jobs.push(JobOut {
                holder: h.to_string(),
                id: far_id,
                release: far_release,
                deadline: horizon,
                input: input_bytes,
                result: far_result,
            });
            far_id += 1;
        }
    }

    // ----- private faults and injections -------------------------------------------------
    let mut faults = String::new();
    let derated = if d.flag("derate") {
        let r = d.str("derate_role");
        let at_s = d.int("derate_at_s");
        let at = if at_s >= 0 {
            at_s
        } else {
            ppm_of(outage_s, d.int("derate_at_ppm"))
        };
        let ppm = d.int("derate_ppm").clamp(0, 1_000_000);
        writeln!(
            faults,
            "[[scenario.private.faults]]\nat_s = {at}\nnode = \"{r}\"\nthrottle_ppm = {ppm}\n"
        )
        .expect("write");
        Some(r)
    } else {
        None
    };
    if let Some((x, y)) = &interrupted {
        let (down, up) = (outage_s / 3, 2 * outage_s / 3);
        for (at, on) in [(down, false), (up, true)] {
            writeln!(
                faults,
                "[[scenario.private.faults]]\nat_s = {at}\nnode = \"{x}\"\nlink_peer = \"{y}\"\nlink_enabled = {on}\n"
            )
            .expect("write");
        }
    }
    let mut inj = String::new();
    let neighbours = |r: &str| -> Vec<String> {
        links
            .iter()
            .filter(|l| !l.windows.is_empty())
            .filter_map(|l| {
                if l.a == r {
                    Some(l.b.clone())
                } else if l.b == r {
                    Some(l.a.clone())
                } else {
                    None
                }
            })
            .filter(|x| ISLAND.contains(&x.as_str()))
            .collect()
    };
    let stale_senders: Vec<String> = match &stale_role {
        Some(_) if d.flag("stale_all") => ISLAND.iter().map(|r| r.to_string()).collect(),
        Some(s) => vec![s.clone()],
        None => Vec::new(),
    };
    // Every neighbour of a stale sender already holds that sender's advert at the epoch,
    // sampled `stale_age` before it, over a link up at the epoch. The peer is on every menu
    // from the start and only the advert's age differs between ages; every later advert from
    // the sender is still delayed by the age.
    let up_at_epoch = |x: &str, y: &str| {
        links.iter().any(|l| {
            ((l.a == x && l.b == y) || (l.a == y && l.b == x))
                && l.windows.first().is_some_and(|(s, e)| *s <= 0 && *e > 0)
        })
    };
    let mut epoch_adverts: Vec<(String, String)> = Vec::new();
    for s in &stale_senders {
        for nb in neighbours(s) {
            if up_at_epoch(s, &nb) {
                epoch_adverts.push((s.clone(), nb.clone()));
            }
            for nth in 0..ADVERT_INJECTIONS {
                writeln!(
                    inj,
                    "[[scenario.private.injections]]\nsender = \"{s}\"\nto = \"{nb}\"\nkind = \"advert\"\nnth = {nth}\neffect = \"delay\"\ndelay_s = {stale_age}\n"
                )
                .expect("write");
            }
        }
    }
    let loss = d.int("receipt_loss_ppm").clamp(0, 1_000_000);
    let status_delay = d.int("status_delay_s").max(0);
    let status_ppm = d.int("status_delay_ppm").clamp(0, 1_000_000);
    if loss > 0 || (status_delay > 0 && status_ppm > 0) {
        for j in jobs.iter().filter(|j| ISLAND.contains(&j.holder.as_str())) {
            for w in neighbours(&j.holder) {
                // Receipt loss hits input receipts only, keyed by worker, holder, job, custody
                // kind and occurrence: every input receipt for the job draws its own coin,
                // whatever attempt ordinal the policy's choices gave it, and a result-custody
                // receipt (which a run-local policy also sends) never matches.
                if loss > 0 {
                    writeln!(
                        inj,
                        "[[scenario.private.injections]]\nsender = \"{w}\"\nto = \"{h}\"\nkind = \"receipt\"\njob = {id}\ncustody = \"input\"\neffect = \"drop\"\nprobability_ppm = {loss}\n",
                        h = j.holder,
                        id = j.id
                    )
                    .expect("write");
                }
                for ordinal in 1..=2 {
                    if status_delay > 0 && status_ppm > 0 {
                        writeln!(
                            inj,
                            "[[scenario.private.injections]]\nsender = \"{w}\"\nto = \"{h}\"\nkind = \"reply\"\njob = {id}\nattempt_issuer = \"{h}\"\nattempt_ordinal = {ordinal}\neffect = \"delay\"\ndelay_s = {status_delay}\nprobability_ppm = {status_ppm}\n",
                            h = j.holder,
                            id = j.id
                        )
                        .expect("write");
                    }
                }
            }
        }
    }

    // ----- treatments --------------------------------------------------------------------
    let power = d.str("power");
    let thermal = d.str("thermal");
    let radio_mw = d.int("radio_mw").max(0);
    // The hot limit is hardware: provisioned for every compute role whatever the treatment, so
    // a thermal treatment changes one factor only. (Binding a modelled thermal treatment fills a
    // missing hot limit from the kind table, which would otherwise differ between regimes.)
    let hot_limit = 330_000;
    let energy = match d.str("energy").as_str() {
        "none" => String::new(),
        "eclipse_cut" => {
            let margin = d.int("soc_margin_ppm").max(0) as f64 / 1e6;
            let drain = NOMINAL_DRAW_KW * outage_s as f64 / 3600.0 / NOMINAL_BATTERY_KWH;
            let soc = (NOMINAL_RESERVE + margin * drain).min(1.0);
            let headroom = d.int("temp_headroom_mk").max(0) as f64 / 1000.0;
            let cooling = d.int("cooling_ppm");
            if cooling <= 0 {
                return Err(reject("cooling_ppm must be positive".into()));
            }
            let mut text = format!(
                "[scenario.energy]\ninitial_fraction = {soc:.6}\ncooling_factor = {:.6}\n\n[scenario.energy.kinds.compute]\nhot_k = {HOT_K:.1}\ninitial_k = {:.3}\n",
                cooling as f64 / 1e6,
                HOT_K - headroom
            );
            for (k, r) in ISLAND.iter().enumerate() {
                let end_ms = ppm_of(
                    outage_ms,
                    d.int_at("eclipse_end_ppm", k as u64).clamp(0, 1_000_000),
                );
                if end_ms > 0 {
                    writeln!(
                        text,
                        "\n[[scenario.energy.eclipses]]\nnodes = [\"{r}\"]\nfrom_s = 0.0\nto_s = {}\n",
                        secs_ms(end_ms)
                    )
                    .expect("write");
                }
            }
            text
        }
        x => return Err(reject(format!("energy `{x}` is not none or eclipse_cut"))),
    };

    // ----- manifest text -----------------------------------------------------------------
    let mut t = String::new();
    let w = &mut t;
    writeln!(
        w,
        "[scenario]\nversion = 1\nname = \"{}/{}/{}\"\nhorizon_s = {horizon}\n",
        fam.name, regime, seed
    )
    .expect("write");
    writeln!(
        w,
        "[scenario.treatments]\npower = \"{power}\"\nthermal = \"{thermal}\"\n"
    )
    .expect("write");
    w.push_str(&energy);
    writeln!(
        w,
        "[scenario.protocol]\ncontrol_bytes = 64\nadvert_ttl_s = 600\nadvert_refresh_s = 300\nreceipt_timeout_s = 60\nquery_timeout_s = 60\nlease = 2\nresume = true\nretry_margin_s = 60\n"
    )
    .expect("write");
    for l in &links {
        let wins: Vec<String> = l
            .windows
            .iter()
            .map(|(s, e)| format!("[{s}, {e}]"))
            .collect();
        writeln!(
            w,
            "[[scenario.links]]\na = \"{}\"\nb = \"{}\"\nrate = {}\nrate_ba = {}\ncontrol_airtime_s = 0\nwindows = [{}]\n",
            l.a,
            l.b,
            l.rate,
            l.rate_ba,
            wins.join(", ")
        )
        .expect("write");
    }
    for j in &jobs {
        writeln!(
            w,
            "[[scenario.jobs]]\nholder = \"{}\"\nfirst_id = {}\nrelease_s = {}\ndeadline_s = {}\ninput_bytes = {}\nresult_bytes = {}\n",
            j.holder, j.id, j.release, j.deadline, j.input, j.result
        )
        .expect("write");
    }
    for (node, o, c, rate) in &forecasts {
        writeln!(
            w,
            "[[scenario.forecasts]]\nnode = \"{node}\"\nstation = \"G\"\nopens_s = {o}\ncloses_s = {c}\nrate = {rate}\n"
        )
        .expect("write");
    }
    for (from, to) in &epoch_adverts {
        writeln!(
            w,
            "[[scenario.epoch_adverts]]\nsender = \"{from}\"\nto = \"{to}\"\nsampled_s = -{stale_age}\n"
        )
        .expect("write");
    }
    writeln!(w, "[scenario.private]\n{faults}{inj}").expect("write");
    writeln!(
        w,
        "[scenario.scoring]\ncut_s = [0, {cut_end}]\nisland = [\"D\", \"E\", \"F\"]\n"
    )
    .expect("write");
    writeln!(
        w,
        "[population]\nversion = 1\nfleet = \"../experiments/fleet/{fleet_name}.toml\"\n"
    )
    .expect("write");
    for (r, a) in &far {
        writeln!(
            w,
            "[[population.roles]]\nrole = \"{r}\"\nasset = {a}\nkind = \"compute\"\nseconds_per_job = {}\nbuffer_slots = 1\nhot_limit_mk = {hot_limit}\n",
            secs_ms(service_ms)
        )
        .expect("write");
    }
    for r in ISLAND {
        writeln!(
            w,
            "[[population.roles]]\nrole = \"{r}\"\nasset = {}\nkind = \"compute\"\nseconds_per_job = {}\nbuffer_slots = 1\nradio_mw = {radio_mw}\nhot_limit_mk = {hot_limit}\n",
            assets[r],
            secs_ms(svc[r])
        )
        .expect("write");
    }
    writeln!(
        w,
        "[[population.roles]]\nrole = \"R\"\nasset = {RELAY_ASSET}\nkind = \"relay\"\nstorage_bytes = {relay_storage}\n\n[[population.roles]]\nrole = \"G\"\nasset = {GROUND_ASSET}\nkind = \"ground\"\nterminals = 8\n"
    )
    .expect("write");
    let delay_ms = d.int("decision_delay_ms").max(0);
    let delay = if delay_ms == 0 {
        "0".to_string()
    } else {
        secs_ms(delay_ms)
    };
    writeln!(
        w,
        "[fidelity]\nversion = 1\ncontacts = \"scripted\"\nround_ceiling = 4096\ncycle_check_after = 64\n\n[policy]\nversion = 1\ndefault = \"greedy_pull\"\nfallback = \"defer\"\ndelay_s = {delay}\ncost_mw = 0\n\n[capture]\nversion = 1\nlevel = \"off\"\n"
    )
    .expect("write");

    let manifest = manifest_from_text(&t).map_err(|e| reject(format!("manifest: {e}")))?;
    let loaded = manifest
        .resolve()
        .map_err(|e| reject(format!("resolve: {e}")))?;
    let exo = exogenous_digests(&loaded.scenario);
    let mut holders: Vec<String> = job_holder.clone();
    holders.sort();
    holders.dedup();
    let roles = RoleMap {
        holders,
        bridge,
        returner,
        bottleneck,
        second_returner,
        derated,
        stale: stale_role,
        rejoining: rejoiner,
        broken: broken_names,
        interrupted: interrupted.map(|(x, y)| format!("{x}>{y}")),
        combined,
        assets,
    };
    Ok(Episode {
        family: fam.name.clone(),
        regime: regime.to_string(),
        seed,
        manifest,
        loaded,
        exo,
        roles,
        cut,
        outage_s,
        jobs: n as usize,
        draws: d.to_json(),
        success_floor_ppm: fam.success_floor_ppm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::{Family, Split};

    fn fam(extra: &str) -> Family {
        Family::parse(&format!(
            "[family]\nversion = 1\nname = \"t\"\n[base]\n{extra}\n[[regimes]]\nlabel = \"r\"\nprobability = 1.0\n"
        ))
        .unwrap()
    }

    #[test]
    fn defaults_cover_every_parameter() {
        assert_eq!(defaults().len(), PARAMS.len());
    }

    #[test]
    fn episodes_are_deterministic_and_valid() {
        let f = fam("");
        for s in crate::families::seeds(Split::Dev, 20) {
            let a = f.episode("r", s).unwrap();
            let b = f.episode("r", s).unwrap();
            assert_eq!(a.manifest, b.manifest);
            assert_eq!(a.exo, b.exo);
            assert!(a.jobs >= 6);
            assert_eq!(a.loaded.scenario.scoring.island.len(), 3);
        }
    }

    #[test]
    fn a_fixed_rotation_reproduces_the_fixture_shape() {
        // E holds 24 jobs and returns, D and F at 60 s, E at 95 s, 30 results in the window.
        let f = fam(
            "holder_role = \"E\"\nbridge_role = \"E\"\nreturner_role = \"E\"\nbottleneck_role = \"E\"\nbottleneck_ppm = 1583334\nload_ppm = 1000000\njobs_min = 24\njobs_max = 24\nreturn_capacity_ppm = 1250000\n",
        );
        let e = f.episode("r", 1_000_000).unwrap();
        let sc = &e.loaded.scenario;
        assert_eq!(e.jobs, 24);
        let island: Vec<_> = sc.jobs.iter().filter(|j| j.id.0 <= 24).collect();
        assert!(island.iter().all(|j| j.holder == oal_contract::AssetId(42)));
        assert!(island
            .iter()
            .all(|j| j.deadline == oal_contract::Time::secs(630)));
        let fc = sc
            .forecasts
            .iter()
            .find(|f| f.node == oal_contract::AssetId(42))
            .unwrap();
        assert_eq!(
            (fc.opens, fc.closes),
            (oal_contract::Time::secs(600), oal_contract::Time::secs(630))
        );
    }

    #[test]
    fn overrides_change_only_their_parameter() {
        let f = fam("derate = true\nstale_age_s = 30\n");
        let s = 1_000_007;
        let a = f.episode("r", s).unwrap();
        let b = f
            .episode_with("r", s, &[("cut", Value::String("uncut".into()))])
            .unwrap();
        assert_eq!(a.exo.arrivals, b.exo.arrivals);
        assert_eq!(a.exo.placement, b.exo.placement);
        assert_eq!(a.exo.capacity, b.exo.capacity);
        assert_eq!(a.exo.faults, b.exo.faults);
        assert_ne!(a.exo.schedule, b.exo.schedule);
        assert_eq!(b.cut, "uncut");
    }

    #[test]
    fn the_held_out_fleet_draws_disjoint_assets_and_the_defaults_change_nothing() {
        let base = "hardware = \"fleet\"\n";
        let explicit = "hardware = \"fleet\"\nfleet = \"mixed\"\nisland_asset_min = 0\nisland_asset_max = 999\nfar_asset_offset = 0\n";
        let held = "hardware = \"fleet\"\nfleet = \"holdout\"\nisland_asset_min = 1000\nisland_asset_max = 1999\nfar_asset_offset = 1000\n";
        for s in crate::families::seeds(Split::Dev, 12) {
            // Spelling out the defaults reproduces the manifest exactly.
            let a = fam(base).episode("r", s).unwrap();
            let b = fam(explicit).episode("r", s).unwrap();
            assert_eq!(a.manifest, b.manifest);
            assert!(a.roles.assets.values().all(|id| *id <= 999));
            // The held-out family: every island and far asset in 1000-1999, the held-out
            // fleet file, and none of a training parent's IDs.
            let h = fam(held).episode("r", s).unwrap();
            assert!(h.roles.assets.values().all(|id| (1000..=1999).contains(id)));
            let pop = h.manifest.blocks["population"].as_table().unwrap();
            assert!(pop["fleet"]
                .as_str()
                .unwrap()
                .ends_with("fleet/holdout.toml"));
            let ids: Vec<i64> = pop["roles"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["asset"].as_integer().unwrap())
                .filter(|id| *id < 0xF000_0000)
                .collect();
            assert_eq!(ids.len(), 6);
            assert!(ids.iter().all(|id| (1000..=1999).contains(id)), "{ids:?}");
        }
        // A range outside the fleet is a rejection, not a panic.
        let bad = "hardware = \"fleet\"\nisland_asset_min = 900\nisland_asset_max = 1500\n";
        assert!(fam(bad).episode("r", 1_000_001).is_err());
    }
}
