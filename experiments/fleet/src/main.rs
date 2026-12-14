use fleet_sample::Fleet;
use std::collections::BTreeMap;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: fleet-sample SCENARIO.toml [ID ...]")?;
    let fleet = Fleet::parse(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?)?;
    let e = fleet.eclipse();
    let mut counts = BTreeMap::new();
    let ids = args
        .map(|s| s.parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if !ids.is_empty() {
        for id in ids {
            println!("{:?}", fleet.sample(id)?);
        }
        return Ok(());
    }
    for id in 0..fleet.count() {
        let node = fleet.sample(id)?;
        let (total, shed) = counts
            .entry(node.kind)
            .or_insert_with(|| (0u32, vec![0u32; e.battery_factors.len()]));
        *total += 1;
        for (cnt, &factor) in shed.iter_mut().zip(&e.battery_factors) {
            let t = node.minutes_to_reserve(e.initial_soc, factor);
            if !t.is_finite() || t <= 0. {
                return Err("reserve time out of range".into());
            }
            if t < e.minutes {
                *cnt += 1
            }
        }
    }
    println!("type,n,battery_factor,reach_reserve_before_end");
    for (kind, (total, shed)) in counts {
        for (factor, cnt) in e.battery_factors.iter().zip(shed) {
            println!("\"{}\",{total},{factor},{cnt}", kind.replace('"', "\"\""))
        }
    }
    Ok(())
}
