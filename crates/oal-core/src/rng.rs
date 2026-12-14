//! Stateless keyed draws. A draw is a pure function of the seed and a semantic key, so the
//! same message or fault meets the same fate in every run with that seed, whatever else the
//! run does. There is no generator state to snapshot.

/// A 64-bit draw for `(seed, domain, a, b, c)`.
pub fn draw(seed: u64, domain: &str, a: u64, b: u64, c: u64) -> u64 {
    let mut h = blake3::Hasher::new_derive_key("oal-core keyed draw v1");
    h.update(&seed.to_le_bytes());
    h.update(&(domain.len() as u64).to_le_bytes());
    h.update(domain.as_bytes());
    h.update(&a.to_le_bytes());
    h.update(&b.to_le_bytes());
    h.update(&c.to_le_bytes());
    let out = h.finalize();
    let mut x = [0u8; 8];
    x.copy_from_slice(&out.as_bytes()[..8]);
    u64::from_le_bytes(x)
}

/// A draw in `0..1_000_000`, to compare with a probability in parts per million.
pub fn unit_ppm(seed: u64, domain: &str, a: u64, b: u64, c: u64) -> u32 {
    (draw(seed, domain, a, b, c) % 1_000_000) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_are_keyed_and_stable() {
        assert_eq!(draw(1, "x", 1, 2, 3), draw(1, "x", 1, 2, 3));
        assert_ne!(draw(1, "x", 1, 2, 3), draw(2, "x", 1, 2, 3));
        assert_ne!(draw(1, "x", 1, 2, 3), draw(1, "y", 1, 2, 3));
        assert!(unit_ppm(9, "z", 0, 0, 0) < 1_000_000);
    }
}
