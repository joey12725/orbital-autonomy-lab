//! A small deterministic gzip codec and base64, for trace bundles.
//!
//! The encoder writes one fixed-Huffman DEFLATE block (RFC 1951, block type 1) after a greedy
//! LZ77 pass with a 32 KiB window, inside a gzip member (RFC 1952) with a zero modification
//! time. The same input always gives the same bytes. Browsers read it with
//! `DecompressionStream("gzip")`. The decoder accepts stored and fixed-Huffman blocks, which
//! is everything the encoder writes; it refuses dynamic-Huffman blocks.

const WINDOW: usize = 1 << 15;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const CHAIN: usize = 64;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// CRC-32 (IEEE), as gzip uses it.
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *t = c;
    }
    let mut c = !0u32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn put(&mut self, value: u32, len: u32) {
        self.acc |= (value as u64) << self.n;
        self.n += len;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// A Huffman code, most significant bit first.
    fn code(&mut self, code: u32, len: u32) {
        let mut r = 0;
        for i in 0..len {
            r |= ((code >> i) & 1) << (len - 1 - i);
        }
        self.put(r, len);
    }
    fn literal(&mut self, sym: u32) {
        match sym {
            0..=143 => self.code(0x30 + sym, 8),
            144..=255 => self.code(0x190 + sym - 144, 9),
            256..=279 => self.code(sym - 256, 7),
            _ => self.code(0xC0 + sym - 280, 8),
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

fn hash3(d: &[u8], i: usize) -> usize {
    ((d[i] as usize) << 10 ^ (d[i + 1] as usize) << 5 ^ d[i + 2] as usize) & (WINDOW - 1)
}

/// Raw DEFLATE: one final fixed-Huffman block.
pub fn deflate(data: &[u8]) -> Vec<u8> {
    let mut b = Bits {
        out: Vec::with_capacity(data.len() / 4 + 16),
        acc: 0,
        n: 0,
    };
    b.put(1, 1);
    b.put(1, 2);
    let mut head = vec![u32::MAX; WINDOW];
    let mut prev = vec![u32::MAX; WINDOW];
    let insert = |head: &mut Vec<u32>, prev: &mut Vec<u32>, i: usize| {
        if i + MIN_MATCH <= data.len() {
            let h = hash3(data, i);
            prev[i % WINDOW] = head[h];
            head[h] = i as u32;
        }
    };
    let mut i = 0;
    while i < data.len() {
        let mut best_len = 0;
        let mut best_dist = 0;
        if i + MIN_MATCH <= data.len() {
            let mut cand = head[hash3(data, i)];
            let mut steps = 0;
            let max = MAX_MATCH.min(data.len() - i);
            while cand != u32::MAX && steps < CHAIN {
                let c = cand as usize;
                if i - c > WINDOW - 1 || c >= i {
                    break;
                }
                let mut l = 0;
                while l < max && data[c + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - c;
                    if l == max {
                        break;
                    }
                }
                cand = prev[c % WINDOW];
                steps += 1;
            }
        }
        if best_len >= MIN_MATCH {
            let li = LEN_BASE
                .iter()
                .rposition(|&x| x as usize <= best_len)
                .unwrap_or(0);
            b.literal(257 + li as u32);
            b.put(
                (best_len - LEN_BASE[li] as usize) as u32,
                LEN_EXTRA[li] as u32,
            );
            let di = DIST_BASE
                .iter()
                .rposition(|&x| x as usize <= best_dist)
                .unwrap_or(0);
            b.code(di as u32, 5);
            b.put(
                (best_dist - DIST_BASE[di] as usize) as u32,
                DIST_EXTRA[di] as u32,
            );
            for k in i..i + best_len {
                insert(&mut head, &mut prev, k);
            }
            i += best_len;
        } else {
            b.literal(data[i] as u32);
            insert(&mut head, &mut prev, i);
            i += 1;
        }
    }
    b.literal(256);
    b.finish()
}

/// A gzip member with a zero modification time.
pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
    out.extend(deflate(data));
    out.extend(crc32(data).to_le_bytes());
    out.extend((data.len() as u32).to_le_bytes());
    out
}

struct Reader<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u32,
}

impl Reader<'_> {
    fn bit(&mut self) -> Result<u32, String> {
        let byte = *self.d.get(self.pos).ok_or("deflate stream ends early")?;
        let v = (byte >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.pos += 1;
        }
        Ok(v as u32)
    }
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0;
        for i in 0..n {
            v |= self.bit()? << i;
        }
        Ok(v)
    }
    /// Reads a fixed-Huffman literal/length symbol.
    fn literal(&mut self) -> Result<u32, String> {
        let mut code = 0;
        for len in 1..=9 {
            code = (code << 1) | self.bit()?;
            match len {
                7 if code <= 0x17 => return Ok(code + 256),
                8 if (0x30..=0xBF).contains(&code) => return Ok(code - 0x30),
                8 if (0xC0..=0xC7).contains(&code) => return Ok(code - 0xC0 + 280),
                9 if (0x190..=0x1FF).contains(&code) => return Ok(code - 0x190 + 144),
                _ => {}
            }
        }
        Err("bad fixed-Huffman code".into())
    }
}

/// Raw DEFLATE with stored and fixed-Huffman blocks.
pub fn inflate(d: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Reader { d, pos: 0, bit: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = r.bits(1)?;
        match r.bits(2)? {
            0 => {
                if r.bit != 0 {
                    r.bit = 0;
                    r.pos += 1;
                }
                let h = d.get(r.pos..r.pos + 4).ok_or("stored block ends early")?;
                let len = u16::from_le_bytes([h[0], h[1]]) as usize;
                r.pos += 4;
                out.extend_from_slice(d.get(r.pos..r.pos + len).ok_or("stored block ends early")?);
                r.pos += len;
            }
            1 => loop {
                let sym = r.literal()?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    if li >= LEN_BASE.len() {
                        return Err("bad length symbol".into());
                    }
                    let len = LEN_BASE[li] as usize + r.bits(LEN_EXTRA[li] as u32)? as usize;
                    let mut di = 0;
                    for _ in 0..5 {
                        di = (di << 1) | r.bit()? as usize;
                    }
                    if di >= DIST_BASE.len() {
                        return Err("bad distance symbol".into());
                    }
                    let dist = DIST_BASE[di] as usize + r.bits(DIST_EXTRA[di] as u32)? as usize;
                    if dist > out.len() {
                        return Err("distance before the start of the stream".into());
                    }
                    for _ in 0..len {
                        out.push(out[out.len() - dist]);
                    }
                }
            },
            2 => return Err("dynamic-Huffman blocks are not supported by this decoder".into()),
            _ => return Err("reserved block type".into()),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

/// Reads a gzip member written by [`gzip`] and checks its CRC and length.
pub fn gunzip(d: &[u8]) -> Result<Vec<u8>, String> {
    if d.len() < 18 || d[0] != 0x1f || d[1] != 0x8b || d[2] != 8 || d[3] != 0 {
        return Err("not a plain gzip member".into());
    }
    let body = &d[10..d.len() - 8];
    let out = inflate(body)?;
    let tail = &d[d.len() - 8..];
    let crc = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let size = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
    if crc != crc32(&out) || size != out.len() as u32 {
        return Err("gzip checksum or length mismatch".into());
    }
    Ok(out)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
pub fn base64(d: &[u8]) -> String {
    let mut s = String::with_capacity(d.len().div_ceil(3) * 4);
    for c in d.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            if k <= c.len() {
                s.push(B64[(n >> (18 - 6 * k)) as usize & 63] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// Decodes canonical standard base64 with padding: exactly what [`base64`] writes. Padding
/// appears only at the end, at most two characters, and the bits it covers are zero; anything
/// else is an error, never a panic.
pub fn unbase64(s: &str) -> Result<Vec<u8>, String> {
    let s = s.as_bytes();
    if s.len() % 4 != 0 {
        return Err("base64 length is not a multiple of four".into());
    }
    let val = |c: u8| -> Result<u32, String> {
        B64.iter()
            .position(|&x| x == c)
            .map(|p| p as u32)
            .ok_or_else(|| format!("bad base64 byte {c}"))
    };
    let chunks = s.len() / 4;
    let mut out = Vec::with_capacity(chunks * 3);
    for (i, q) in s.chunks(4).enumerate() {
        let pad = q.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 {
            return Err(format!("base64 chunk {i} has {pad} padding characters"));
        }
        if pad > 0 && i + 1 != chunks {
            return Err(format!("base64 padding in chunk {i}, before the end"));
        }
        let mut n = 0;
        for &c in &q[..4 - pad] {
            if c == b'=' {
                return Err(format!("base64 padding inside chunk {i}"));
            }
            n = n << 6 | val(c)?;
        }
        n <<= 6 * pad as u32;
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        let keep = 3 - pad;
        if bytes[keep..].iter().any(|&b| b != 0) {
            return Err(format!(
                "base64 chunk {i} has nonzero bits under its padding"
            ));
        }
        out.extend_from_slice(&bytes[..keep]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_compresses_repetitive_text() {
        let mut text = Vec::new();
        for i in 0..4000 {
            text.extend(
                format!("{{\"seq\":{i},\"kind\":\"msg_delivered\",\"bytes\":64}}\n").bytes(),
            );
        }
        for data in [&b""[..], b"a", b"abcabcabcabcabc", &text] {
            let z = gzip(data);
            assert_eq!(gunzip(&z).unwrap(), data);
        }
        assert!(gzip(&text).len() * 5 < text.len());
        // Every byte value and long runs.
        let all: Vec<u8> = (0..=255u8)
            .cycle()
            .take(70_000)
            .chain([7u8; 1000])
            .collect();
        assert_eq!(gunzip(&gzip(&all)).unwrap(), all);
    }

    #[test]
    fn known_vectors() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
        for s in [&b""[..], b"M", b"Ma", b"Man", b"hello world"] {
            assert_eq!(unbase64(&base64(s)).unwrap(), s);
        }
    }

    #[test]
    fn malformed_or_non_canonical_base64_is_an_error_not_a_panic() {
        for bad in [
            "====",     // four padding characters: once a slice-index panic
            "A===",     // three padding characters decode to nothing
            "TQ==TQ==", // padding before the end
            "T=Q=",     // padding inside a chunk
            "TR==",     // nonzero bits under the padding: not what base64() writes
            "TWF=",     // likewise, one padding character
            "TWF",      // not a multiple of four
            "TW!u",     // not in the alphabet
        ] {
            assert!(unbase64(bad).is_err(), "{bad} decoded");
        }
        // Every canonical encoding still decodes, at every length modulo three.
        for n in 0..40u8 {
            let data: Vec<u8> = (0..n).map(|i| i.wrapping_mul(37) ^ 0xA5).collect();
            assert_eq!(unbase64(&base64(&data)).unwrap(), data);
        }
    }
}
