//! Deterministic data parallelism on scoped standard threads.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Items per merge worker.
const MERGE_GRAIN: usize = 1 << 16;

#[cfg(test)]
thread_local! {
    /// Set by [`tests::with_fine_grain`]: every grain is one item, so small test inputs take the
    /// parallel paths.
    static FINE_GRAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Calls on this thread that went parallel.
    pub(crate) static PARALLEL_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The grain to use: `grain`, or one item in a fine-grain test.
#[inline]
fn grain_of(grain: usize) -> usize {
    #[cfg(test)]
    if FINE_GRAIN.with(|f| f.get()) {
        return 1;
    }
    grain
}

#[inline]
fn note_parallel() {
    #[cfg(test)]
    PARALLEL_CALLS.with(|c| c.set(c.get() + 1));
}

/// Split `0..n` into contiguous blocks, run `f` on each block on up to `threads` workers, and
/// return the per-block results in block order. The output is independent of the thread count.
/// At most one worker is started per `grain` items, so small inputs run on the calling thread.
pub(crate) fn map_parts<R: Send>(
    n: usize,
    threads: usize,
    grain: usize,
    f: impl Fn(Range<usize>) -> Vec<R> + Sync,
) -> Vec<Vec<R>> {
    let threads = threads
        .max(1)
        .min(n.div_ceil(grain_of(grain).max(1)).max(1));
    if threads == 1 || n < 2 {
        return vec![f(0..n)];
    }
    note_parallel();
    let block = n.div_ceil(threads * 8).max(1);
    let blocks = n.div_ceil(block);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Vec<R>)>> = Mutex::new(Vec::with_capacity(blocks));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= blocks {
                        break;
                    }
                    let lo = k * block;
                    let mut part = f(lo..(lo + block).min(n));
                    part.shrink_to_fit();
                    local.push((k, part));
                }
                results.lock().expect("worker panicked").extend(local);
            });
        }
    });
    let mut parts = results.into_inner().expect("worker panicked");
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

/// [`map_parts`] concatenated.
pub(crate) fn map_blocks<R: Send>(
    n: usize,
    threads: usize,
    grain: usize,
    f: impl Fn(Range<usize>) -> Vec<R> + Sync,
) -> Vec<R> {
    let parts = map_parts(n, threads, grain, f);
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for mut part in parts {
        out.append(&mut part);
    }
    out
}

/// Merge parts that are each sorted by `key` into one sorted vector, using up to `threads`
/// workers. Keys must be distinct across all parts; the result is then the unique sorted
/// arrangement and does not depend on the thread count.
pub(crate) fn merge_sorted<R, K>(
    parts: Vec<Vec<R>>,
    key: impl Fn(&R) -> K + Sync,
    threads: usize,
) -> Vec<R>
where
    R: Copy + Send + Sync,
    K: Ord + Copy + Send + Sync,
{
    let parts: Vec<Vec<R>> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    let total: usize = parts.iter().map(Vec::len).sum();
    // One worker per 64k items at most.
    let threads = threads
        .max(1)
        .min(total.div_ceil(grain_of(MERGE_GRAIN)).max(1));
    if parts.len() <= 1 {
        return parts.into_iter().next().unwrap_or_default();
    }
    if threads > 1 {
        note_parallel();
    }
    // Splitters from evenly spaced samples of every part.
    let segments = (threads.max(1) * 4).min(total);
    let mut samples: Vec<K> = parts
        .iter()
        .flat_map(|p| p.iter().step_by((p.len() / 64).max(1)).map(&key))
        .collect();
    samples.sort_unstable();
    let mut splitters: Vec<K> = (1..segments)
        .map(|k| samples[k * samples.len() / segments])
        .collect();
    splitters.dedup();
    // cuts[s][p]: index in part p where segment s starts.
    let mut cuts: Vec<Vec<usize>> = vec![vec![0; parts.len()]];
    for sp in &splitters {
        cuts.push(
            parts
                .iter()
                .map(|p| p.partition_point(|r| key(r) < *sp))
                .collect(),
        );
    }
    cuts.push(parts.iter().map(Vec::len).collect());
    let mut out = vec![parts[0][0]; total];
    let mut slices: Vec<(usize, &mut [R])> = Vec::with_capacity(cuts.len() - 1);
    let mut rest: &mut [R] = &mut out;
    for s in 0..cuts.len() - 1 {
        let len: usize = (0..parts.len()).map(|p| cuts[s + 1][p] - cuts[s][p]).sum();
        let (head, tail) = rest.split_at_mut(len);
        slices.push((s, head));
        rest = tail;
    }
    let per = slices.len().div_ceil(threads.max(1));
    let merge_one = |s: usize, dst: &mut [R]| {
        let mut heads: Vec<usize> = cuts[s].clone();
        let ends = &cuts[s + 1];
        let mut heap: BinaryHeap<Reverse<(K, usize)>> = (0..parts.len())
            .filter(|&p| heads[p] < ends[p])
            .map(|p| Reverse((key(&parts[p][heads[p]]), p)))
            .collect();
        let mut n = 0;
        while let Some(Reverse((_, p))) = heap.pop() {
            dst[n] = parts[p][heads[p]];
            n += 1;
            heads[p] += 1;
            if heads[p] < ends[p] {
                heap.push(Reverse((key(&parts[p][heads[p]]), p)));
            }
        }
        debug_assert_eq!(n, dst.len());
    };
    std::thread::scope(|scope| {
        let mut slices = slices;
        while !slices.is_empty() {
            let group: Vec<(usize, &mut [R])> = slices.drain(..per.min(slices.len())).collect();
            let merge_one = &merge_one;
            scope.spawn(move || {
                for (s, dst) in group {
                    merge_one(s, dst);
                }
            });
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Run `f` with every grain set to one item on this thread, and return its result with the
    /// number of calls that went parallel.
    pub(crate) fn with_fine_grain<R>(f: impl FnOnce() -> R) -> (R, u64) {
        let before = PARALLEL_CALLS.with(|c| c.get());
        FINE_GRAIN.with(|g| g.set(true));
        let r = f();
        FINE_GRAIN.with(|g| g.set(false));
        (r, PARALLEL_CALLS.with(|c| c.get()) - before)
    }

    #[test]
    fn merge_equals_a_full_sort_for_any_thread_count() {
        // Distinct keys spread unevenly over parts, including empty parts.
        let mut x: u64 = 12345;
        let mut parts: Vec<Vec<u64>> = Vec::new();
        for p in 0..37 {
            let n = if p % 5 == 0 { 0 } else { (p * 97) % 1000 };
            let mut v: Vec<u64> = (0..n)
                .map(|_| {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    x >> 1
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            parts.push(v);
        }
        let mut expect: Vec<u64> = parts.concat();
        expect.sort_unstable();
        assert!(
            expect.len() < MERGE_GRAIN,
            "the default grain would merge on one thread"
        );
        for threads in [1, 2, 3, 8, 64] {
            let (got, parallel) = with_fine_grain(|| merge_sorted(parts.clone(), |v| *v, threads));
            assert_eq!(got, expect, "threads {threads}");
            assert_eq!(parallel > 0, threads > 1, "threads {threads}");
            assert_eq!(merge_sorted(parts.clone(), |v| *v, threads), expect);
        }
        for threads in [1, 2, 7, 64] {
            let (blocks, parallel) =
                with_fine_grain(|| map_blocks(1000, threads, 10, |r| r.map(|i| i * 2).collect()));
            assert_eq!(blocks, (0..1000).map(|i| i * 2).collect::<Vec<_>>());
            assert_eq!(parallel > 0, threads > 1, "threads {threads}");
        }
    }
}
