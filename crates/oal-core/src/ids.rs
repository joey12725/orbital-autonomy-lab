//! Engine-side identifiers and a small ordered map that serializes as a sequence.
//!
//! Dense indices (`NodeIx`, `LinkIx`, `JobIx`) are positions in the resolved scenario and never
//! reach a record or an event key. Semantic identifiers (`JobId`, `AttemptId`, asset IDs) are
//! stable across slices and appear in the ledger.

use oal_contract::AssetId;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Position of a node in the resolved scenario.
pub type NodeIx = usize;
/// Position of a link in the resolved scenario.
pub type LinkIx = usize;
/// Position of a job in the resolved scenario.
pub type JobIx = usize;

/// The immutable, ground-assigned job ID.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct JobId(pub u64);

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "job{}", self.0)
    }
}

/// One attempt to run a job: the job, the node that issued the attempt, and that node's ordinal
/// for the job, counted from 1. Retained at ground receipt as provenance.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct AttemptId {
    pub job: JobId,
    pub issuer: AssetId,
    pub ordinal: u16,
}

impl fmt::Display for AttemptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}#{}", self.job, self.issuer, self.ordinal)
    }
}

/// Direction on a link: from endpoint `a` to `b`, or back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Dir {
    Ab,
    Ba,
}

impl Dir {
    pub fn index(self) -> usize {
        match self {
            Dir::Ab => 0,
            Dir::Ba => 1,
        }
    }
    pub fn reverse(self) -> Dir {
        match self {
            Dir::Ab => Dir::Ba,
            Dir::Ba => Dir::Ab,
        }
    }
}

/// An ordered map backed by a sorted vector. Serializes as a sequence of pairs, so keys may be
/// structs, which JSON object keys cannot be. Iteration order is key order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "K: Serialize, V: Serialize",
    deserialize = "K: Deserialize<'de> + Ord, V: Deserialize<'de>"
))]
pub struct SortedMap<K, V> {
    items: Vec<(K, V)>,
}

impl<K, V> Default for SortedMap<K, V> {
    fn default() -> Self {
        SortedMap { items: Vec::new() }
    }
}

impl<K: Ord, V> SortedMap<K, V> {
    pub fn new() -> Self {
        SortedMap { items: Vec::new() }
    }
    fn find(&self, k: &K) -> Result<usize, usize> {
        self.items.binary_search_by(|(x, _)| x.cmp(k))
    }
    pub fn get(&self, k: &K) -> Option<&V> {
        self.find(k).ok().map(|i| &self.items[i].1)
    }
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        match self.find(k) {
            Ok(i) => Some(&mut self.items[i].1),
            Err(_) => None,
        }
    }
    pub fn contains_key(&self, k: &K) -> bool {
        self.find(k).is_ok()
    }
    /// Inserts or replaces. Returns the previous value.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        match self.find(&k) {
            Ok(i) => Some(std::mem::replace(&mut self.items[i].1, v)),
            Err(i) => {
                self.items.insert(i, (k, v));
                None
            }
        }
    }
    pub fn remove(&mut self, k: &K) -> Option<V> {
        match self.find(k) {
            Ok(i) => Some(self.items.remove(i).1),
            Err(_) => None,
        }
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.items.iter().map(|(k, v)| (k, v))
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&K, &mut V)> {
        self.items.iter_mut().map(|(k, v)| (&*k, v))
    }
    /// Entries with keys at or after `k`, in key order. With a key that sorts first among a
    /// group (for example the lowest attempt of one job), this is a range query in `O(log n)`.
    pub fn iter_from(&self, k: &K) -> impl Iterator<Item = (&K, &V)> {
        let i = self.items.partition_point(|(x, _)| x < k);
        self.items[i..].iter().map(|(k, v)| (k, v))
    }
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.items.iter().map(|(_, v)| v)
    }
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.items.iter().map(|(k, _)| k)
    }
    /// Value for `k`, inserting `f()` first when absent.
    pub fn entry_or_insert_with(&mut self, k: K, f: impl FnOnce() -> V) -> &mut V {
        let i = match self.find(&k) {
            Ok(i) => i,
            Err(i) => {
                self.items.insert(i, (k, f()));
                i
            }
        };
        &mut self.items[i].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_map_keeps_key_order_and_round_trips() {
        let mut m = SortedMap::new();
        m.insert((2u32, 1u8), "b");
        m.insert((1, 9), "a");
        m.insert((2, 0), "c");
        assert_eq!(
            m.keys().copied().collect::<Vec<_>>(),
            vec![(1, 9), (2, 0), (2, 1)]
        );
        assert_eq!(m.insert((1, 9), "z"), Some("a"));
        assert_eq!(m.remove(&(2, 0)), Some("c"));
        let s = serde_json::to_string(&m).unwrap();
        let back: SortedMap<(u32, u8), String> = serde_json::from_str(&s).unwrap();
        assert_eq!(back.get(&(1, 9)).map(String::as_str), Some("z"));
    }
}
