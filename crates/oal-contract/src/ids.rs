//! Identifiers. Asset IDs are parent fleet IDs. Peers and jobs appear in a record only under
//! node-local aliases, so a record cannot reveal how another node numbers anything.

use serde::{Deserialize, Serialize};
use std::fmt;

/// The parent fleet ID, the same number `fleet_sample::Fleet::sample` takes. Ground stations,
/// gateways and external relays use IDs at and above [`AssetId::EXTERNAL_BASE`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct AssetId(pub u32);

impl AssetId {
    /// First ID reserved for ground stations, gateways and external relays.
    pub const EXTERNAL_BASE: u32 = 0xF000_0000;

    /// True for ground stations, gateways and external relays.
    pub fn is_external(self) -> bool {
        self.0 >= Self::EXTERNAL_BASE
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_external() {
            write!(f, "x{:08x}", self.0)
        } else {
            write!(f, "{}", self.0)
        }
    }
}

/// A neighbour as one node names it. Aliases are assigned in provisioning order and never reused,
/// so they are stable for the whole episode. Only `0..MAX_PEERS` appear in a record.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct PeerAlias(pub u8);

/// A job as one node names it: the order in which the job entered that node's knowledge.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct JobAlias(pub u16);

impl fmt::Display for PeerAlias {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p{}", self.0)
    }
}

impl fmt::Display for JobAlias {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "j{}", self.0)
    }
}
