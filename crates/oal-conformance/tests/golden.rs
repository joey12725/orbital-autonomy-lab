//! Pinned digests. A change here means the engine's committed history changed: review the
//! ledger difference before updating the pins. Debug and release builds must agree.

use oal_conformance::{run, split24_with};

#[test]
fn split24_digests_are_pinned() {
    let got: Vec<String> = ["local_only", "static_split", "greedy_pull"]
        .iter()
        .map(|p| run(&split24_with(30, 95, 600), p).digest().to_string())
        .collect();
    let want = [
        "f61b4c45ec74ed35619decee0b687164c6d7187a82ecbc7ab18ff0a8d75a1377",
        "5a85229d517e539b0318e6cf9e5212e4421774bf1b76e9aa6efb416c61fcda24",
        "bb2e27c6546b1a4715219861f531c1468c9ceed31c13728d9837d67b3c2722f3",
    ];
    assert_eq!(got, want);
}
