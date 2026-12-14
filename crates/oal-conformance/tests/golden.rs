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
        "0403c74aab7f66d326f38d36164e8f4523473c51c4a48ff96424cc303af662d9",
        "f64a40e4575e4a8c8908f6bdf631a9b234f77a63549c5c88efe212fcd7abe9bf",
        "21137d2ee933f255f91021eb2e5f2d4a9bde87feb5a0845edd87ba45098331ca",
    ];
    assert_eq!(got, want);
}
