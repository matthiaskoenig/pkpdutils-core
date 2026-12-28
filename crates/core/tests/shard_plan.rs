//! Run in a separate test binary so no other test can initialize the global pool.
#![cfg(feature = "parallel")]

#[test]
fn planning_leaves_the_global_pool_to_the_host() {
    use pkpdutils_core::pkpdutils_abi::{Batch, NcaOptions};
    let _ = pkpdutils_core::automatic_shards(100_000, 12);
    // A single row is serial, but its bootstrap alone exceeds the threshold.
    let batch: Batch = serde_json::from_value(serde_json::json!({
        "contract": "batch/1", "sample_dims": ["sample"], "sample_shape": [1],
        "n_time": 5, "times": [0, 1, 2, 3, 4], "values": [16, 8, 4, 2, 1],
        "se": [0.1, 0.1, 0.1, 0.1, 0.1], "time_unit": "hr", "unit": "mg/l",
        "max_doses": 0, "dose_amount": [], "dose_time": [], "dose_duration": []
    }))
    .unwrap();
    let options = NcaOptions {
        seed: Some(19),
        ..Default::default()
    };
    pkpdutils_core::analyze_batch_in_shards(&batch, &options, 1).unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("planning must not start Rayon");
}
