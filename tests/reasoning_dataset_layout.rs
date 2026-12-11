use std::path::PathBuf;

fn dir() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/model")
}

#[test]
fn reasoning_dataset_is_split_into_submodules() {
  let d = dir();
  assert!(
    !d.join("reasoning_dataset.rs").exists(),
    "old single-file module must be gone"
  );
  for f in ["mod", "explain", "strata", "query", "hierarchy", "sparql"] {
    assert!(
      d.join("reasoning_dataset").join(format!("{f}.rs")).exists(),
      "missing reasoning_dataset/{f}.rs"
    );
  }
}

#[test]
fn reasoning_dataset_public_paths_resolve() {
  // Public paths unchanged.
  let _ = std::any::type_name::<retox::model::reasoning_dataset::ReasoningError<std::io::Error>>();
  fn _takes<D: retox::model::dataset::Dataset>(
    _: &retox::model::reasoning_dataset::ReasoningDataset<D>,
  ) {
  }
}
