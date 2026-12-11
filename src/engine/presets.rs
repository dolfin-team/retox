// ===========================================================
//
// Helper functions, to be generalized with traits later
//
// ===========================================================

use crate::{
  Rule,
  model::{
    dataset::Dataset,
    reasoning_dataset::{ReasoningDataset, ReasoningError},
  },
  rdfs_rules,
};

pub fn rdfs_reasoner<D>(dataset: D) -> Result<ReasoningDataset<D>, ReasoningError<D::Error>>
where
  D: Dataset,
{
  let mut reasoner = ReasoningDataset::new(dataset)?;
  reasoner.add_rules(rdfs_rules())?;
  reasoner.materialize()?;
  Ok(reasoner)
}

pub fn owl_reasoner<D>(dataset: D) -> Result<ReasoningDataset<D>, ReasoningError<D::Error>>
where
  D: Dataset,
{
  let mut reasoner = ReasoningDataset::new(dataset)?;
  // Same rule set as an Agrafe `rdfs,owl` profile: OWL-simple, OWL 2 RL and
  // its inconsistency rules.
  reasoner.add_builtin_profile(&crate::RuleProfile::all(true, true))?;
  reasoner.materialize()?;
  Ok(reasoner)
}

pub fn custom_reasoner<D>(
  dataset: D,
  rules: Vec<Rule>,
) -> Result<ReasoningDataset<D>, ReasoningError<D::Error>>
where
  D: Dataset,
{
  let mut reasoner = ReasoningDataset::new(dataset)?;
  reasoner.add_rules(rules)?;
  reasoner.materialize()?;
  Ok(reasoner)
}
