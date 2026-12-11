#[cfg(test)]
mod explain;
#[cfg(test)]
mod owl_rl;
#[cfg(test)]
mod parity;
#[cfg(test)]
mod parity_forward;
#[cfg(test)]
mod parity_backward;
#[cfg(test)]
mod parity_enum;
#[cfg(test)]
mod parity_gate;
// Reuses rules_test's property-path fixtures.
#[cfg(all(test, feature = "sparql"))]
mod parity_paths;
#[cfg(all(test, feature = "sparql"))]
mod rules_test;
#[cfg(test)]
mod quantifier_test;
#[cfg(all(test, feature = "sparql"))]
mod units_oracle;
#[cfg(test)]
mod why_not_test;
#[cfg(test)]
mod inconsistency;
#[cfg(test)]
mod owl_lists;
#[cfg(test)]
mod remove_quad;
