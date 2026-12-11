use std::hash::BuildHasher;

use oxrdf::{Term, Triple};
use rustc_hash::{FxBuildHasher, FxHashMap};
use smallvec::SmallVec;

use crate::{Bindings, Variable, engine::rete::NodeId};

/// A beta node — performs join operations between two parent nodes.
///
/// Beta nodes are the join nodes in the Rete network. They combine
/// partial match results from two parent nodes (either two beta nodes
/// or one beta and one alpha node). This is where multi-condition
/// rules are satisfied.
///
/// # Join Variables
///
/// The `join_variables` field identifies which variables must have
/// consistent bindings across both parent inputs. Only when these
/// variables match does a new combined binding emerge. The network keeps a
/// [`JoinIndex`] per input memory, keyed by their values, so a join only
/// visits candidates that agree on them.
///
/// # Beta Memory
///
/// Beta nodes maintain a memory of all bindings that have propagated
/// through them. This allows the network to efficiently handle
/// incremental updates without recomputing entire rule matches.
#[derive(Debug, Clone)]
pub struct BetaNode {
  /// Unique identifier for this node in the network.
  pub id: NodeId,
  /// Left parent node — typically another beta node or the root.
  ///
  /// The left input represents accumulated results from earlier
  /// conditions in the rule.
  pub left_parent: Option<NodeId>,
  /// Right parent node — typically an alpha node.
  ///
  /// The right input represents new matches from the most recent
  /// condition being added to the rule.
  pub right_parent: NodeId,
  /// Variables bound by both inputs, in pattern order.
  ///
  /// Hash key of the join indexes (`ReteNetwork::left_join_indexes` /
  /// `right_join_indexes`). Empty for the first condition or a cross
  /// product, which scan the whole memory.
  pub join_variables: Vec<Variable>,
  /// Accumulated bindings (beta memory / tokens).
  ///
  /// Stores all successful bindings that have passed through
  /// this join node.
  pub memory: Memory<Bindings>,
  /// Children beta nodes or terminal nodes.
  ///
  /// The output of this join feeds into subsequent beta nodes
  /// (for rules with more conditions) or terminal nodes.
  pub children: SmallVec<[NodeId; 4]>,
}

impl BetaNode {
  /// Final check of a candidate pair from the join index (or of every pair
  /// when `join_variables` is empty): `Bindings::merge`, which rejects any
  /// variable bound to unequal terms on both sides.
  pub fn join(&self, left: &Bindings, right: &Bindings) -> Option<Bindings> {
    left.merge(right)
  }
}

/// Values of a beta's `join_variables`, in that order. Most joins share 1-2 variables.
type JoinKey = SmallVec<[Term; 2]>;

/// `None` if a join variable is unbound in `b`. No normalization: `Term`'s
/// derived `Eq`/`Hash` is the same `!=` that `Bindings::merge` uses.
fn join_key(vars: &[Variable], b: &Bindings) -> Option<JoinKey> {
  vars.iter().map(|v| b.get(v).cloned()).collect()
}

/// Dead slots a [`Memory`] tolerates before [`Memory::compact`] rebuilds it:
/// compaction fires when `dead > max(live, COMPACT_MIN_DEAD)`, so removal stays
/// amortized O(1) and tombstones never outnumber live entries. Small under
/// `cfg(test)` so the retraction tests really compact.
const COMPACT_MIN_DEAD: usize = if cfg!(test) { 8 } else { 1024 };

/// Work counters of the Rete memories and join indexes, test builds only: the
/// retraction tests assert work, not wall-clock time. Per thread (one test).
#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkStats {
  /// Entries hashed into a `JoinIndex` (lazy sync) or a `Memory` position map.
  pub sync: usize,
  /// Candidates a join probe or a `Memory` lookup visited.
  pub visits: usize,
  /// `Memory::compact` rebuilds.
  pub compactions: usize,
}

#[cfg(test)]
impl std::ops::Sub for WorkStats {
  type Output = Self;
  fn sub(self, o: Self) -> Self {
    Self { sync: self.sync - o.sync, visits: self.visits - o.visits, compactions: self.compactions - o.compactions }
  }
}

#[cfg(test)]
thread_local! {
  pub(crate) static WORK: std::cell::Cell<WorkStats> = Default::default();
}

/// Bump a [`WorkStats`] counter; compiled out of non-test builds.
macro_rules! work {
  ($f:ident += $n:expr) => {
    #[cfg(test)]
    WORK.with(|w| {
      let mut s = w.get();
      s.$f += $n;
      w.set(s);
    });
  };
}

/// The hash a [`Memory`] buckets an entry under. Must agree with `Eq`.
pub trait MemHash {
  fn mem_hash(&self) -> u64;
}

impl MemHash for Bindings {
  fn mem_hash(&self) -> u64 {
    Bindings::mem_hash(self)
  }
}

/// An alpha entry: the triple alone (a triple is fed at most once).
impl MemHash for (Triple, Bindings) {
  fn mem_hash(&self) -> u64 {
    triple_hash(&self.0)
  }
}

pub fn triple_hash(t: &Triple) -> u64 {
  FxBuildHasher.hash_one(t)
}

/// An alpha, beta or builtin memory: insertion-ordered, with O(1) removal.
/// A removed entry leaves a `None` slot, so positions never shift and the
/// [`JoinIndex`] over the memory stays valid. `pos` maps an entry's hash to its
/// slots (a collision only costs speed: `eq` decides); it is built by the
/// first removal, so `materialize` never pays for it.
#[derive(Debug, Clone)]
pub struct Memory<T> {
  slots: Vec<Option<T>>,
  pos: Option<FxHashMap<u64, SmallVec<[u32; 1]>>>,
  live: usize,
}

impl<T> Default for Memory<T> {
  fn default() -> Self {
    Self { slots: Vec::new(), pos: None, live: 0 }
  }
}

impl<T: MemHash + PartialEq> Memory<T> {
  /// Append `x`. Memories are sets (see `ReteNetwork::retract_triple`).
  pub fn push(&mut self, x: T) {
    if let Some(pos) = &mut self.pos {
      let h = x.mem_hash();
      debug_assert!(
        !pos.get(&h).into_iter().flatten().any(|&i| self.slots[i as usize].as_ref() == Some(&x)),
        "memory entry stored twice"
      );
      pos.entry(h).or_default().push(self.slots.len() as u32);
    }
    self.slots.push(Some(x));
    self.live += 1;
  }

  /// `(index in bucket h, slot)` of the entry with hash `h` satisfying `eq`.
  fn position(&mut self, h: u64, eq: impl Fn(&T) -> bool) -> Option<(usize, usize)> {
    let slots = &self.slots;
    let pos = self.pos.get_or_insert_with(|| {
      work!(sync += slots.len());
      let mut pos: FxHashMap<u64, SmallVec<[u32; 1]>> = FxHashMap::default();
      for (i, x) in slots.iter().enumerate() {
        if let Some(x) = x {
          pos.entry(x.mem_hash()).or_default().push(i as u32);
        }
      }
      pos
    });
    pos.get(&h)?.iter().enumerate().find_map(|(j, &i)| {
      work!(visits += 1);
      slots[i as usize].as_ref().is_some_and(&eq).then_some((j, i as usize))
    })
  }

  /// The entry with hash `h` satisfying `eq`.
  pub fn find(&mut self, h: u64, eq: impl Fn(&T) -> bool) -> Option<&T> {
    self.position(h, eq).and_then(|(_, i)| self.slots[i].as_ref())
  }

  /// Remove the entry with hash `h` satisfying `eq`; returns its position (for
  /// [`JoinIndex::remove_entry`] and memory order) and the entry.
  pub fn remove(&mut self, h: u64, eq: impl Fn(&T) -> bool) -> Option<(usize, T)> {
    let (j, i) = self.position(h, eq)?;
    let pos = self.pos.as_mut().unwrap();
    let bucket = pos.get_mut(&h).unwrap();
    bucket.remove(j);
    if bucket.is_empty() {
      pos.remove(&h);
    }
    self.live -= 1;
    self.slots[i].take().map(|x| (i, x))
  }
}

impl<T> Memory<T> {
  /// Live entries.
  #[cfg(test)]
  pub fn len(&self) -> usize {
    self.live
  }

  /// Raw slots, `None` for removed entries: what a [`JoinIndex`] indexes.
  pub fn slots(&self) -> &[Option<T>] {
    &self.slots
  }

  pub fn clear(&mut self) {
    *self = Self::default();
  }

  /// Drop the tombstones once they outnumber `max(live, COMPACT_MIN_DEAD)`,
  /// keeping order; `pos` rebuilds on the next removal. Returns whether it did:
  /// the caller MUST then drop every `JoinIndex` over this memory.
  pub fn compact(&mut self) -> bool {
    if self.slots.len() - self.live <= self.live.max(COMPACT_MIN_DEAD) {
      return false;
    }
    work!(compactions += 1);
    self.slots.retain(Option::is_some);
    self.pos = None;
    true
  }
}

/// Hash index over one input memory of a beta: join key -> positions in that
/// memory, ascending. Synced lazily in `for_each_candidate`, so every writer of
/// the memory (alpha, beta or builtin push) is covered without hooks.
///
/// Invariant: memories are append-only or tombstoned. A removal deletes the
/// entry's position from its bucket ([`remove_entry`](Self::remove_entry)), so
/// buckets hold live positions only; `ReteNetwork::clear_tokens` and a
/// [`Memory::compact`] drop the index. Staleness is not detected.
///
/// Cross products (no join variables) and `unkeyed` indexes still scan the
/// whole memory per probe, tombstones included.
#[derive(Debug, Default)]
pub struct JoinIndex {
  buckets: FxHashMap<JoinKey, Vec<usize>>,
  /// `memory[..indexed]` is already in `buckets`.
  indexed: usize,
  /// Sticky: some entry lacked a join variable, so probes scan fully.
  /// Never skip such entries instead; that would drop matches.
  unkeyed: bool,
}

impl JoinIndex {
  /// The memory entry `entry` at `pos` was removed: forget its position.
  /// A position not synced yet is skipped by the next sync (its slot is `None`).
  pub fn remove_entry(&mut self, vars: &[Variable], entry: &Bindings, pos: usize) {
    if pos >= self.indexed || vars.is_empty() {
      return;
    }
    let Some(k) = join_key(vars, entry) else { return };
    if let Some(bucket) = self.buckets.get_mut(&k) {
      if let Ok(j) = bucket.binary_search(&pos) {
        bucket.remove(j);
      }
      if bucket.is_empty() {
        self.buckets.remove(&k);
      }
    }
  }

  /// Call `f` on every live entry of `memory` that can join with `probe`, in
  /// memory order: the bucket of `probe`'s key, or every entry when there are no
  /// join variables or a key is missing. The caller still runs `BetaNode::join`.
  pub fn for_each_candidate<T>(
    &mut self,
    vars: &[Variable],
    memory: &[Option<T>],
    bindings: impl Fn(&T) -> &Bindings,
    probe: &Bindings,
    mut f: impl FnMut(&T),
  ) {
    let visit = |e: &T| {
      work!(visits += 1);
      f(e)
    };
    if vars.is_empty() {
      return memory.iter().flatten().for_each(visit);
    }
    work!(sync += memory.len().saturating_sub(self.indexed));
    for (i, e) in memory.iter().enumerate().skip(self.indexed) {
      let Some(e) = e else { continue };
      match join_key(vars, bindings(e)) {
        Some(k) => self.buckets.entry(k).or_default().push(i),
        None => self.unkeyed = true,
      }
    }
    self.indexed = memory.len();
    match (!self.unkeyed).then(|| join_key(vars, probe)).flatten() {
      Some(k) => self.buckets.get(&k).into_iter().flatten().filter_map(|&i| memory[i].as_ref()).for_each(visit),
      None => memory.iter().flatten().for_each(visit),
    }
  }
}
