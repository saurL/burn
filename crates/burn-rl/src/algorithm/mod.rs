//! Reinforcement-learning algorithms built on top of the [Policy](crate::Policy)
//! abstraction.
//!
//! The module provides a shared foundation for actor-critic methods:
//! - [`ContinuousActorCritic`] — trait for models that produce a Gaussian
//!   action distribution and a value estimate.
//! - [`GaussianDistribution`], [`ContinuousActionTensor`], [`ValueTensor`] —
//!   reusable tensor wrappers.
//! - [`RolloutBuffer`] / [`RolloutBatch`] — on-policy buffer with GAE for
//!   PPO/A2C-style methods.
//!
//! On top of that foundation:
//! - [`PPO`] / [`PPOLearner`] — Proximal Policy Optimization (clipped variant).
//!
//! A2C and SAC will plug into these primitives in subsequent iterations.

mod actor_critic;
mod on_policy;
mod ppo;
mod rollout_buffer;

pub use actor_critic::*;
pub use on_policy::*;
pub use ppo::*;
pub use rollout_buffer::*;
