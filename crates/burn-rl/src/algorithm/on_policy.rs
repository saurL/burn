use burn_core::Tensor;
use burn_core::record::Record;
use burn_core::tensor::backend::AutodiffBackend;

use crate::{Batchable, Policy, RLTrainOutput};

use super::RolloutBatch;

/// Per-action context that carries the information needed to assemble a
/// rollout for an on-policy actor-critic algorithm (PPO, A2C, ...).
///
/// `log_prob` is the log-probability of the action under the policy at action
/// time, and `value` is the critic's value estimate at the same step. Both are
/// stored as detached scalars so they survive policy updates (PPO needs the
/// "old" log-probability and value).
pub trait OnPolicyActionContext: Send + Clone + 'static {
    /// Log-probability of the action under the policy at action time.
    fn log_prob(&self) -> f32;
    /// Value estimate at action time.
    fn value(&self) -> f32;
}

/// A rollout batch built using the policy's own observation / action types.
pub type LearnerRolloutBatch<B, P> =
    RolloutBatch<B, <P as Policy<B>>::Observation, <P as Policy<B>>::Action>;

/// Learner for on-policy actor-critic algorithms.
///
/// Unlike [`PolicyLearner`](crate::PolicyLearner) which trains on a single
/// transition batch sampled from a replay buffer, an `OnPolicyLearner` trains
/// on a complete on-policy rollout produced by the rollout buffer (with GAE
/// advantages already computed).
///
/// The training driver (e.g. `OnPolicyStrategy` in `burn-train`) is expected to
/// expose [`gamma`](Self::gamma) and [`gae_lambda`](Self::gae_lambda) to drive
/// the GAE computation, then call
/// [`train_on_rollout`](Self::train_on_rollout) once per collected rollout.
pub trait OnPolicyLearner<B>
where
    B: AutodiffBackend,
    <Self::InnerPolicy as Policy<B>>::Observation: Clone + Batchable,
    <Self::InnerPolicy as Policy<B>>::ActionDistribution: Clone + Batchable,
    <Self::InnerPolicy as Policy<B>>::Action: Clone + Batchable,
{
    /// Additional context produced by a training step (used to forward metrics).
    type TrainContext;
    /// The policy this learner trains.
    type InnerPolicy: Policy<B>;
    /// Persistent record of the learner.
    type Record: Record<B>;

    /// Discount factor used by the strategy when computing returns.
    fn gamma(&self) -> f32;
    /// GAE smoothing parameter used by the strategy when computing advantages.
    fn gae_lambda(&self) -> f32;

    /// Compute V(s) for a batch of states. Used by the training strategy to
    /// bootstrap the return at the boundary of a truncated rollout. Output
    /// shape: `[batch, 1]`.
    fn bootstrap_value(
        &mut self,
        states: <Self::InnerPolicy as Policy<B>>::Observation,
    ) -> Tensor<B, 2>;

    /// Run a learning step on a complete rollout with pre-computed advantages
    /// and returns. Returns the updated policy state and a per-step context.
    fn train_on_rollout(
        &mut self,
        rollout: LearnerRolloutBatch<B, Self::InnerPolicy>,
    ) -> RLTrainOutput<Self::TrainContext, <Self::InnerPolicy as Policy<B>>::PolicyState>;

    /// Returns the current policy.
    fn policy(&self) -> Self::InnerPolicy;
    /// Update the learner's policy.
    fn update_policy(&mut self, update: Self::InnerPolicy);

    /// Convert the learner state into a record.
    fn record(&self) -> Self::Record;
    /// Restore the learner state from a record.
    fn load_record(self, record: Self::Record) -> Self;
}
