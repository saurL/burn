use burn_core::{Tensor, prelude::Backend};
use rand::seq::SliceRandom;

use crate::{Batchable, SliceAccess};

/// A fixed-length on-policy rollout buffer used by actor-critic algorithms
/// (PPO, A2C, ...).
///
/// Steps are pushed sequentially as `(state, action, log_prob, value, reward, done)`.
/// Once the rollout is complete, [`finalize`](Self::finalize) bootstraps the value
/// of the last state, computes Generalized Advantage Estimation (GAE) and returns
/// a [`RolloutBatch`] suitable for training.
///
/// This buffer is intentionally simple: it stores observations and actions as a
/// `Vec<S>` / `Vec<A>` to avoid requiring `SliceAccess` at collection time. The
/// actual concatenation happens in `finalize`.
pub struct RolloutBuffer<B: Backend, S, A> {
    states: Vec<S>,
    actions: Vec<A>,
    log_probs: Vec<f32>,
    values: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<bool>,
    device: B::Device,
}

impl<B: Backend, S, A> RolloutBuffer<B, S, A> {
    /// Create an empty rollout buffer.
    pub fn new(device: &B::Device) -> Self {
        Self {
            states: vec![],
            actions: vec![],
            log_probs: vec![],
            values: vec![],
            rewards: vec![],
            dones: vec![],
            device: device.clone(),
        }
    }

    /// Pre-allocate capacity for a known rollout length.
    pub fn with_capacity(capacity: usize, device: &B::Device) -> Self {
        Self {
            states: Vec::with_capacity(capacity),
            actions: Vec::with_capacity(capacity),
            log_probs: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
            rewards: Vec::with_capacity(capacity),
            dones: Vec::with_capacity(capacity),
            device: device.clone(),
        }
    }

    /// Append a transition to the buffer.
    ///
    /// `log_prob` and `value` are detached values from the policy at action time.
    pub fn push(
        &mut self,
        state: S,
        action: A,
        log_prob: f32,
        value: f32,
        reward: f32,
        done: bool,
    ) {
        self.states.push(state);
        self.actions.push(action);
        self.log_probs.push(log_prob);
        self.values.push(value);
        self.rewards.push(reward);
        self.dones.push(done);
    }

    /// Number of transitions stored.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Drop all stored transitions.
    pub fn clear(&mut self) {
        self.states.clear();
        self.actions.clear();
        self.log_probs.clear();
        self.values.clear();
        self.rewards.clear();
        self.dones.clear();
    }
}

impl<B: Backend, S, A> RolloutBuffer<B, S, A>
where
    S: Batchable,
    A: Batchable,
{
    /// Compute GAE advantages, discounted returns and consume the buffer to
    /// produce a [`RolloutBatch`].
    ///
    /// `last_value` is the bootstrap value `V(s_T)` of the state right after the
    /// last stored transition. If that state was terminal, pass `0.0`.
    ///
    /// `gamma` is the discount factor and `gae_lambda` the GAE smoothing
    /// parameter (`1.0` recovers Monte Carlo, `0.0` recovers TD(0)).
    pub fn finalize(self, last_value: f32, gamma: f32, gae_lambda: f32) -> RolloutBatch<B, S, A> {
        let n = self.len();
        assert!(n > 0, "rollout buffer is empty");

        let (advantages, returns) =
            compute_gae(&self.rewards, &self.values, &self.dones, last_value, gamma, gae_lambda);

        let advantages_t =
            Tensor::<B, 1>::from_floats(advantages.as_slice(), &self.device).unsqueeze_dim(1);
        let returns_t =
            Tensor::<B, 1>::from_floats(returns.as_slice(), &self.device).unsqueeze_dim(1);
        let log_probs_t =
            Tensor::<B, 1>::from_floats(self.log_probs.as_slice(), &self.device).unsqueeze_dim(1);
        let values_t =
            Tensor::<B, 1>::from_floats(self.values.as_slice(), &self.device).unsqueeze_dim(1);

        RolloutBatch {
            states: S::batch(self.states),
            actions: A::batch(self.actions),
            old_log_probs: log_probs_t,
            advantages: advantages_t,
            returns: returns_t,
            old_values: values_t,
        }
    }
}

/// A batched rollout ready to be optimized over.
///
/// Tensors share a leading batch dimension `[N, 1]` where `N` is the number of
/// transitions in the rollout.
pub struct RolloutBatch<B: Backend, S, A> {
    /// Batched observations.
    pub states: S,
    /// Batched actions taken at each step.
    pub actions: A,
    /// Log-probability of `actions` under the policy that collected them.
    pub old_log_probs: Tensor<B, 2>,
    /// GAE advantages.
    pub advantages: Tensor<B, 2>,
    /// Discounted returns (`advantage + value`), used as critic targets.
    pub returns: Tensor<B, 2>,
    /// Value estimates from the policy that collected the rollout (for value clipping).
    pub old_values: Tensor<B, 2>,
}

impl<B: Backend, S, A> RolloutBatch<B, S, A>
where
    S: SliceAccess<B>,
    A: SliceAccess<B>,
{
    /// Number of samples in the batch.
    pub fn len(&self) -> usize {
        self.advantages.dims()[0]
    }

    /// Whether the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate over shuffled minibatches of size `batch_size`.
    ///
    /// The last minibatch may be smaller than `batch_size` if `len()` is not a
    /// multiple of it.
    pub fn minibatches(&self, batch_size: usize, shuffle: bool) -> Vec<RolloutMinibatch<B, S, A>> {
        let n = self.len();
        assert!(batch_size > 0, "batch_size must be > 0");
        assert!(batch_size <= n, "batch_size exceeds rollout length");

        let mut indices: Vec<i32> = (0..n as i32).collect();
        if shuffle {
            let mut rng = rand::rng();
            indices.shuffle(&mut rng);
        }

        let device = self.advantages.device();
        let mut minibatches = Vec::with_capacity(n.div_ceil(batch_size));
        for chunk in indices.chunks(batch_size) {
            let idx = Tensor::<B, 1, _>::from_ints(chunk, &device);
            minibatches.push(RolloutMinibatch {
                states: self.states.clone().select(0, idx.clone()),
                actions: self.actions.clone().select(0, idx.clone()),
                old_log_probs: self.old_log_probs.clone().select(0, idx.clone()),
                advantages: self.advantages.clone().select(0, idx.clone()),
                returns: self.returns.clone().select(0, idx.clone()),
                old_values: self.old_values.clone().select(0, idx),
            });
        }
        minibatches
    }
}

/// One minibatch sampled from a [`RolloutBatch`].
pub struct RolloutMinibatch<B: Backend, S, A> {
    /// Batched observations for this minibatch.
    pub states: S,
    /// Batched actions for this minibatch.
    pub actions: A,
    /// Old log-probabilities for this minibatch.
    pub old_log_probs: Tensor<B, 2>,
    /// Advantages for this minibatch.
    pub advantages: Tensor<B, 2>,
    /// Returns (critic targets) for this minibatch.
    pub returns: Tensor<B, 2>,
    /// Old value predictions for this minibatch.
    pub old_values: Tensor<B, 2>,
}

/// Generalized Advantage Estimation.
///
/// Walks the trajectory backwards computing
/// `delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)`
/// then accumulates `A_t = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}`.
/// Returns `(advantages, returns)` where `returns = advantages + values`.
pub fn compute_gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[bool],
    last_value: f32,
    gamma: f32,
    gae_lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    assert_eq!(values.len(), n);
    assert_eq!(dones.len(), n);

    let mut advantages = vec![0.0_f32; n];
    let mut next_value = last_value;
    let mut next_advantage = 0.0_f32;

    for t in (0..n).rev() {
        let mask = if dones[t] { 0.0 } else { 1.0 };
        let delta = rewards[t] + gamma * next_value * mask - values[t];
        let advantage = delta + gamma * gae_lambda * mask * next_advantage;
        advantages[t] = advantage;
        next_value = values[t];
        next_advantage = advantage;
    }

    let returns: Vec<f32> = advantages
        .iter()
        .zip(values.iter())
        .map(|(a, v)| a + v)
        .collect();
    (advantages, returns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestBackend;
    use crate::algorithm::actor_critic::ContinuousActionTensor;
    use burn_core::tensor::Device;

    fn device() -> Device<TestBackend> {
        Default::default()
    }

    #[test]
    fn gae_lambda_one_recovers_monte_carlo_returns() {
        // With lambda = 1 and dones all false, returns should be the discounted sum of rewards
        // plus gamma^n * last_value.
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.0, 0.0, 0.0];
        let dones = vec![false, false, false];
        let gamma = 0.5;
        let last_value = 0.0;

        let (_, returns) = compute_gae(&rewards, &values, &dones, last_value, gamma, 1.0);
        // R_2 = 1
        // R_1 = 1 + 0.5 * 1 = 1.5
        // R_0 = 1 + 0.5 * 1.5 = 1.75
        assert!((returns[2] - 1.0).abs() < 1e-6);
        assert!((returns[1] - 1.5).abs() < 1e-6);
        assert!((returns[0] - 1.75).abs() < 1e-6);
    }

    #[test]
    fn gae_done_resets_bootstrap() {
        // A done at step 1 should cut off bootstrapping from step 2 onwards.
        let rewards = vec![1.0, 1.0, 1.0];
        let values = vec![0.0, 0.0, 10.0];
        let dones = vec![false, true, false];
        let gamma = 0.99;
        let last_value = 100.0;

        let (advantages, _) = compute_gae(&rewards, &values, &dones, last_value, gamma, 1.0);
        // delta_1 = r_1 + gamma * V_2 * (1 - done_1) - V_1 = 1 + 0 - 0 = 1
        // because done_1 = true, no bootstrap from V_2.
        assert!((advantages[1] - 1.0).abs() < 1e-6);
    }

    type S = ContinuousActionTensor<TestBackend>;
    type A = ContinuousActionTensor<TestBackend>;

    fn dummy_obs(device: &Device<TestBackend>, val: f32) -> S {
        ContinuousActionTensor {
            actions: Tensor::from_data([[val, val]], device),
        }
    }

    fn dummy_action(device: &Device<TestBackend>, val: f32) -> A {
        ContinuousActionTensor {
            actions: Tensor::from_data([[val]], device),
        }
    }

    #[test]
    fn rollout_buffer_finalize_produces_correct_shapes() {
        let dev = device();
        let mut buffer = RolloutBuffer::<TestBackend, S, A>::new(&dev);

        for i in 0..4 {
            buffer.push(
                dummy_obs(&dev, i as f32),
                dummy_action(&dev, i as f32),
                -0.5,
                0.1 * i as f32,
                1.0,
                false,
            );
        }
        assert_eq!(buffer.len(), 4);

        let batch = buffer.finalize(0.0, 0.99, 0.95);
        assert_eq!(batch.states.actions.dims(), [4, 2]);
        assert_eq!(batch.actions.actions.dims(), [4, 1]);
        assert_eq!(batch.old_log_probs.dims(), [4, 1]);
        assert_eq!(batch.advantages.dims(), [4, 1]);
        assert_eq!(batch.returns.dims(), [4, 1]);
        assert_eq!(batch.old_values.dims(), [4, 1]);
    }

    #[test]
    fn rollout_buffer_minibatch_sizes_sum_to_total() {
        let dev = device();
        let mut buffer = RolloutBuffer::<TestBackend, S, A>::new(&dev);
        for i in 0..10 {
            buffer.push(
                dummy_obs(&dev, i as f32),
                dummy_action(&dev, i as f32),
                0.0,
                0.0,
                0.0,
                false,
            );
        }
        let batch = buffer.finalize(0.0, 0.99, 0.95);
        let mbs = batch.minibatches(3, false);
        let total: usize = mbs.iter().map(|m| m.advantages.dims()[0]).sum();
        assert_eq!(total, 10);
        // 10 / 3 -> 3 + 3 + 3 + 1
        assert_eq!(mbs.len(), 4);
    }
}
