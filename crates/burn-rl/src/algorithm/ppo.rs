use std::marker::PhantomData;

use burn_core::{self as burn};
use burn_core::{
    Tensor,
    config::Config,
    module::AutodiffModule,
    prelude::Backend,
    record::Record,
    tensor::backend::AutodiffBackend,
};
use burn_optim::{GradientsParams, Optimizer};

use crate::{
    Batchable, LearnerTransitionBatch, OnPolicyActionContext, OnPolicyLearner, Policy,
    PolicyLearner, PolicyState, RLTrainOutput, SliceAccess,
};

use super::{
    ContinuousActorCritic, GaussianDistribution, LearnerRolloutBatch, RolloutBatch,
    RolloutMinibatch, ValueTensor,
};

/// Hyperparameters for Proximal Policy Optimization (PPO).
///
/// Defaults follow the original PPO paper / common implementations
/// (Schulman et al., 2017).
#[derive(Config, Debug)]
pub struct PPOConfig {
    /// Discount factor for returns.
    #[config(default = 0.99)]
    pub gamma: f32,
    /// GAE smoothing factor.
    #[config(default = 0.95)]
    pub gae_lambda: f32,
    /// Adam learning rate.
    #[config(default = 3e-4)]
    pub learning_rate: f64,
    /// PPO clip range for the policy ratio.
    #[config(default = 0.2)]
    pub clip_range: f32,
    /// Optional value-function clip range. `None` disables value clipping.
    #[config(default = "Some(0.2)")]
    pub clip_range_vf: Option<f32>,
    /// Coefficient for the value loss term.
    #[config(default = 0.5)]
    pub vf_coef: f32,
    /// Coefficient for the entropy bonus (encourages exploration).
    #[config(default = 0.01)]
    pub entropy_coef: f32,
    /// Number of optimization epochs over each rollout.
    #[config(default = 10)]
    pub num_epochs: usize,
    /// Minibatch size used during the optimization epochs.
    #[config(default = 64)]
    pub minibatch_size: usize,
    /// If true, normalize advantages per minibatch (mean 0, std 1).
    #[config(default = true)]
    pub normalize_advantages: bool,
    /// If true, shuffle indices when iterating over minibatches.
    #[config(default = true)]
    pub shuffle: bool,
}

/// State of the [PPO] policy. Wraps the actor-critic model so it can be
/// snapshotted / loaded.
#[derive(Clone)]
pub struct PPOState<B: Backend, M: ContinuousActorCritic<B>> {
    model: M,
    _backend: PhantomData<B>,
}

impl<B: Backend, M: ContinuousActorCritic<B>> PolicyState<B> for PPOState<B, M> {
    type Record = M::Record;

    fn into_record(self) -> Self::Record {
        self.model.into_record()
    }

    fn load_record(&self, record: Self::Record) -> Self {
        Self {
            model: self.model.clone().load_record(record),
            _backend: PhantomData,
        }
    }
}

/// Per-action context returned by the [PPO] policy.
///
/// Stored alongside the action so the rollout can later be assembled with the
/// log-probability and value used at decision time (avoids recomputing them
/// from a stale or different model).
#[derive(Clone, Debug)]
pub struct PPOActionContext {
    /// Log-probability of the sampled action under the policy at action time.
    pub log_prob: f32,
    /// Value estimate at action time.
    pub value: f32,
}

impl OnPolicyActionContext for PPOActionContext {
    fn log_prob(&self) -> f32 {
        self.log_prob
    }

    fn value(&self) -> f32 {
        self.value
    }
}

/// PPO policy: a thin wrapper around a [ContinuousActorCritic] model that
/// implements the [Policy] trait.
#[derive(Clone)]
pub struct PPO<B: Backend, M: ContinuousActorCritic<B>> {
    model: M,
    _backend: PhantomData<B>,
}

impl<B: Backend, M: ContinuousActorCritic<B>> PPO<B, M> {
    /// Wrap a model into a PPO policy.
    pub fn new(model: M) -> Self {
        Self {
            model,
            _backend: PhantomData,
        }
    }
}

impl<B, M> Policy<B> for PPO<B, M>
where
    B: Backend,
    M: ContinuousActorCritic<B>,
    M::Input: Clone,
{
    type Observation = M::Input;
    type ActionDistribution = GaussianDistribution<B>;
    type Action = ContinuousActionTensor<B>;
    type ActionContext = PPOActionContext;
    type PolicyState = PPOState<B, M>;

    fn forward(&mut self, obs: Self::Observation) -> Self::ActionDistribution {
        self.model.forward(obs).dist
    }

    fn action(
        &mut self,
        obs: Self::Observation,
        deterministic: bool,
    ) -> (Self::Action, Vec<Self::ActionContext>) {
        let output = self.model.forward(obs);

        let actions = if deterministic {
            output.dist.deterministic()
        } else {
            output.dist.sample()
        };
        let log_probs = output.dist.log_prob(actions.clone());
        let values = output.value.value;

        // Detach the action tensor from the autodiff/fusion graph by round-tripping
        // through CPU data. Without this, the tensor that flows out of the policy
        // can reference graph nodes that get freed once the learner runs a backward
        // pass on the next rollout, leading to "Should have handle for tensor ..."
        // panics in burn-fusion (similar to how the DQN example samples on CPU and
        // rebuilds the action tensor from floats).
        let device = actions.device();
        let actions = Tensor::<B, 2>::from_data(actions.into_data(), &device);

        let log_probs_data: Vec<f32> = log_probs.into_data().to_vec().unwrap();
        let values_data: Vec<f32> = values.into_data().to_vec().unwrap();
        let contexts = log_probs_data
            .into_iter()
            .zip(values_data)
            .map(|(log_prob, value)| PPOActionContext { log_prob, value })
            .collect();

        (ContinuousActionTensor { actions }, contexts)
    }

    fn update(&mut self, update: Self::PolicyState) {
        self.model = update.model;
    }

    fn state(&self) -> Self::PolicyState {
        PPOState {
            model: self.model.clone(),
            _backend: PhantomData,
        }
    }

    fn load_record(self, record: <Self::PolicyState as PolicyState<B>>::Record) -> Self {
        Self {
            model: self.model.load_record(record),
            _backend: PhantomData,
        }
    }
}

/// Aggregate metrics returned by [PPOLearner::train].
#[derive(Clone, Debug, Default)]
pub struct PPOMetrics {
    /// Mean policy (surrogate) loss across all minibatches and epochs.
    pub policy_loss: f32,
    /// Mean critic loss across all minibatches and epochs.
    pub value_loss: f32,
    /// Mean entropy of the policy across all minibatches and epochs.
    pub entropy: f32,
    /// Mean approximate KL between old and new policy across minibatches.
    pub approx_kl: f32,
    /// Fraction of samples that triggered the PPO clip (mean across minibatches).
    pub clip_fraction: f32,
    /// Number of optimization steps performed during this `train` call.
    pub steps: usize,
}

/// Tensor-backed PPO train output.
///
/// Carries the policy, value and entropy losses as `[1]`-shaped tensors. This is
/// the [`OnPolicyLearner::TrainContext`] of the PPO learner so external
/// frameworks (e.g. metric processors) can resolve the values asynchronously.
#[derive(Clone)]
pub struct PPOTrainOutput<B: Backend> {
    /// Mean policy (surrogate) loss for the train call.
    pub policy_loss: Tensor<B, 1>,
    /// Mean critic loss for the train call.
    pub value_loss: Tensor<B, 1>,
    /// Mean entropy of the policy for the train call.
    pub entropy: Tensor<B, 1>,
}

/// Record persisted for a [`PPOLearner`].
#[derive(Record)]
pub struct PPOLearnerRecord<B: AutodiffBackend, M: AutodiffModule<B>, O: Optimizer<M, B>> {
    /// Actor-critic model record.
    pub model: M::Record,
    /// Optimizer state record.
    pub optimizer: O::Record,
}

/// Re-exported for convenience.
pub use super::actor_critic::ContinuousActionTensor;

/// PPO trainer. Owns the actor-critic model and its optimizer, and provides a
/// [`train`](Self::train) method that consumes a [`RolloutBatch`].
pub struct PPOLearner<B, M, O>
where
    B: AutodiffBackend,
    M: ContinuousActorCritic<B> + AutodiffModule<B>,
    O: Optimizer<M, B>,
{
    model: M,
    optimizer: O,
    config: PPOConfig,
    _backend: PhantomData<B>,
}

impl<B, M, O> PPOLearner<B, M, O>
where
    B: AutodiffBackend,
    M: ContinuousActorCritic<B> + AutodiffModule<B>,
    O: Optimizer<M, B>,
{
    /// Build a new PPO learner from a model, optimizer and config.
    pub fn new(model: M, optimizer: O, config: PPOConfig) -> Self {
        Self {
            model,
            optimizer,
            config,
            _backend: PhantomData,
        }
    }

    /// Wrap the current model into an inference-only [`PPO`] policy.
    pub fn policy(&self) -> PPO<B, M> {
        PPO::new(self.model.clone())
    }

    /// Borrow the wrapped model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Run `num_epochs` of PPO updates over a rollout, mutating the model and
    /// optimizer in-place. Returns aggregate metrics for the whole call.
    pub fn train<S, A>(&mut self, rollout: RolloutBatch<B, S, A>) -> PPOMetrics
    where
        S: SliceAccess<B> + Batchable + Clone + Into<M::Input>,
        A: SliceAccess<B> + Batchable + Clone + Into<ContinuousActionTensor<B>>,
    {
        let mut metrics = PPOMetrics::default();
        let mut total_steps = 0;

        for _ in 0..self.config.num_epochs {
            let mbs = rollout.minibatches(self.config.minibatch_size, self.config.shuffle);

            for mb in mbs {
                let mb_metrics = self.train_minibatch(mb);
                metrics.policy_loss += mb_metrics.policy_loss;
                metrics.value_loss += mb_metrics.value_loss;
                metrics.entropy += mb_metrics.entropy;
                metrics.approx_kl += mb_metrics.approx_kl;
                metrics.clip_fraction += mb_metrics.clip_fraction;
                total_steps += 1;
            }
        }

        if total_steps > 0 {
            let n = total_steps as f32;
            metrics.policy_loss /= n;
            metrics.value_loss /= n;
            metrics.entropy /= n;
            metrics.approx_kl /= n;
            metrics.clip_fraction /= n;
        }
        metrics.steps = total_steps;
        metrics
    }

    fn metrics_to_tensors(metrics: &PPOMetrics, device: &B::Device) -> PPOTrainOutput<B> {
        PPOTrainOutput {
            policy_loss: Tensor::from_floats([metrics.policy_loss], device),
            value_loss: Tensor::from_floats([metrics.value_loss], device),
            entropy: Tensor::from_floats([metrics.entropy], device),
        }
    }

    fn train_minibatch<S, A>(&mut self, mb: RolloutMinibatch<B, S, A>) -> PPOMetrics
    where
        S: Into<M::Input>,
        A: Into<ContinuousActionTensor<B>>,
    {
        let states: M::Input = mb.states.into();
        let actions: ContinuousActionTensor<B> = mb.actions.into();
        let actions = actions.actions;

        let advantages = if self.config.normalize_advantages {
            normalize(mb.advantages)
        } else {
            mb.advantages
        };

        let output = self.model.forward(states);
        let dist = output.dist;
        let value = output.value.value;

        let new_log_probs = dist.log_prob(actions);
        let log_ratio = new_log_probs.clone() - mb.old_log_probs.clone();
        let ratio = log_ratio.clone().exp();

        // Clipped surrogate objective.
        let unclipped = ratio.clone() * advantages.clone();
        let clipped = ratio.clone().clamp(
            (1.0 - self.config.clip_range) as f64,
            (1.0 + self.config.clip_range) as f64,
        ) * advantages.clone();
        let policy_loss = -unclipped.min_pair(clipped).mean();

        // Critic loss with optional value clipping.
        let value_loss = if let Some(clip) = self.config.clip_range_vf {
            let value_clipped = mb.old_values.clone()
                + (value.clone() - mb.old_values.clone()).clamp(-clip as f64, clip as f64);
            let l1 = (value.clone() - mb.returns.clone()).powi_scalar(2);
            let l2 = (value_clipped - mb.returns.clone()).powi_scalar(2);
            l1.max_pair(l2).mean().mul_scalar(0.5_f32)
        } else {
            (value.clone() - mb.returns.clone())
                .powi_scalar(2)
                .mean()
                .mul_scalar(0.5_f32)
        };

        let entropy = dist.entropy().mean();
        let entropy_bonus = entropy.clone().mul_scalar(self.config.entropy_coef);

        let loss = policy_loss.clone()
            + value_loss.clone().mul_scalar(self.config.vf_coef)
            - entropy_bonus;

        // Diagnostics (detached).
        let approx_kl = log_ratio.clone().neg().mean();
        let clip_mask = ratio
            .sub_scalar(1.0_f32)
            .abs()
            .greater_elem(self.config.clip_range);
        let clip_fraction = clip_mask.float().mean();

        let policy_loss_v = scalar(policy_loss.clone());
        let value_loss_v = scalar(value_loss.clone());
        let entropy_v = scalar(entropy);
        let approx_kl_v = scalar(approx_kl);
        let clip_fraction_v = scalar(clip_fraction);

        let grads = loss.backward();
        let grad_params = GradientsParams::from_grads(grads, &self.model);
        self.model = self.optimizer.step(
            self.config.learning_rate,
            self.model.clone(),
            grad_params,
        );

        PPOMetrics {
            policy_loss: policy_loss_v,
            value_loss: value_loss_v,
            entropy: entropy_v,
            approx_kl: approx_kl_v,
            clip_fraction: clip_fraction_v,
            steps: 1,
        }
    }

    /// Persist the learner as a record.
    pub fn record(&self) -> PPOLearnerRecord<B, M, O> {
        PPOLearnerRecord {
            model: self.model.clone().into_record(),
            optimizer: self.optimizer.to_record(),
        }
    }

    /// Restore the learner from a record.
    pub fn load_record(self, record: PPOLearnerRecord<B, M, O>) -> Self {
        Self {
            model: self.model.load_record(record.model),
            optimizer: self.optimizer.load_record(record.optimizer),
            config: self.config,
            _backend: PhantomData,
        }
    }
}

impl<B, M, O> OnPolicyLearner<B> for PPOLearner<B, M, O>
where
    B: AutodiffBackend,
    M: ContinuousActorCritic<B> + AutodiffModule<B> + 'static,
    M::Input: Clone + Batchable + SliceAccess<B> + Send + 'static,
    O: Optimizer<M, B> + 'static,
{
    type TrainContext = PPOTrainOutput<B>;
    type InnerPolicy = PPO<B, M>;
    type Record = PPOLearnerRecord<B, M, O>;

    fn gamma(&self) -> f32 {
        self.config.gamma
    }

    fn gae_lambda(&self) -> f32 {
        self.config.gae_lambda
    }

    fn bootstrap_value(
        &mut self,
        states: <Self::InnerPolicy as Policy<B>>::Observation,
    ) -> Tensor<B, 2> {
        self.model.forward(states).value.value
    }

    fn train_on_rollout(
        &mut self,
        rollout: LearnerRolloutBatch<B, Self::InnerPolicy>,
    ) -> RLTrainOutput<Self::TrainContext, <Self::InnerPolicy as Policy<B>>::PolicyState> {
        let device = rollout.advantages.device();
        let metrics = self.train(rollout);
        let item = Self::metrics_to_tensors(&metrics, &device);
        RLTrainOutput {
            policy: PPOState {
                model: self.model.clone(),
                _backend: PhantomData,
            },
            item,
        }
    }

    fn policy(&self) -> Self::InnerPolicy {
        PPO::new(self.model.clone())
    }

    fn update_policy(&mut self, update: Self::InnerPolicy) {
        self.model = update.model;
    }

    fn record(&self) -> Self::Record {
        PPOLearnerRecord {
            model: self.model.clone().into_record(),
            optimizer: self.optimizer.to_record(),
        }
    }

    fn load_record(self, record: Self::Record) -> Self {
        Self {
            model: self.model.load_record(record.model),
            optimizer: self.optimizer.load_record(record.optimizer),
            config: self.config,
            _backend: PhantomData,
        }
    }
}

/// PPO is on-policy and trains on full rollouts (see [`OnPolicyLearner`]). The
/// [`PolicyLearner`] impl is provided only so PPO can satisfy the trait bounds
/// required by [`RLComponentsTypes`](crate::policy::PolicyLearner) — the
/// `train` method must not be called directly. Use [`OnPolicyLearner::train_on_rollout`]
/// (typically via `OnPolicyStrategy` in `burn-train`) instead.
impl<B, M, O> PolicyLearner<B> for PPOLearner<B, M, O>
where
    B: AutodiffBackend,
    M: ContinuousActorCritic<B> + AutodiffModule<B> + 'static,
    M::Input: Clone + Batchable + SliceAccess<B> + Send + 'static,
    O: Optimizer<M, B> + 'static,
{
    type TrainContext = PPOTrainOutput<B>;
    type InnerPolicy = PPO<B, M>;
    type Record = PPOLearnerRecord<B, M, O>;

    fn train(
        &mut self,
        _input: LearnerTransitionBatch<B, Self::InnerPolicy>,
    ) -> RLTrainOutput<Self::TrainContext, <Self::InnerPolicy as Policy<B>>::PolicyState> {
        panic!(
            "PPOLearner is on-policy: use OnPolicyLearner::train_on_rollout (or `OnPolicyStrategy`) instead of PolicyLearner::train"
        );
    }

    fn policy(&self) -> Self::InnerPolicy {
        <Self as OnPolicyLearner<B>>::policy(self)
    }

    fn update_policy(&mut self, update: Self::InnerPolicy) {
        <Self as OnPolicyLearner<B>>::update_policy(self, update)
    }

    fn record(&self) -> Self::Record {
        <Self as OnPolicyLearner<B>>::record(self)
    }

    fn load_record(self, record: Self::Record) -> Self {
        <Self as OnPolicyLearner<B>>::load_record(self, record)
    }
}

fn scalar<B: Backend>(t: Tensor<B, 1>) -> f32 {
    t.into_data().to_vec::<f32>().unwrap()[0]
}

fn normalize<B: Backend>(advantages: Tensor<B, 2>) -> Tensor<B, 2> {
    let mean = advantages.clone().mean();
    let std = advantages.clone().var(0).sqrt();
    let normalized = (advantages - mean.unsqueeze()) / (std.add_scalar(1e-8_f32));
    normalized
}

// Suppress dead-code warnings for `ValueTensor` re-export shape (kept public for
// downstream model implementors).
#[allow(dead_code)]
fn _value_tensor_marker<B: Backend>(v: ValueTensor<B>) -> ValueTensor<B> {
    v
}
