use std::collections::HashMap;
use std::marker::PhantomData;

use crate::ItemLazy;
use crate::metric::{Adaptor, LossInput};
use crate::{
    AgentEnvAsyncLoop, AgentEnvLoop, AsyncAgentEnvLoopConfig, EvaluationItem,
    EventProcessorTraining, MultiAgentEnvLoop, RLComponents, RLComponentsTypes, RLEvent,
    RLEventProcessorType, RLStrategy,
};
use burn_core::{self as burn};
use burn_core::Tensor as BurnTensor;
use burn_core::tensor::Transaction;
use burn_core::{config::Config, data::dataloader::Progress, prelude::Backend};
use burn_flex::Flex;
use burn_rl::algorithm::{PPOActionContext, PPOTrainOutput};
use burn_rl::{
    AsyncPolicy, OnPolicyActionContext, OnPolicyLearner, Policy, PolicyLearner, RolloutBuffer,
    SliceAccess,
};

impl ItemLazy for PPOActionContext {
    type ItemSync = PPOActionContext;
    fn sync(self) -> Self::ItemSync {
        self
    }
}

impl<B: Backend> ItemLazy for PPOTrainOutput<B> {
    type ItemSync = PPOTrainOutput<Flex>;

    fn sync(self) -> Self::ItemSync {
        let [policy_loss, value_loss, entropy] = Transaction::default()
            .register(self.policy_loss)
            .register(self.value_loss)
            .register(self.entropy)
            .execute()
            .try_into()
            .expect("Correct amount of tensor data");
        let device = &Default::default();
        PPOTrainOutput {
            policy_loss: BurnTensor::from_data(policy_loss, device),
            value_loss: BurnTensor::from_data(value_loss, device),
            entropy: BurnTensor::from_data(entropy, device),
        }
    }
}

impl<B: Backend> Adaptor<LossInput<B>> for PPOTrainOutput<B> {
    fn adapt(&self) -> LossInput<B> {
        LossInput::new(self.policy_loss.clone())
    }
}

/// Parameters of an on-policy training run.
///
/// `num_envs` environments are stepped concurrently. Every cycle, a rollout of
/// `rollout_size` total transitions (across all envs) is collected, GAE
/// advantages are computed using `gamma` / `gae_lambda` from the learner, and
/// the rollout is fed to [`OnPolicyLearner::train_on_rollout`].
#[derive(Config, Debug)]
pub struct OnPolicyConfig {
    /// Number of environments stepping concurrently for experience collection.
    #[config(default = 1)]
    pub num_envs: usize,
    /// Inference autobatch size. Must be `<= num_envs`.
    #[config(default = 1)]
    pub autobatch_size: usize,
    /// Total number of transitions collected per rollout (across all envs).
    #[config(default = 256)]
    pub rollout_size: usize,
    /// Number of environment steps between two evaluations.
    #[config(default = 10_000)]
    pub eval_interval: usize,
    /// Number of episodes to run for each evaluation.
    #[config(default = 1)]
    pub eval_episodes: usize,
}

/// On-policy reinforcement-learning strategy (PPO, A2C, ...).
///
/// Mirrors [`OffPolicyStrategy`](crate::OffPolicyStrategy) but instead of a
/// replay buffer, it builds per-env [`RolloutBuffer`]s, computes GAE and calls
/// [`OnPolicyLearner::train_on_rollout`] once per cycle.
pub struct OnPolicyStrategy<RLC: RLComponentsTypes> {
    config: OnPolicyConfig,
    _components: PhantomData<RLC>,
}

impl<RLC: RLComponentsTypes> OnPolicyStrategy<RLC> {
    /// Create a new on-policy strategy.
    pub fn new(config: OnPolicyConfig) -> Self {
        Self {
            config,
            _components: PhantomData,
        }
    }
}

impl<RLC> RLStrategy<RLC> for OnPolicyStrategy<RLC>
where
    RLC: RLComponentsTypes,
    RLC::PolicyObs: SliceAccess<RLC::Backend>,
    RLC::PolicyAction: SliceAccess<RLC::Backend>,
    RLC::ActionContext: OnPolicyActionContext,
    RLC::LearningAgent: OnPolicyLearner<
            RLC::Backend,
            TrainContext = <RLC::LearningAgent as PolicyLearner<RLC::Backend>>::TrainContext,
            InnerPolicy = <RLC::LearningAgent as PolicyLearner<RLC::Backend>>::InnerPolicy,
            Record = <RLC::LearningAgent as PolicyLearner<RLC::Backend>>::Record,
        >,
{
    fn train_loop(
        &self,
        training_components: RLComponents<RLC>,
        learner_agent: &mut RLC::LearningAgent,
        starting_epoch: usize,
        env_init: RLC::EnvInit,
    ) -> (RLC::Policy, RLEventProcessorType<RLC>) {
        let mut event_processor = training_components.event_processor;
        let mut checkpointer = training_components.checkpointer;
        let num_steps_total = training_components.num_steps;

        let mut env_runner = MultiAgentEnvLoop::<Flex, RLC>::new(
            self.config.num_envs,
            env_init.clone(),
            AsyncPolicy::new(
                self.config.num_envs.min(self.config.autobatch_size),
                <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::policy(learner_agent),
            ),
            false,
            false,
            &Default::default(),
        );
        let runner_config = AsyncAgentEnvLoopConfig {
            eval: true,
            deterministic: true,
            id: 0,
        };
        let mut env_runner_valid = AgentEnvAsyncLoop::<Flex, RLC>::new(
            env_init,
            AsyncPolicy::new(
                1,
                <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::policy(learner_agent),
            ),
            runner_config,
            &Default::default(),
            None,
            None,
        );

        let device: burn_core::tensor::Device<RLC::Backend> = Default::default();

        let mut valid_next = self.config.eval_interval + starting_epoch - 1;
        let mut progress = Progress {
            items_processed: starting_epoch,
            items_total: num_steps_total,
        };

        while progress.items_processed < num_steps_total {
            if training_components.interrupter.should_stop() {
                let reason = training_components
                    .interrupter
                    .get_message()
                    .unwrap_or(String::from("Reason unknown"));
                log::info!("Training interrupted: {reason}");
                break;
            }

            let previous_steps = progress.items_processed;
            let items = env_runner.run_steps(
                self.config.rollout_size,
                &mut event_processor,
                &training_components.interrupter,
                &mut progress,
            );

            // Group steps by env_id to build per-env rollouts.
            let mut per_env: HashMap<usize, Vec<_>> = HashMap::new();
            for ts in items.into_iter() {
                per_env.entry(ts.env_id).or_default().push(ts);
            }

            let mut combined: Option<
                burn_rl::RolloutBatch<RLC::Backend, RLC::PolicyObs, RLC::PolicyAction>,
            > = None;

            for (_env_id, steps) in per_env.into_iter() {
                if steps.is_empty() {
                    continue;
                }
                let mut buffer = RolloutBuffer::<RLC::Backend, RLC::PolicyObs, RLC::PolicyAction>::with_capacity(
                    steps.len(),
                    &device,
                );

                let last_step_idx = steps.len() - 1;
                let last_done = steps[last_step_idx].done;
                let last_next_state = steps[last_step_idx].transition.next_state.clone();

                for ts in steps.into_iter() {
                    let t = ts.transition;
                    let state: RLC::PolicyObs = t.state.into();
                    let action: RLC::PolicyAction = t.action.into();
                    let reward = t.reward.to_data().to_vec::<f32>().unwrap()[0];
                    let done = t.done.to_data().to_vec::<f32>().unwrap()[0] > 0.5;
                    let log_prob = ts.action_context.log_prob();
                    let value = ts.action_context.value();
                    buffer.push(state, action, log_prob, value, reward, done);
                }

                let last_value = if last_done {
                    0.0
                } else {
                    let next_obs: RLC::PolicyObs = last_next_state.into();
                    let v_tensor = <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::bootstrap_value(
                        learner_agent,
                        next_obs,
                    );
                    v_tensor.to_data().to_vec::<f32>().unwrap()[0]
                };

                let gamma = <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::gamma(learner_agent);
                let gae_lambda =
                    <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::gae_lambda(learner_agent);

                let batch = buffer.finalize(last_value, gamma, gae_lambda);
                combined = Some(merge(combined, batch));
            }

            if let Some(rollout) = combined {
                let train_item =
                    <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::train_on_rollout(
                        learner_agent,
                        rollout,
                    );
                env_runner.update_policy(train_item.policy);
                event_processor.process_train(RLEvent::TrainStep(EvaluationItem::new(
                    train_item.item,
                    progress.clone(),
                    None,
                )));
            }

            if valid_next > previous_steps && valid_next <= progress.items_processed {
                env_runner_valid.update_policy(
                    <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::policy(learner_agent)
                        .state(),
                );
                env_runner_valid.run_episodes(
                    self.config.eval_episodes,
                    &mut event_processor,
                    &training_components.interrupter,
                    &mut progress,
                );

                if let Some(checkpointer) = &mut checkpointer {
                    checkpointer.checkpoint(
                        &env_runner.policy(),
                        learner_agent,
                        valid_next,
                        &training_components.event_store,
                    );
                }

                valid_next += self.config.eval_interval;
            }
        }

        (
            <RLC::LearningAgent as OnPolicyLearner<RLC::Backend>>::policy(learner_agent),
            event_processor,
        )
    }
}

/// Concatenate two rollout batches along the batch dimension.
fn merge<B, S, A>(
    first: Option<burn_rl::RolloutBatch<B, S, A>>,
    second: burn_rl::RolloutBatch<B, S, A>,
) -> burn_rl::RolloutBatch<B, S, A>
where
    B: burn_core::tensor::backend::AutodiffBackend,
    S: SliceAccess<B> + burn_rl::Batchable,
    A: SliceAccess<B> + burn_rl::Batchable,
{
    use burn_core::Tensor;
    match first {
        None => second,
        Some(a) => burn_rl::RolloutBatch {
            states: S::batch(vec![a.states, second.states]),
            actions: A::batch(vec![a.actions, second.actions]),
            old_log_probs: Tensor::cat(vec![a.old_log_probs, second.old_log_probs], 0),
            advantages: Tensor::cat(vec![a.advantages, second.advantages], 0),
            returns: Tensor::cat(vec![a.returns, second.returns], 0),
            old_values: Tensor::cat(vec![a.old_values, second.old_values], 0),
        },
    }
}
