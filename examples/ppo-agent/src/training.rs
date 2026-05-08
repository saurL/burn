use std::sync::Arc;

use burn::{
    grad_clipping::GradientClippingConfig,
    optim::AdamWConfig,
    record::CompactRecorder,
    rl::algorithm::{PPOConfig, PPOLearner},
    tensor::backend::AutodiffBackend,
    train::{
        OnPolicyConfig, OnPolicyStrategy, RLStrategies, RLTraining,
        metric::{CumulativeRewardMetric, EpisodeLengthMetric, LossMetric},
    },
};

use crate::{
    agent::{ActorCriticMlp, ActorCriticMlpConfig},
    env::LqrEnv,
};

static ARTIFACT_DIR: &str = "/tmp/burn-example-ppo-agent";

pub fn run<B: AutodiffBackend>(device: B::Device) {
    let model_config = ActorCriticMlpConfig {
        d_input: 2,
        d_action: 1,
        d_hidden: 64,
        log_std_init: 0.0,
    };
    let ppo_config = PPOConfig {
        gamma: 0.99,
        gae_lambda: 0.95,
        learning_rate: 3e-4,
        clip_range: 0.2,
        clip_range_vf: Some(0.2),
        vf_coef: 0.5,
        entropy_coef: 0.0,
        num_epochs: 10,
        minibatch_size: 64,
        normalize_advantages: true,
        shuffle: true,
    };
    let on_policy_config = OnPolicyConfig {
        num_envs: 4,
        autobatch_size: 4,
        rollout_size: 512,
        eval_interval: 4_000,
        eval_episodes: 5,
    };

    let model = ActorCriticMlp::<B>::new(&model_config, &device);
    let optimizer = AdamWConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Value(0.5)))
        .init();
    let agent = PPOLearner::new(model, optimizer, ppo_config);

    let strategy = OnPolicyStrategy::new(on_policy_config);

    let learner = RLTraining::new(ARTIFACT_DIR, LqrEnv::new)
        .metrics_train((LossMetric::new(),))
        .metrics_episode((EpisodeLengthMetric::new(), CumulativeRewardMetric::new()))
        .with_file_checkpointer(CompactRecorder::new())
        .num_steps(40_000)
        .with_learning_strategy(RLStrategies::Custom(Arc::new(strategy)))
        .summary();

    let _result = learner.launch(agent);
}
