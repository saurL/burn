use burn::module::Module;
use burn::nn;
use burn::prelude::Backend;
use burn::rl::algorithm::{
    ActorCriticOutput, ContinuousActorCritic, GaussianDistribution, ValueTensor,
};
use burn::tensor::Tensor;
use burn::{
    config::Config,
    module::{Param, ParamId},
};

use crate::env::ObservationTensor;

/// MLP actor-critic for continuous control with state-independent diagonal
/// covariance. Layout follows common SB3-style PPO defaults: shared trunk,
/// separate actor mean / value heads, learnable `log_std`.
#[derive(Config, Debug)]
pub struct ActorCriticMlpConfig {
    /// Observation dimension.
    pub d_input: usize,
    /// Action dimension.
    pub d_action: usize,
    /// Hidden dimension of the trunk.
    #[config(default = 64)]
    pub d_hidden: usize,
    /// Initial value for `log_std` (state-independent).
    #[config(default = 0.0)]
    pub log_std_init: f32,
}

#[derive(Module, Debug)]
pub struct ActorCriticMlp<B: Backend> {
    trunk1: nn::Linear<B>,
    trunk2: nn::Linear<B>,
    actor_mean: nn::Linear<B>,
    critic: nn::Linear<B>,
    log_std: Param<Tensor<B, 1>>,
    activation: nn::Tanh,
}

impl<B: Backend> ActorCriticMlp<B> {
    pub fn new(config: &ActorCriticMlpConfig, device: &B::Device) -> Self {
        let trunk1 = nn::LinearConfig::new(config.d_input, config.d_hidden).init(device);
        let trunk2 = nn::LinearConfig::new(config.d_hidden, config.d_hidden).init(device);
        let actor_mean = nn::LinearConfig::new(config.d_hidden, config.d_action).init(device);
        let critic = nn::LinearConfig::new(config.d_hidden, 1).init(device);
        let log_std = Param::initialized(
            ParamId::new(),
            Tensor::<B, 1>::from_floats(
                vec![config.log_std_init; config.d_action].as_slice(),
                device,
            ),
        );
        Self {
            trunk1,
            trunk2,
            actor_mean,
            critic,
            log_std,
            activation: nn::Tanh::new(),
        }
    }
}

impl<B: Backend> ContinuousActorCritic<B> for ActorCriticMlp<B> {
    type Input = ObservationTensor<B>;

    fn forward(&self, input: Self::Input) -> ActorCriticOutput<B> {
        let x = self.trunk1.forward(input.state);
        let x = self.activation.forward(x);
        let x = self.trunk2.forward(x);
        let x = self.activation.forward(x);

        let mean = self.actor_mean.forward(x.clone());
        let value = self.critic.forward(x);

        let batch = mean.dims()[0];
        let action_dim = mean.dims()[1];
        let log_std = self
            .log_std
            .val()
            .unsqueeze::<2>()
            .expand([batch, action_dim]);

        ActorCriticOutput {
            dist: GaussianDistribution::new(mean, log_std),
            value: ValueTensor { value },
        }
    }
}
