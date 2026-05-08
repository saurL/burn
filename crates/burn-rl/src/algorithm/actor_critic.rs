use burn_core::{
    Tensor,
    module::Module,
    prelude::{Backend, Int},
    tensor::Distribution,
};

use crate::{Batchable, SliceAccess};

const LOG_2PI: f32 = 1.837_877_1; // ln(2 * PI)
const LOG_STD_MIN: f32 = -20.0;
const LOG_STD_MAX: f32 = 2.0;

/// A continuous action `[batch, action_dim]`, used by Gaussian policies.
#[derive(Clone, Debug)]
pub struct ContinuousActionTensor<B: Backend> {
    /// The actions, shape `[batch, action_dim]`.
    pub actions: Tensor<B, 2>,
}

impl<B: Backend> Batchable for ContinuousActionTensor<B> {
    fn batch(value: Vec<Self>) -> Self {
        let tensors = value.into_iter().map(|v| v.actions).collect();
        Self {
            actions: Tensor::cat(tensors, 0),
        }
    }

    fn unbatch(self) -> Vec<Self> {
        self.actions
            .split(1, 0)
            .into_iter()
            .map(|a| Self { actions: a })
            .collect()
    }
}

impl<B: Backend> SliceAccess<B> for ContinuousActionTensor<B> {
    fn zeros_like(sample: &Self, capacity: usize, device: &B::Device) -> Self {
        let action_dim = sample.actions.dims()[1];
        Self {
            actions: Tensor::zeros([capacity, action_dim], device),
        }
    }

    fn select(self, dim: usize, indices: Tensor<B, 1, Int>) -> Self {
        Self {
            actions: Tensor::select(self.actions, dim, indices),
        }
    }

    fn slice_assign_inplace(&mut self, index: usize, value: Self) {
        self.actions
            .inplace(|t| t.slice_assign(index..index + 1, value.actions));
    }
}

/// A scalar value estimate `[batch, 1]`, output by the critic.
#[derive(Clone, Debug)]
pub struct ValueTensor<B: Backend> {
    /// The value estimate, shape `[batch, 1]`.
    pub value: Tensor<B, 2>,
}

impl<B: Backend> Batchable for ValueTensor<B> {
    fn batch(value: Vec<Self>) -> Self {
        let tensors = value.into_iter().map(|v| v.value).collect();
        Self {
            value: Tensor::cat(tensors, 0),
        }
    }

    fn unbatch(self) -> Vec<Self> {
        self.value
            .split(1, 0)
            .into_iter()
            .map(|v| Self { value: v })
            .collect()
    }
}

/// A diagonal Gaussian distribution parameterized by `mean` and `log_std`.
///
/// Tensors are `[batch, action_dim]`. `log_std` is clipped during construction
/// to keep the variance numerically stable.
#[derive(Clone, Debug)]
pub struct GaussianDistribution<B: Backend> {
    /// Mean of the distribution, shape `[batch, action_dim]`.
    pub mean: Tensor<B, 2>,
    /// Log standard deviation, shape `[batch, action_dim]`.
    pub log_std: Tensor<B, 2>,
}

impl<B: Backend> GaussianDistribution<B> {
    /// Build a distribution, clipping `log_std` to `[LOG_STD_MIN, LOG_STD_MAX]`.
    pub fn new(mean: Tensor<B, 2>, log_std: Tensor<B, 2>) -> Self {
        Self {
            mean,
            log_std: log_std.clamp(LOG_STD_MIN, LOG_STD_MAX),
        }
    }

    /// Standard deviation tensor.
    pub fn std(&self) -> Tensor<B, 2> {
        self.log_std.clone().exp()
    }

    /// Sample an action via the reparameterization trick: `mu + sigma * eps`.
    pub fn sample(&self) -> Tensor<B, 2> {
        let device = self.mean.device();
        let shape = self.mean.shape();
        let eps = Tensor::random(shape, Distribution::Normal(0.0, 1.0), &device);
        self.mean.clone() + self.std() * eps
    }

    /// Deterministic action (the mean).
    pub fn deterministic(&self) -> Tensor<B, 2> {
        self.mean.clone()
    }

    /// Sum of per-dimension log-probabilities for `action`. Output is `[batch, 1]`.
    pub fn log_prob(&self, action: Tensor<B, 2>) -> Tensor<B, 2> {
        let std = self.std();
        let z = (action - self.mean.clone()) / std;
        let log_prob = z.powi_scalar(2).mul_scalar(-0.5_f32)
            - self.log_std.clone()
            - 0.5_f32 * LOG_2PI;
        log_prob.sum_dim(1)
    }

    /// Differential entropy of a diagonal Gaussian, summed across dims. `[batch, 1]`.
    pub fn entropy(&self) -> Tensor<B, 2> {
        let entropy = self.log_std.clone() + 0.5_f32 * (LOG_2PI + 1.0);
        entropy.sum_dim(1)
    }
}

impl<B: Backend> Batchable for GaussianDistribution<B> {
    fn batch(value: Vec<Self>) -> Self {
        let means = value.iter().map(|v| v.mean.clone()).collect();
        let log_stds = value.into_iter().map(|v| v.log_std).collect();
        Self {
            mean: Tensor::cat(means, 0),
            log_std: Tensor::cat(log_stds, 0),
        }
    }

    fn unbatch(self) -> Vec<Self> {
        let means = self.mean.split(1, 0);
        let log_stds = self.log_std.split(1, 0);
        means
            .into_iter()
            .zip(log_stds)
            .map(|(mean, log_std)| Self { mean, log_std })
            .collect()
    }
}

/// Joint output of a continuous-action actor-critic forward pass.
#[derive(Clone, Debug)]
pub struct ActorCriticOutput<B: Backend> {
    /// The action distribution produced by the actor head.
    pub dist: GaussianDistribution<B>,
    /// The value estimate produced by the critic head.
    pub value: ValueTensor<B>,
}

/// Trait for a continuous-action actor-critic model.
///
/// Implementors define how observations are transformed into a Gaussian
/// action distribution and a state value. Used as the underlying model for
/// [PPO](super::PPO) and other on-policy actor-critic methods.
pub trait ContinuousActorCritic<B: Backend>: Module<B> {
    /// The observation type, expected to be batchable.
    type Input: Clone + Send + Batchable;

    /// Forward pass returning the action distribution and value.
    fn forward(&self, input: Self::Input) -> ActorCriticOutput<B>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestBackend;
    use burn_core::tensor::Device;

    fn device() -> Device<TestBackend> {
        Default::default()
    }

    #[test]
    fn gaussian_log_prob_at_mean_matches_formula() {
        // For action = mean, log p(x) = -log(sigma) - 0.5 * log(2*pi), summed over action dims.
        let dev = device();
        let mean = Tensor::<TestBackend, 2>::zeros([1, 2], &dev);
        let log_std = Tensor::<TestBackend, 2>::zeros([1, 2], &dev); // std = 1
        let dist = GaussianDistribution::new(mean.clone(), log_std);

        let log_prob = dist.log_prob(mean).into_data().to_vec::<f32>().unwrap();
        let expected = -0.5_f32 * (LOG_2PI) * 2.0;
        assert!((log_prob[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn gaussian_entropy_increases_with_log_std() {
        let dev = device();
        let mean = Tensor::<TestBackend, 2>::zeros([1, 1], &dev);
        let small = GaussianDistribution::new(
            mean.clone(),
            Tensor::<TestBackend, 2>::from_data([[-1.0f32]], &dev),
        );
        let big = GaussianDistribution::new(
            mean,
            Tensor::<TestBackend, 2>::from_data([[1.0f32]], &dev),
        );
        let small_h = small.entropy().into_data().to_vec::<f32>().unwrap()[0];
        let big_h = big.entropy().into_data().to_vec::<f32>().unwrap()[0];
        assert!(big_h > small_h);
    }

    #[test]
    fn gaussian_sample_has_correct_shape() {
        let dev = device();
        let mean = Tensor::<TestBackend, 2>::zeros([3, 4], &dev);
        let log_std = Tensor::<TestBackend, 2>::zeros([3, 4], &dev);
        let dist = GaussianDistribution::new(mean, log_std);
        let sample = dist.sample();
        assert_eq!(sample.dims(), [3, 4]);
    }
}
