use burn::rl::{Environment, StepResult};
use burn::{
    Tensor,
    prelude::Backend,
    rl::algorithm::ContinuousActionTensor,
    tensor::cast::ToElement,
};
use rand::random_range;

/// Observation of the toy LQR environment: `[pos, vel]`.
#[derive(Clone, Debug)]
pub struct LqrState {
    pub state: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct ObservationTensor<B: Backend> {
    pub state: Tensor<B, 2>,
}

impl<B: Backend> burn::rl::Batchable for ObservationTensor<B> {
    fn batch(value: Vec<Self>) -> Self {
        let tensors = value.into_iter().map(|v| v.state).collect();
        Self {
            state: Tensor::cat(tensors, 0),
        }
    }

    fn unbatch(self) -> Vec<Self> {
        self.state
            .split(1, 0)
            .into_iter()
            .map(|s| Self { state: s })
            .collect()
    }
}

impl<B: Backend> burn::rl::SliceAccess<B> for ObservationTensor<B> {
    fn zeros_like(sample: &Self, capacity: usize, device: &B::Device) -> Self {
        let dim = sample.state.dims()[1];
        Self {
            state: Tensor::zeros([capacity, dim], device),
        }
    }

    fn select(self, dim: usize, indices: Tensor<B, 1, burn::tensor::Int>) -> Self {
        Self {
            state: Tensor::select(self.state, dim, indices),
        }
    }

    fn slice_assign_inplace(&mut self, index: usize, value: Self) {
        self.state
            .inplace(|t| t.slice_assign(index..index + 1, value.state));
    }
}

impl<B: Backend> From<LqrState> for ObservationTensor<B> {
    fn from(s: LqrState) -> Self {
        Self {
            state: Tensor::<B, 1>::from_floats(s.state, &Default::default()).unsqueeze(),
        }
    }
}

/// Continuous action wrapper for the env: a scalar force.
#[derive(Clone, Debug)]
pub struct LqrAction {
    pub force: f32,
}

impl<B: Backend> From<ContinuousActionTensor<B>> for LqrAction {
    fn from(value: ContinuousActionTensor<B>) -> Self {
        let v = value.actions.into_data().to_vec::<f32>().unwrap();
        Self {
            force: v.first().copied().unwrap_or(0.0).to_f32(),
        }
    }
}

impl<B: Backend> From<LqrAction> for ContinuousActionTensor<B> {
    fn from(a: LqrAction) -> Self {
        Self {
            actions: Tensor::<B, 1>::from_floats([a.force], &Default::default()).unsqueeze(),
        }
    }
}

/// A 1D LQR-style continuous-control toy environment.
///
/// Dynamics: `vel <- vel + a*0.1`, `pos <- pos + vel`. Reward is
/// `-(pos^2 + 0.1*a^2)`. Episode ends after `MAX_STEPS` or `|pos| > 5`.
#[derive(Clone)]
pub struct LqrEnv {
    pos: f32,
    vel: f32,
    step_index: usize,
}

impl Default for LqrEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl LqrEnv {
    pub fn new() -> Self {
        let mut env = Self {
            pos: 0.0,
            vel: 0.0,
            step_index: 0,
        };
        env.reset();
        env
    }
}

impl Environment for LqrEnv {
    type State = LqrState;
    type Action = LqrAction;

    const MAX_STEPS: usize = 200;

    fn state(&self) -> Self::State {
        LqrState {
            state: [self.pos, self.vel],
        }
    }

    fn step(&mut self, action: Self::Action) -> StepResult<Self::State> {
        let a = action.force.clamp(-1.0, 1.0);
        self.vel += a * 0.1;
        self.pos += self.vel;
        self.step_index += 1;

        let reward = -(self.pos * self.pos + 0.1 * a * a);
        let out_of_bounds = self.pos.abs() > 5.0;

        StepResult {
            next_state: self.state(),
            reward: reward as f64,
            done: out_of_bounds,
            truncated: self.step_index >= Self::MAX_STEPS,
        }
    }

    fn reset(&mut self) {
        self.pos = random_range(-1.0..1.0);
        self.vel = 0.0;
        self.step_index = 0;
    }
}
