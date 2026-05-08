//! Self-contained PPO example built on `burn-rl` + `burn-train::OnPolicyStrategy`.
//!
//! Trains a 1-D continuous LQR-style controller. The environment is defined
//! locally (no external gym dependency) so the example works from a clean
//! checkout.
pub mod agent;
pub mod env;
pub mod training;
