#![recursion_limit = "256"]
mod data;
mod inference;
mod model;
mod training;

use crate::{model::ModelConfig, training::TrainingConfig};
use burn::{
    backend::{Autodiff, Wgpu},
    data::dataset::Dataset,
    optim::AdamConfig,
};
use std::path::PathBuf;

fn main() {
    type Backend = Wgpu<f32, i32>;

    let device = burn::backend::wgpu::WgpuDevice::default();
    let artifact_dir = PathBuf::from_iter([".", "train-artifacts", "mnist"]);

    // check args for train or infer
    let args: Vec<String> = std::env::args().collect();

    match (args.get(1).map(|arg| arg.as_str()), args.get(2)) {
        (Some("train"), _) => {
            type AutodiffBackend = Autodiff<Backend>;
            crate::training::train::<AutodiffBackend>(
                &artifact_dir,
                TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
                device,
            );
        }
        (Some("infer"), Some(arg)) => {
            let index = arg
                .parse::<usize>()
                .expect("The second parameter should be a number");
            // Infer the model
            inference::infer::<Backend>(
                &artifact_dir,
                device,
                burn::data::dataset::vision::MnistDataset::test()
                    .get(index)
                    .unwrap(),
            );
        }
        (Some("print"), _) => {
            // Print the model
            let device = Default::default();
            let model = ModelConfig::new(10, 512).init::<Backend>(&device);
            println!("{model}");
        }
        _ => println!("Usage: mnist <train|infer|print>"),
    }
}
