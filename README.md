# Burn Datasets

Rust librarys integrating [DuckDB](https://duckdb.org/) and [Hugging Face Datasets](https://huggingface.co/docs/datasets) for seamless data management and loading with the [Burn](https://burn.dev/) AI framework.

## Features

- Efficient dataset storage and querying with DuckDB
- Query, filter and manipulate Hugging Face datasets with SQL in duckdb
- Use as a dataset for use with the Burn deep learning framework

## Getting Started

Add to your `Cargo.toml`:

```toml
[dependencies]
burn-huggingface = "0.1"
```

## Usage

```rust
use burn_huggingface::{DuckDBDatasetBuilder, HFDataset};

fn main() {
    // Open a new DuckDB database as a dataset
    let dataset = DuckDBDatasetBuilder::new(|r| r.get::<_, String>("img"))
        .file("mnist.db3")
        .unwrap();

    // Load the mnist dataset from Hugging Face
    let config = huggingface::HuggingfaceConfig::new("ylecun", "mnist", "mnist/train");
    config.load(&dataset).unwrap();
}
```

## Acknowledgements

- [DuckDB](https://duckdb.org/)
- [Trauma Download Manager](https://github.com/rgreinho/trauma)
- [Burn](https://burn.dev/)
