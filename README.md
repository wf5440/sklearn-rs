# sklearn-rs

[![Crates.io](https://img.shields.io/crates/v/sklearn-rs.svg)](https://crates.io/crates/sklearn-rs)
[![Documentation](https://docs.rs/sklearn-rs/badge.svg)](https://docs.rs/sklearn-rs)

A scikit-learn inspired machine learning library in Rust.

## Features

- Linear Regression
- Evaluation Metrics (MSE, MAE, R²)
- Type-safe API
- Comprehensive error handling

## Quick Start

```toml
[dependencies]
sklearn-rs = "0.1.0"

use sklearn_rs::{LinearRegression, Estimator, Predictor};
use ndarray::array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = array![[1.0], [2.0], [3.0]];
    let y = array![2.0, 4.0, 6.0];
    
    let model = LinearRegression::default().fit(&x, &y)?;
    let predictions = model.predict(&x)?;
    
    println!("Predictions: {:?}", predictions);
    Ok(())
}
License
MIT


