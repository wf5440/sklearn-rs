use sklearn_rs::linear_model::LinearRegression;
use sklearn_rs::base::Estimator;
use sklearn_rs::Predictor;
use sklearn_rs::metrics::{mean_squared_error, r2_score, mean_absolute_error};
use ndarray::array;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== sklearn-rs 线性回归演示 ===");
    
    let x = array![
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 2.0],
        [2.0, 3.0]
    ];
    let y = array![6.0, 9.0, 11.0, 14.0];
    
    println!("特征数据 x:");
    println!("{:?}", x);
    println!("目标值 y: {:?}", y);
    
    println!("\n训练线性回归模型...");
    let regressor = LinearRegression::default();
    let model = regressor.fit(&x, &y)?;
    
    println!("训练完成!");
    println!("系数: {:?}", model.coefficients);
    println!("截距: {:.4}", model.intercept);
    
    println!("\n进行预测...");
    let predictions = model.predict(&x)?;
    println!("预测结果: {:?}", predictions);
    
    let mse = mean_squared_error(&y, &predictions)?;
    let mae = mean_absolute_error(&y, &predictions)?;
    let r2 = r2_score(&y, &predictions)?;
    
    println!("\n模型评估:");
    println!("均方误差 (MSE): {:.4}", mse);
    println!("平均绝对误差 (MAE): {:.4}", mae);
    println!("R² 分数: {:.4}", r2);
    
    println!("\n对新数据进行预测:");
    let new_x = array![[3.0, 4.0], [1.5, 2.5]];
    let new_predictions = model.predict(&new_x)?;
    
    for (i, &pred) in new_predictions.iter().enumerate() {
        println!("样本 {}: 预测值 = {:.4}", i, pred);
    }
    
    Ok(())
}