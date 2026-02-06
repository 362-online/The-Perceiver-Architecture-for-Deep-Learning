"""
通过运用跑好的最佳模型对数据进行预测与可视化分析
author：殷慧明
contact information:3427419802@qq.com
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.src.applications.densenet import layers
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------- 路径与常量 ----------------------
MODEL_H5 = "perceiver_model_final/perceiver_best.h5"
SCALER_CSV = "perceiver_model_final/scaler_info.csv"
PRED_CSV = "perceiver_model_final/predictions.csv"
EVAL_CSV = "perceiver_model_final/evaluation_metrics.csv"  # 保存评估指标
CSV_PATH = "train_features.csv"

# ---------------------- 自定义 LatentLayer ----------------------
class LatentLayer(layers.Layer):
    def __init__(self, num_latents, latent_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_latents = int(num_latents)
        self.latent_dim = int(latent_dim)

    def build(self, input_shape):
        self.latents = self.add_weight(
            name='latents_var',
            shape=(self.num_latents, self.latent_dim),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        lat = tf.broadcast_to(tf.expand_dims(self.latents, 0), [batch_size, self.num_latents, self.latent_dim])
        return lat

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'num_latents': self.num_latents, 'latent_dim': self.latent_dim})
        return cfg

# ---------------------- 加载模型 ----------------------
best_model = keras.models.load_model(MODEL_H5, custom_objects={'LatentLayer': LatentLayer})

# ---------------------- 加载测试数据 ----------------------
df_test = pd.read_csv(CSV_PATH, encoding='utf-8', low_memory=False)

# 类别 embedding
cat_cols = ['item_id', 'cate_level_id', 'supplier_id']
for col in cat_cols:
    if col in df_test.columns:
        df_test[col] = df_test[col].astype('category').cat.codes

# 时间 one-hot
for col in ['day_of_week', 'month']:
    if col in df_test.columns:
        df_test = pd.concat([df_test, pd.get_dummies(df_test[col], prefix=col)], axis=1)

# 滞后 log1p
for col in ['lag_1', 'lag_7', 'lag_14']:
    if col in df_test.columns:
        df_test[col] = np.log1p(df_test[col])

# 特征
drop_cols = ['date', 'item_id', 'id_x', 'id_y']
target_col = 'qty_alipay'
feature_cols = [c for c in df_test.columns if c not in drop_cols + [target_col]]
feature_cols = feature_cols[:65]

X_test = df_test[feature_cols].fillna(0).values

# ---------------------- 加载Scaler信息 ----------------------
scaler = pd.read_csv(SCALER_CSV)
scaler_center = np.array(scaler['median'])
scaler_scale = np.array(scaler['scale'])

X_test_scaled = (X_test - scaler_center) / scaler_scale
X_test_scaled = X_test_scaled.astype(np.float32)

# ---------------------- 预测 ----------------------
y_pred_log = best_model.predict(X_test_scaled, batch_size=64).reshape(-1)
y_pred = np.expm1(y_pred_log)

y_true_log = np.log1p(df_test[target_col].values)
y_true = np.expm1(y_true_log)

# ---------------------- 保存预测结果 ----------------------
df_pred = pd.DataFrame({
    'y_true': y_true,
    'y_pred': y_pred,
    'abs_error': np.abs(y_true - y_pred),
    'rel_error': np.abs(y_true - y_pred) / (y_true + 1e-9)
})
df_pred.to_csv(PRED_CSV, index=False, encoding='utf-8-sig')
print("预测结果已保存：", PRED_CSV)

# ---------------------- 计算评估指标 ----------------------
epsilon = 1e-9  # 避免除零

# RMSE、MAE、R²: 去掉最小5%和最大5%的高低值
lower = np.percentile(y_true, 5)
upper = np.percentile(y_true, 95)
mask = (y_true >= lower) & (y_true <= upper)

y_true_filtered = y_true[mask].astype(float)
y_pred_filtered = y_pred[mask].astype(float)

rmse_val = np.sqrt(mean_squared_error(y_true_filtered, y_pred_filtered))
mae_val = mean_absolute_error(y_true_filtered, y_pred_filtered)
r2_val = r2_score(y_true_filtered, y_pred_filtered)

# MAPE: 去掉极小值(y_true <= 1)和极大值(y_true >= 95%分位)
lower_mape = 1  # 极小值阈值
upper_mape = np.percentile(y_true, 95)  # 高值阈值
mask_mape = (y_true > lower_mape) & (y_true < upper_mape)

y_true_mape = y_true[mask_mape]
y_pred_mape = y_pred[mask_mape]

mape_val = np.mean(np.abs((y_true_mape - y_pred_mape) / (y_true_mape + epsilon))) * 100

print("RMSE:", rmse_val)
print("MAE:", mae_val)
print("MAPE (%):", mape_val)
print("R2:", r2_val)

# 保存指标
eval_df = pd.DataFrame({
    'Metric': ['RMSE', 'MAE', 'MAPE (%)', 'R2'],
    'Value': [rmse_val, mae_val, mape_val, r2_val]
})
eval_df.to_csv(EVAL_CSV, index=False, encoding='utf-8-sig')
print("评估指标已保存：", EVAL_CSV)



eval_df = pd.DataFrame({
    'Metric': ['RMSE', 'MAE', 'MAPE (%)', 'R2'],
    'Value': [rmse_val, mae_val, mape_val, r2_val]
})
eval_df.to_csv(EVAL_CSV, index=False, encoding='utf-8-sig')
print("评估指标已保存：", EVAL_CSV)

# ---------------------- 可视化 ----------------------
# 图1：实际 vs 预测（线图）
plt.figure(figsize=(20, 6))
plt.plot(y_true[:500], label='Actual', color='b', linestyle='-')
plt.plot(y_pred[:500], label='Predicted', color='r', linestyle='--')
plt.title('Actual vs Predicted (First 300 samples)')
plt.xlabel('Sample Index')
plt.ylabel('qty_alipay')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('perceiver_model_final/actual_vs_predicted_300_samples.png')

# ---------------------- 按日期聚合 ----------------------
df_test['y_pred'] = y_pred
df_test['y_true'] = y_true

# 将日期列转成datetime
df_test['date'] = pd.to_datetime(df_test['date'])

# 按日期聚合总销量
daily_df = df_test.groupby('date')[['y_true', 'y_pred']].sum().reset_index()

# ---------------------- 可视化（按日期总销量） ----------------------
plt.figure(figsize=(20, 6))
plt.plot(daily_df['date'], daily_df['y_true'], label='Actual Total Sales', color='b', linestyle='-')
plt.plot(daily_df['date'], daily_df['y_pred'], label='Predicted Total Sales', color='r', linestyle='--')
plt.title('Daily Total Sales: Actual vs Predicted')
plt.xlabel('Date')
plt.ylabel('Total qty_alipay')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('perceiver_model_final/actual_vs_predicted_daily_total_sales.png')
plt.close()
print("按日期总销量可视化已保存：perceiver_model_final/actual_vs_predicted_daily_total_sales.png")
