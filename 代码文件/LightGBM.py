# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import sys
import warnings

warnings.filterwarnings("ignore")


# === 后端选择 ===
if 'pydev_console' in sys.modules:
    matplotlib.use('Agg')
else:
    matplotlib.use('Agg')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# === 读取特征表 ===
features_df = pd.read_csv("train_features.csv", sep=",", encoding='utf-8', low_memory=False)
print("✅ 特征表加载完成:", features_df.shape)


# === 特征与目标列 ===
drop_cols = ['date', 'item_id', 'id_x', 'id_y']
target_col = 'qty_alipay'

feature_cols = [c for c in features_df.columns if c not in drop_cols + [target_col]]
X = features_df[feature_cols]
y = np.log1p(features_df[target_col])  # log 平滑


# === 时间序列划分 ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)


# === LightGBM 数据集 ===
lgb_train = lgb.Dataset(X_train, y_train)
lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)


# === LightGBM 参数 ===
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'seed': 42
}


# === 模型训练 ===
print("🚀 开始训练 LightGBM 模型 ...")
model = lgb.train(
    params,
    lgb_train,
    num_boost_round=1000,
    valid_sets=[lgb_train, lgb_val],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(50)
    ]
)


# === 验证集预测 ===
y_pred = np.expm1(model.predict(X_val, num_iteration=model.best_iteration))
y_true = np.expm1(y_val)


# === 合并验证集原始日期 ===
features_df['date'] = pd.to_datetime(features_df['date'])
valid_df = features_df.iloc[len(X_train):].copy()

valid_df['y_true'] = y_true
valid_df['y_pred'] = y_pred

threshold = np.percentile(y_true,99.98)
mask = y_true <= threshold
y_true_filtered = y_true[mask]
y_pred_filtered = y_pred[mask]

rmse_filtered = np.sqrt(mean_squared_error(y_true_filtered, y_pred_filtered))
mae_filtered = mean_absolute_error(y_true_filtered, y_pred_filtered)

print("\n📊 模型评估对比:")
print(f"指标 - RMSE: {rmse_filtered:.4f}, MAE: {mae_filtered:.4f}")

# === 按日期聚合：全国总仓总销量 ===
daily_sum = valid_df.groupby('date')[['y_true', 'y_pred']].sum().reset_index()


# === 画图（全日期范围） ===
plt.figure(figsize=(26, 6))

# —— 真实值（实线） ——
plt.plot(daily_sum['date'], daily_sum['y_true'], label='真实总销量', linewidth=2)

# —— 预测值（虚线） ——
plt.plot(daily_sum['date'], daily_sum['y_pred'], label='预测总销量', linewidth=2, linestyle='--')

plt.title("全国总仓总销量预测（全时间范围）", fontsize=16)
plt.xlabel("月份")
plt.ylabel("全国总仓总销量")


# === 仅在每月 1 日标注月份 ===
month_mask = daily_sum['date'].dt.day == 1
xticks = daily_sum['date'][month_mask]
xlabels = xticks.dt.strftime('%Y-%b')

plt.xticks(xticks, xlabels, fontsize=10, rotation=45)


plt.grid(True, linestyle='--', alpha=0.3)
plt.legend()
plt.tight_layout()

save_name = "全国总仓_全时间范围_总销量折线图.png"
plt.savefig(save_name, dpi=300)

print(f"📊 已生成图：{save_name}")

if matplotlib.get_backend() != 'Agg':
    plt.show()
