"""
通过运用跑好的最佳模型预测未来两周数据
author：殷慧明
contact information:3427419802@qq.com
"""
import os
import numpy as np
import pandas as pd
from datetime import timedelta
import tensorflow as tf
from tensorflow import keras
from keras import layers
import matplotlib.pyplot as plt
import warnings

from variey import df_test

warnings.filterwarnings("ignore")

# ---------------------- 路径与常量 ----------------------
MODEL_H5 = "perceiver_model_final/perceiver_best.h5"
SCALER_CSV = "perceiver_model_final/scaler_info.csv"
CSV_PATH = "train_features.csv"
FUTURE_PRED_CSV = "perceiver_model_final/future_2weeks_pred.csv"
FUTURE_TOTAL_CSV = "perceiver_model_final/future_2weeks_total_pred.csv"
PLOT_PNG = "perceiver_model_final/future_2weeks_total.png"

# ---------------------- 自定义 LatentLayer（与训练时一致）----------------------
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
        return tf.broadcast_to(tf.expand_dims(self.latents, 0),
                               [batch_size, self.num_latents, self.latent_dim])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'num_latents': self.num_latents, 'latent_dim': self.latent_dim})
        return cfg

# ---------------------- 加载数据 ----------------------
print("加载训练数据和 scaler ...")
df = pd.read_csv(CSV_PATH, encoding='utf-8', low_memory=False)
df['date'] = pd.to_datetime(df['date'])

# 尽量保留原始 qty_alipay 列用于 history（必须存在）
if 'qty_alipay' not in df.columns:
    raise ValueError("train_features.csv 中缺少目标列 qty_alipay，请检查输入文件。")

# ---------------------- 读取 scaler_info 并确定 feature 顺序 ----------------------
scaler = pd.read_csv(SCALER_CSV)
# scaler 的第一列应是 feature 名称，第二列为 center/median，第三列为 scale
if scaler.shape[1] < 3:
    raise ValueError("scaler_info.csv 格式不正确，请保证至少三列：feature, median/center, scale/std")

scaler_features = scaler.iloc[:,0].astype(str).tolist()
scaler_center = scaler.iloc[:,1].values.astype(float)
scaler_scale = scaler.iloc[:,2].values.astype(float)

print(f"加载 scaler features: 共 {len(scaler_features)} 个特征（取前 65 用于模型）。")

# ---------------------- 目标特征列（按照 scaler 顺序），保持 65 个 ----------------------
FEATURE_COUNT = 65
feature_cols = scaler_features[:FEATURE_COUNT]  # 使用 scaler 里前 65 个特征，保证顺序一致
print("使用的 feature_cols（前 65）示例前 10 项：", feature_cols[:10])

# ---------------------- 基础特征处理（训练时相同操作）----------------------
# 类别编码（在训练时你是用 df.astype('category').cat.codes）
cat_cols = ['item_id', 'cate_level_id', 'supplier_id']
for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].astype('category').cat.codes
    else:
        raise ValueError(f"训练数据缺少必要类别列: {col}")

# 时间 one-hot：我们需要保证有 day_of_week_0..6 和 month_1..12 或类似名（scaler 中使用的列名）
df['day_of_week'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month

# 显式生成 day_of_week_0..6 和 month_1..12 列（训练集与未来需一致）
for i in range(7):
    col = f"day_of_week_{i}"
    df[col] = (df['day_of_week'] == i).astype(int)
for m in range(1,13):
    col = f"month_{m}"
    df[col] = (df['month'] == m).astype(int)

# 如果训练数据有 is_weekend/is_holiday 列，保留；否则自动生成 is_weekend
if 'is_weekend' not in df.columns:
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
if 'is_holiday' not in df.columns:
    # 训练数据没有节假日标注时填 0；后续补全用去年值或 0
    df['is_holiday'] = 0

# ---------------------- 生成未来日期和 future 表 ----------------------
last_date = df['date'].max()
future_dates = [last_date + timedelta(days=i) for i in range(1, 15)]  # 14 天
items = df['item_id'].unique()

future_rows = []
for d in future_dates:
    for item in items:
        # 取该商品最近一条记录作为 base（获取 cate_level_id, supplier_id 等）
        base = df[df['item_id'] == item].iloc[-1]
        row = {
            'date': d,
            'item_id': item,
            'cate_level_id': base['cate_level_id'],
            'supplier_id': base['supplier_id']
        }
        future_rows.append(row)
df_future = pd.DataFrame(future_rows)
df_future['date'] = pd.to_datetime(df_future['date'])

# ---------------------- 未来 time one-hot（保证列名一致）----------------------
df_future['day_of_week'] = df_future['date'].dt.dayofweek
df_future['month'] = df_future['date'].dt.month
for i in range(7):
    col = f"day_of_week_{i}"
    df_future[col] = (df_future['day_of_week'] == i).astype(int)
for m in range(1,13):
    col = f"month_{m}"
    df_future[col] = (df_future['month'] == m).astype(int)

# is_weekend / is_holiday 填充（优先取 base 中的 is_weekend/is_holiday，如无则用计算或 0）
if 'is_weekend' in df.columns:
    # 将训练集中该商品最后一条 is_weekend 取过来作为基线
    df_future = df_future.merge(
        df.groupby('item_id')['is_weekend'].last().rename('is_weekend'),
        on='item_id', how='left'
    )
else:
    df_future['is_weekend'] = (df_future['day_of_week'] >= 5).astype(int)

if 'is_holiday' in df.columns:
    df_future = df_future.merge(
        df.groupby('item_id')['is_holiday'].last().rename('is_holiday'),
        on='item_id', how='left'
    )
else:
    df_future['is_holiday'] = 0

# ---------------------- 确保未来表含有 scaler 要求的所有特征（先填 NaN）----------------------
for col in feature_cols:
    if col not in df_future.columns:
        df_future[col] = np.nan

# ---------------------- 定义用去年同日补全的函数 ----------------------
def fill_with_last_year(df_hist, df_future, feature_cols):
    """
    用去年对应日期的值补全 df_future 中的缺失特征。
    优先级：
    1) 去年同日（item_id, date-365）存在 -> 用之
    2) 该商品历史均值（过去一年） -> 用之
    3) 兜底 0
    """
    print("开始用去年同日/历史均值补全未来缺失特征...")
    df_hist2 = df_hist.copy()
    df_hist2['date'] = pd.to_datetime(df_hist2['date'])

    # 构造去年同日索引：把历史表的 date 移到 +365，这样 lookup key = (item, target_date)
    df_last_year = df_hist2.copy()
    df_last_year['date'] = df_last_year['date'] + pd.Timedelta(days=365)
    df_last_year.set_index(['item_id', 'date'], inplace=True)

    # 计算每个商品的历史均值（对要填的数值列）
    # We compute means on df_hist for columns in feature_cols that are numeric
    numeric_cols = [c for c in feature_cols if c in df_hist2.columns and pd.api.types.is_numeric_dtype(df_hist2[c])]
    item_means = df_hist2.groupby('item_id')[numeric_cols].mean()

    # iterate future rows and fill
    df_future = df_future.set_index(['item_id', 'date'])
    for (item, date), row in df_future.iterrows():
        last_year_date = date - pd.Timedelta(days=365)
        key = (item, last_year_date)
        if key in df_last_year.index:
            # last year row may be Series (if unique) or DataFrame (if duplicates) -> take first if needed
            last_row = df_last_year.loc[key]
            if isinstance(last_row, pd.DataFrame):
                last_row = last_row.iloc[0]
            # copy feature values (only for feature_cols that exist in last_row)
            for col in feature_cols:
                if col in last_row.index:
                    # only fill if currently NaN
                    if pd.isna(df_future.at[(item, date), col]):
                        df_future.at[(item, date), col] = last_row[col]
        else:
            # use item mean if available
            if item in item_means.index:
                for col in numeric_cols:
                    if pd.isna(df_future.at[(item, date), col]):
                        val = item_means.loc[item, col]
                        if pd.isna(val):
                            val = 0.0
                        df_future.at[(item, date), col] = val
            else:
                # no history for this item (极少见) -> set zeros
                for col in feature_cols:
                    if pd.isna(df_future.at[(item, date), col]):
                        df_future.at[(item, date), col] = 0.0

    df_future = df_future.reset_index()
    print("补全完成。")
    return df_future

# 执行补全
df_future = fill_with_last_year(df, df_future, feature_cols)

# 最终二次兜底：任何仍为 NaN 的列都填 0
df_future[feature_cols] = df_future[feature_cols].fillna(0.0)

# ---------------------- 历史销量字典（用于滞后滚动） ----------------------
history_sales = {(row['item_id'], row['date']): row['qty_alipay'] for _, row in df.iterrows()}

# ---------------------- 加载模型 ----------------------
print("加载模型 ...")
model = keras.models.load_model(MODEL_H5, custom_objects={'LatentLayer': LatentLayer})
print("模型加载完成。")

# ---------------------- 滚动预测（逐日） ----------------------
print("开始滚动预测未来两周...")
for d in future_dates:
    # df_day 为今天要预测的行（副本）
    df_day_idx = df_future['date'] == d
    df_day = df_future[df_day_idx].copy()

    # 更新滞后：lag_1/lag_7/lag_14 → 使用 history_sales 中的真实或已预测值（若不存在则 0）
    for lag_name in ['lag_1', 'lag_7', 'lag_14']:
        L = int(lag_name.split('_')[1])
        vals = []
        for item in df_day['item_id'].values:
            key = (item, d - timedelta(days=L))
            v = history_sales.get(key, 0.0)
            vals.append(v)
        # 模型训练时滞后是 log1p 过的，所以这里直接做 log1p
        df_day[lag_name] = np.log1p(np.array(vals, dtype=float))

    # 确保所有 feature_cols 都存在于 df_day（应该已在补全步骤完成）
    missing_cols = [c for c in feature_cols if c not in df_day.columns]
    if missing_cols:
        # 兜底填 0
        for c in missing_cols:
            df_day[c] = 0.0

    # 组装 X（按 scaler order）
    X = df_day[feature_cols].values.astype(float)

    # 归一化（使用 scaler 中的 center/scale）
    centers = scaler_center[:FEATURE_COUNT].astype(float)
    scales = scaler_scale[:FEATURE_COUNT].astype(float)
    # 防止 scale 为 0 导致除零
    scales_safe = np.where(scales == 0, 1.0, scales)
    X_scaled = (X - centers) / scales_safe
    X_scaled = X_scaled.astype(np.float32)

    # model predict -> log space -> expm1
    y_log = model.predict(X_scaled, batch_size=128, verbose=0).reshape(-1)
    y_pred = np.expm1(y_log)  # 反 log1p

    # 写回 df_future 和 history_sales（用于后续日期的滞后计算）
    df_future.loc[df_day_idx, 'y_pred'] = y_pred
    for item, pred in zip(df_day['item_id'].values, y_pred):
        history_sales[(item, d)] = float(pred)

    print(f"预测 {d.date()} 完成（样本数={len(y_pred)})")

print("所有日期预测完成。")

# ---------------------- 保存逐商品预测 ----------------------
df_future.to_csv(FUTURE_PRED_CSV, index=False, encoding='utf-8-sig')
print("商品级预测已保存：", FUTURE_PRED_CSV)

# ---------------------- 汇总每日总销量并保存 ----------------------
daily_total = df_future.groupby('date')['y_pred'].sum().reset_index()
daily_total.rename(columns={'y_pred': 'total_qty_pred'}, inplace=True)
daily_total.to_csv(FUTURE_TOTAL_CSV, index=False, encoding='utf-8-sig')
print("每日总销量预测已保存：", FUTURE_TOTAL_CSV)

# ---------------------- 可视化每日总销量 ----------------------
plt.figure(figsize=(16, 8))  # 高度由原来的6改为8

# 绘制折线
plt.plot(daily_total['date'], daily_total['total_qty_pred'], marker='o', color='dodgerblue', linewidth=2, markersize=8, label='Predicted Total Sales')

# 标注每隔一天的具体数值（偏上）
y_offset = max(daily_total['total_qty_pred']) * 0.6
for i, (x, y) in enumerate(zip(daily_total['date'], daily_total['total_qty_pred'])):
    if i % 2 == 0:  # 每隔一天标注
        plt.text(x, y + y_offset, f"{int(y):,}", ha='center', va='bottom', fontsize=10, rotation=45)

# 设置标题与轴（英文）
plt.title("Predicted Daily Total Sales for Next 2 Weeks", fontsize=16, weight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Total Sales (qty_alipay)", fontsize=12)

# 虚线网格，每天显示
plt.grid(True, linestyle='--', alpha=0.5)

# x 轴日期每隔一天显示刻度
plt.xticks(daily_total['date'][::2], rotation=45)

# 紧凑布局
plt.tight_layout()

# 保存与显示
plt.savefig(PLOT_PNG, dpi=300)
print("纵向拉高后的英文总销量趋势图已保存：", PLOT_PNG)
plt.show()
