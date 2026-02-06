"""
Perceiver V6++ 高价值节假日动态权重
author：殷慧明
contact information:3427419802@qq.com
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ---------------------- 可复现 ----------------------
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'

# ---------------------- GPU 配置 ----------------------
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

# ---------------------- 路径与常量 ----------------------
CSV_PATH = "train_features.csv"
OUT_DIR = "perceiver_model_final"
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_H5 = os.path.join(OUT_DIR, "perceiver_best.h5")
SCALER_CSV = os.path.join(OUT_DIR, "scaler_info.csv")
PRED_CSV = os.path.join(OUT_DIR, "predictions.csv")

BEST_KNOWN_PARAMS = {
    "embed_dim": 96,       #输入特征嵌入维度
    "num_latents": 48,     #潜变量（latents）的数量
    "latent_dim": 32,      #每个潜变量的维度
    "num_cross_heads": 1,  #交叉注意力头数
    "num_self_layers": 2,  #自注意力层数
    "num_self_heads": 4,   #每层 self-attention 的注意力头数
    "mlp_dim": 64,         #前馈网络（FFN）中间层维度
    "dropout": 0.0847,     #神经元置零概率
    "lr": 0.0002,          #学习率
    "batch_size": 64       #批量大小
}

HIGH_VALUE_WEIGHT_INIT = 2.5
HOLIDAY_WEIGHT_INIT = 2.0
MAX_EPOCHS_FINAL = 120
DYNAMIC_INCREASE = 0.2     # 每次调整权重增量
EPOCH_ADJUST_INTERVAL = 5  # 每多少 epoch 调整一次权重

# ---------------------- 工具函数 ----------------------

def safe_expm1(x):         #实现安全逆变换
    return np.expm1(np.clip(x, -100, 100))

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

def analyze_target_distribution(y, name="目标变量"):
    y_original = safe_expm1(y)
    skewness = pd.Series(y_original).skew()
    print(f"{name} - 偏度: {skewness:.4f}")
    print(f"{name} - 统计: min={y_original.min():.2f}, max={y_original.max():.2f}, "
          f"median={np.median(y_original):.2f}, mean={y_original.mean():.2f}")
    return skewness, y_original

# ---------------------- 自定义 LatentLayer ----------------------

class LatentLayer(layers.Layer):
    def __init__(self, num_latents, latent_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_latents = int(num_latents)    #潜变量数量
        self.latent_dim = int(latent_dim)      #潜变量维度

    def build(self, input_shape):              #构建可稳定训练的自我学习的latents
        self.latents = self.add_weight(
            name='latents_var',
            shape=(self.num_latents, self.latent_dim),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):                    #将latents处理，作为Query输入到Cross-Attention层
        batch_size = tf.shape(inputs)[0]
        lat = tf.broadcast_to(
            tf.expand_dims(self.latents, 0),
            [batch_size, self.num_latents, self.latent_dim]
        )
        return lat

    def get_config(self):                     #支持保存模型
        cfg = super().get_config()
        cfg.update({'num_latents': self.num_latents, 'latent_dim': self.latent_dim})
        return cfg

# ---------------------- Perceiver V6+ 模型 ----------------------

def feed_forward(dim, mlp_dim, dropout):     #构建Transformer前馈网络
    return keras.Sequential([
        layers.Dense(mlp_dim, activation='gelu', kernel_regularizer=keras.regularizers.l2(1e-5)),  #加入正则化，上投影
        layers.Dropout(dropout),
        layers.Dense(dim, kernel_regularizer=keras.regularizers.l2(1e-5)),
        layers.Dropout(dropout)
    ])

def cross_attention_block(latents, tokens, num_heads, head_dim, mlp_dim, dropout, sample_weights=None):  #将特征注入latents中
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_dim, dropout=dropout)(query=latents, value=tokens, key=tokens)
    if sample_weights is not None:
        attn = attn * tf.reshape(sample_weights, (-1, 1, 1))
    attn = layers.Dropout(dropout)(attn)
    latents = layers.LayerNormalization(epsilon=1e-6)(latents + attn)
    ff = feed_forward(latents.shape[-1], mlp_dim, dropout)(latents)
    latents = layers.LayerNormalization(epsilon=1e-6)(latents + ff)
    return latents

def latent_self_attention_block(latents, num_heads, head_dim, mlp_dim, dropout):          #在latents中将信息交互
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=head_dim, dropout=dropout)(latents, latents)
    attn = layers.Dropout(dropout)(attn)
    latents = layers.LayerNormalization(epsilon=1e-6)(latents + attn)
    ff = feed_forward(latents.shape[-1], mlp_dim, dropout)(latents)
    latents = layers.LayerNormalization(epsilon=1e-6)(latents + ff)
    return latents

def build_perceiver_v6_plus(input_dim, params, sample_weights=None):
    inputs = keras.Input(shape=(input_dim,), name='input')  #将输入划为固定格式
    x = layers.Reshape((input_dim, 1))(inputs)
    tokens = layers.Dense(params['embed_dim'])(x)   #对每个输入位置做一个线性变换，嵌入高维
    latents = LatentLayer(num_latents=params['num_latents'], latent_dim=params['latent_dim'])(inputs)  #建立自学习潜变量池
    latents = layers.Dense(params['latent_dim'])(latents)  #投影
    tokens_proj = layers.Dense(params['latent_dim'])(tokens)  # 投射 tokens 到相同维度
    head_dim = max(1, params['latent_dim'] // max(1, params['num_cross_heads']))  #计算头维度
    latents = cross_attention_block(latents, tokens_proj, params['num_cross_heads'], head_dim, params['mlp_dim'], params['dropout'], sample_weights)  #将输入的信息提取到池中
    self_head_dim = max(1, params['latent_dim'] // max(1, params['num_self_heads']))
    for _ in range(params['num_self_layers']):  #多次让池中数据交互
        latents = latent_self_attention_block(latents, params['num_self_heads'], self_head_dim, params['mlp_dim'], params['dropout'])
    pooled = layers.GlobalAveragePooling1D()(latents)  #降维，全局池化
    out = layers.Dense(params['mlp_dim'] // 2, activation='relu')(pooled)  #引入非线性变换，优化特征
    out = layers.Dropout(params['dropout'])(out)  #正则化
    out = layers.Dense(1, name='output')(out)     #最终输出
    return keras.Model(inputs=inputs, outputs=out)

# ---------------------- 高价值动态权重回调 ----------------------

class DynamicWeightCallback(keras.callbacks.Callback):
    def __init__(self, X_train, y_train, high_value_mask, holiday_mask):
        super().__init__()
        self.X_train = X_train
        self.y_train_original = safe_expm1(y_train)
        self.high_value_mask = high_value_mask
        self.holiday_mask = holiday_mask
        self.high_value_weight = HIGH_VALUE_WEIGHT_INIT
        self.holiday_weight = HOLIDAY_WEIGHT_INIT
        self.sample_weights = 1.0 + (self.high_value_weight - 1.0) * self.high_value_mask + (
            self.holiday_weight - 1.0) * self.holiday_mask

    def on_epoch_end(self, epoch, logs=None):
        # 每 EPOCH_ADJUST_INTERVAL 个 epoch 调整权重
        if epoch > 0 and epoch % EPOCH_ADJUST_INTERVAL == 0:
            y_pred_log = self.model.predict(self.X_train, verbose=0).reshape(-1)  #获取预测值
            y_pred = safe_expm1(y_pred_log)  #还原
            high_rmse = rmse(self.y_train_original[self.high_value_mask == 1], y_pred[self.high_value_mask == 1])
            holiday_rmse = rmse(self.y_train_original[self.holiday_mask == 1], y_pred[self.holiday_mask == 1])
            # 高价值样本 RMSE 高于阈值 -> 增加权重
            if high_rmse > np.percentile(self.y_train_original, 75) / 2:
                self.high_value_weight += DYNAMIC_INCREASE
            if holiday_rmse > np.percentile(self.y_train_original, 50) / 2:
                self.holiday_weight += DYNAMIC_INCREASE
            self.sample_weights = 1.0 + (self.high_value_weight - 1.0) * self.high_value_mask + (
                self.holiday_weight - 1.0) * self.holiday_mask
            print(f"动态调整权重: 高价值={self.high_value_weight:.2f}, 节假日={self.holiday_weight:.2f}")

# ---------------------- 读取数据 & 特征 ----------------------

print("加载数据：", CSV_PATH)
df = pd.read_csv(CSV_PATH, encoding='utf-8', low_memory=False)

# 类别 embedding
cat_cols = ['item_id', 'cate_level_id', 'supplier_id']
for col in cat_cols:  #将分类变量转换为整数编码
    if col in df.columns:
        df[col] = df[col].astype('category').cat.codes

# 时间 one-hot
for col in ['day_of_week', 'month']:  #将周期性时间特征展开为one-hot向量
    if col in df.columns:
        df = pd.concat([df, pd.get_dummies(df[col], prefix=col)], axis=1)

# 滞后 log1p
for col in ['lag_1', 'lag_7', 'lag_14']:
    if col in df.columns:
        df[col] = np.log1p(df[col])

# 特征和目标
drop_cols = ['date', 'item_id', 'id_x', 'id_y']  # 要删除的列
target_col = 'qty_alipay'  # 目标列
feature_cols = [c for c in df.columns if c not in drop_cols + [target_col]]  # 选择需要的特征列
feature_cols = feature_cols[:65]  # 确保选择 65 列作为输入特征

X_all = df[feature_cols].fillna(0).values  #输入矩阵
y_all = np.log1p(df[target_col].values)    #目标向量

# ---------------------- 划分训练验证 & Scaler ----------------------

X_train_full, X_val, y_train_full, y_val = train_test_split(X_all, y_all, test_size=0.2, shuffle=False)  #0.8/0.2
scaler = RobustScaler()  #稳健标准化，减少异常值的影响
X_train_full_scaled = scaler.fit_transform(X_train_full)
X_val_scaled = scaler.transform(X_val)

# 保存Scaler信息
pd.DataFrame({'feature': feature_cols, 'median': scaler.center_, 'scale': scaler.scale_}).to_csv(SCALER_CSV, index=False, encoding='utf-8-sig')

# ---------------------- 样本权重 ----------------------

#  高价值
mean_val = np.mean(y_train_full)
high_value_mask = (y_train_full > mean_val).astype(float)
#  节假日
holiday_index = feature_cols.index("is_holiday") if "is_holiday" in feature_cols else None
holiday_mask = X_train_full[:, holiday_index] if holiday_index is not None else np.zeros_like(high_value_mask)
#  组合加权
initial_sample_weights = 1.0 + (HIGH_VALUE_WEIGHT_INIT - 1.0) * high_value_mask + (
    HOLIDAY_WEIGHT_INIT - 1.0) * holiday_mask
initial_sample_weights = np.clip(initial_sample_weights, 1.0, None).astype(np.float32)

# ---------------------- 构建 & 编译模型 ----------------------

model = build_perceiver_v6_plus(X_train_full_scaled.shape[1], BEST_KNOWN_PARAMS)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=BEST_KNOWN_PARAMS['lr']),  #Adam 优化器
              loss='mse', metrics=[keras.metrics.RootMeanSquaredError(), 'mae'])  #1.标准损失函数是MSE 2.仅用于监控

# ---------------------- 回调 ----------------------

dynamic_weight_cb = DynamicWeightCallback(X_train_full_scaled, y_train_full, high_value_mask, holiday_mask)
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=1),  #早停（验证损失不再下降）
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1),  #训练停滞时降学习率
    keras.callbacks.ModelCheckpoint(MODEL_H5, monitor='val_loss', save_best_only=True, verbose=1),
    dynamic_weight_cb
]

# ---------------------- 训练 ----------------------

history = model.fit(X_train_full_scaled, y_train_full, validation_data=(X_val_scaled, y_val),
                    epochs=MAX_EPOCHS_FINAL, batch_size=BEST_KNOWN_PARAMS['batch_size'],
                    sample_weight=initial_sample_weights, callbacks=callbacks, verbose=1)

# ---------------------- 评估 & 保存预测 ----------------------

best_model = keras.models.load_model(MODEL_H5, custom_objects={'LatentLayer': LatentLayer})
y_pred_log = best_model.predict(X_val_scaled, batch_size=BEST_KNOWN_PARAMS['batch_size']).reshape(-1)
y_pred = safe_expm1(y_pred_log)
y_true = safe_expm1(y_val)
y_pred = np.clip(y_pred, 0, None)
y_true = np.clip(y_true, 0, None)

rmse_val = rmse(y_true, y_pred)
mae_val = mean_absolute_error(y_true, y_pred)
high_value_threshold = np.percentile(y_true, 75)
high_value_mask_val = y_true > high_value_threshold

rmse_high = rmse(y_true[high_value_mask_val], y_pred[high_value_mask_val])
mae_high = mean_absolute_error(y_true[high_value_mask_val], y_pred[high_value_mask_val])
bias_high = np.mean(y_pred[high_value_mask_val] - y_true[high_value_mask_val])

print(f"验证集整体 - RMSE={rmse_val:.4f}, MAE={mae_val:.4f}")
print(f"高价值样本 - RMSE={rmse_high:.4f}, MAE={mae_high:.4f}, 偏差={bias_high:.4f}")

df_pred = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'abs_error': np.abs(y_true - y_pred),
                        'rel_error': np.abs(y_true - y_pred) / (y_true + 1e-9), 'is_high_value': high_value_mask_val})
df_pred.to_csv(PRED_CSV, index=False, encoding='utf-8-sig')
print("预测结果已保存")
