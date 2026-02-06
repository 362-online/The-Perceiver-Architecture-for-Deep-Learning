"""
处理数据集的代码，用于生成训练用的数据集
author：殷慧明
contact information:3427419802@qq.com
"""

import pandas as pd
import chinese_calendar as calendar

def generate_features(item_df, cost_df):
    """
    全国总仓商品需求预测特征生成函数
    包含：
      - 日期特征
      - 成本与利润特征
      - 滞后与滑动统计特征
      - 用户行为特征
      - 类别独热编码
      - 智能缺失值处理
    """
    df = item_df.copy()

    # --- 日期特征 ---
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['month'] = df['date'].dt.month
    df['day_of_month'] = df['date'].dt.day
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['is_holiday'] = df['date'].apply(lambda x: 1 if calendar.is_holiday(x) else 0)

    # --- 成本与利润特征 ---
    cost_df['cost_avg'] = cost_df[['cost1', 'cost2']].mean(axis=1)
    df = pd.merge(df, cost_df[['id', 'cost_avg']], left_on='item_id', right_on='id', how='left')
    df['profit_ratio'] = (df['amt_gmv'] - df['cost_avg']) / (df['amt_gmv'] + 1)

    # --- 排序 + 分组
    df = df.sort_values(['item_id', 'date'])
    grouped = df.groupby('item_id')

    # --- 滞后销量特征 ---
    df['lag_1'] = grouped['qty_alipay'].shift(1)
    df['lag_7'] = grouped['qty_alipay'].shift(7)
    df['lag_14'] = grouped['qty_alipay'].shift(14)

    # --- 滑动统计特征 ---
    df['rolling_7_mean'] = grouped['qty_alipay'].apply(lambda x: x.shift(1).rolling(7).mean()).reset_index(level=0, drop=True)
    df['rolling_14_mean'] = grouped['qty_alipay'].apply(lambda x: x.shift(1).rolling(14).mean()).reset_index(level=0, drop=True)
    df['rolling_28_std'] = grouped['qty_alipay'].apply(lambda x: x.shift(1).rolling(28).std()).reset_index(level=0, drop=True)

    # --- 用户行为特征 ---
    df['cart_rate'] = df['cart_ipv'] / (df['pv_ipv'] + 1)        # 加购率
    df['collect_rate'] = df['collect_uv'] / (df['pv_uv'] + 1)    #  收藏率
    df['order_per_view'] = df['qty_alipay'] / (df['pv_uv'] + 1)  #  浏览转化率
    df['gmv_per_order'] = df['amt_gmv'] / (df['num_gmv'] + 1)    #  平均客单价

    # --- 类别独热编码 ---
    df = pd.get_dummies(df, columns=['cate_id', 'brand_id'], prefix=['cate', 'brand'])
    df['item_mean_sales'] = grouped['qty_alipay'].transform('mean')


    # 滞后与滚动特征：用前向/后向填充保持时间连续性
    lag_roll_cols = ['lag_1', 'lag_7', 'lag_14', 'rolling_7_mean', 'rolling_14_mean', 'rolling_28_std']
    df[lag_roll_cols] = df[lag_roll_cols].bfill().ffill()

    # 成本与利润：用中位数/平均值填补缺失
    df['cost_avg'] = df['cost_avg'].fillna(df['cost_avg'].median())
    df['profit_ratio'] = df['profit_ratio'].fillna(df['profit_ratio'].mean())

    # 用户行为特征：无行为记为 0
    behavior_cols = ['cart_rate', 'collect_rate', 'order_per_view', 'gmv_per_order']
    df[behavior_cols] = df[behavior_cols].fillna(0)


    # 聚合统计：用中位数补全
    df['item_mean_sales'] = df['item_mean_sales'].fillna(df['item_mean_sales'].median())

    # 所有数值列兜底（防止极少残余）
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    df[num_cols] = df[num_cols].fillna(0)

    drop_dummy_cols = [
        'cate_4', 'cate_5', 'cate_7', 'cate_9', 'cate_10', 'cate_11', 'cate_13', 'cate_14', 'cate_15',
        'cate_16', 'cate_17', 'cate_18', 'cate_19', 'cate_20', 'cate_21', 'cate_22', 'cate_23', 'cate_24',
        'cate_25', 'cate_26', 'cate_28', 'cate_30', 'cate_32', 'cate_33', 'cate_35', 'cate_36', 'cate_37',
        'cate_39', 'brand_3', 'brand_6', 'brand_10', 'brand_26', 'brand_32', 'brand_34', 'brand_35', 'brand_40',
        'brand_41', 'brand_55', 'brand_57', 'brand_62', 'brand_65', 'brand_67', 'brand_68', 'brand_74', 'brand_75',
        'brand_78', 'brand_79', 'brand_81', 'brand_82', 'brand_84', 'brand_86', 'brand_87', 'brand_96', 'brand_110',
        'brand_112', 'brand_119', 'brand_126', 'brand_127', 'brand_132', 'brand_133', 'brand_135', 'brand_136',
        'brand_137', 'brand_143', 'brand_149', 'brand_153', 'brand_154', 'brand_155', 'brand_168', 'brand_172',
        'brand_177', 'brand_178', 'brand_185', 'brand_188', 'brand_193', 'brand_196', 'brand_198', 'brand_202',
        'brand_203', 'brand_205', 'brand_211', 'brand_217', 'brand_219', 'brand_222', 'brand_225', 'brand_231',
        'brand_232', 'brand_234', 'brand_235', 'brand_238', 'brand_270', 'brand_273', 'brand_283', 'brand_287',
        'brand_289', 'brand_294', 'brand_298', 'brand_300', 'brand_301', 'brand_305', 'brand_320', 'brand_321',
        'brand_326', 'brand_327', 'brand_335', 'brand_349', 'brand_353', 'brand_354', 'brand_355', 'brand_357',
        'brand_359', 'brand_363', 'brand_368', 'brand_370', 'brand_371', 'brand_378', 'brand_380', 'brand_384',
        'brand_390', 'brand_397', 'brand_400', 'brand_402', 'brand_404', 'brand_406', 'brand_409', 'brand_412',
        'brand_420', 'brand_421', 'brand_422', 'brand_423', 'brand_427', 'brand_431', 'brand_434', 'brand_439',
        'brand_443', 'brand_473', 'brand_477', 'brand_480', 'brand_485', 'brand_488', 'brand_494', 'brand_497',
        'brand_498', 'brand_499', 'brand_504', 'brand_505', 'brand_507', 'brand_510', 'brand_511', 'brand_514',
        'brand_518', 'brand_520', 'brand_521', 'brand_531', 'brand_534', 'brand_542', 'brand_543', 'brand_544',
        'brand_546', 'brand_556', 'brand_557', 'brand_562', 'brand_564', 'brand_569', 'brand_573', 'brand_574',
        'brand_581', 'brand_594', 'brand_600', 'brand_601', 'brand_608', 'brand_618', 'brand_619', 'brand_628',
        'brand_629', 'brand_632', 'brand_640', 'brand_641', 'brand_647', 'brand_657', 'brand_663', 'brand_665',
        'brand_666', 'brand_667', 'brand_671', 'brand_681', 'brand_682', 'brand_683', 'brand_684', 'brand_685',
        'brand_687', 'brand_691', 'brand_692', 'brand_702', 'brand_733', 'brand_735'
    ]
    df = df.drop(columns=[c for c in drop_dummy_cols if c in df.columns], errors='ignore')
    return df


Item_feature = pd.read_csv("Item_feature.csv")
Cost = pd.read_csv("Cost.csv")

features_df = generate_features(Item_feature, Cost)
print("特征生成完成，数据形状:", features_df.shape)

# 保存 CSV 供建模
features_df.to_csv("train_features.csv", index=False)
print("已保存 train_features.csv")
