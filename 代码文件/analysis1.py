"""
对数据进行基础的分析
author：殷慧明
contact information:3427419802@qq.com
"""
import pandas as pd
import matplotlib
from matplotlib.ticker import FuncFormatter

matplotlib.use('Agg')  # 防止 GUI 报错
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# 中文支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 数据加载
print("开始加载数据 ...")
Item_feature = pd.read_csv("DataSet/Item_feature.csv")
bwds_meta = pd.read_csv("DataSet/bwds_meta.csv")
Cost = pd.read_csv("DataSet/Cost.csv")
print("数据加载成功")

# 输出数据集大小
print(f"Item_feature shape: {Item_feature.shape}")
print(f"bwds_meta shape: {bwds_meta.shape}")
print(f"Cost shape: {Cost.shape}")

# 数据概览
print("\n基本信息：")
print(Item_feature.info())  # 表的行数、列数、数据类型、缺失值
print("\n缺失值统计：")
print(Item_feature.isnull().sum())

# 时间序列分析
Item_feature['date'] = pd.to_datetime(Item_feature['date'])
daily_sales = Item_feature.groupby('date')['qty_alipay'].sum()  # 日期与当天销量和组成的一维数据

plt.figure(figsize=(10,5))
plt.plot(daily_sales.index, daily_sales.values, color='steelblue')
plt.title("每日商品需求趋势")
plt.xlabel("日期")
plt.ylabel("销售量（qty_alipay）")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Analyse/1_每日需求趋势.png", dpi=300)
plt.close()
print("已生成 每日需求趋势.png —— 可观察整体销量波动")

# 品牌销售 Top10
brand_sales = Item_feature.groupby('brand_id')['qty_alipay'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(8,5))
sns.barplot(x=brand_sales.index, y=brand_sales.values, palette='viridis')
plt.title("品牌需求Top10")
plt.xlabel("品牌ID")
plt.ylabel("销量")
plt.tight_layout()
plt.savefig("Analyse/2_品牌需求Top10.png", dpi=300)
plt.close()
print("已生成 品牌需求Top10.png —— 可识别畅销品牌")

# 品类销售 Top10
cate_sales = Item_feature.groupby('cate_id')['qty_alipay'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(8,5))
sns.barplot(x=cate_sales.index, y=cate_sales.values, palette='rocket')  # 条形图
plt.title("品类需求Top10")
plt.xlabel("品类ID")
plt.ylabel("销量")
plt.tight_layout()
plt.savefig("Analyse/3_品类需求Top10.png", dpi=300)
plt.close()
print("已生成 品类需求Top10.png —— 可识别热门品类")

# 每周平均需求趋势
Item_feature['week'] = Item_feature['date'].dt.isocalendar().week  # 天转周
weekly_avg = Item_feature.groupby('week')['qty_alipay'].mean()
plt.figure(figsize=(8,4))
sns.lineplot(x=weekly_avg.index, y=weekly_avg.values, color='teal')
plt.title("每周平均需求量趋势")
plt.xlabel("周次")
plt.ylabel("平均销量")
plt.tight_layout()
plt.savefig("Analyse/4_每周平均需求.png", dpi=300)
plt.close()
print("已生成 每周平均需求.png —— 可观察周期性趋势")

# 特征相关性热力图
corr_cols = ['pv_ipv','pv_uv','cart_ipv','collect_uv','num_gmv','amt_gmv','qty_gmv','amt_alipay','qty_alipay']
corr = Item_feature[corr_cols].corr()  # 计算线性相关值
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("特征相关性热力图")
plt.tight_layout()
plt.savefig("Analyse/5_相关性热力图.png", dpi=300)
plt.close()
print("已生成 相关性热力图.png —— 可了解浏览/加购对销量的影响")

# 成本分析部分
print("\n开始处理成本数据 ...")
# 计算平均成本列并合并在Cost表
Cost['cost_avg'] = Cost[['cost1','cost2']].mean(axis=1)

# 合并成本与主表
merged = pd.merge(Item_feature, Cost, left_on='item_id', right_on='sp_id', how='left')
print(f"✅ 成功合并 item 与 cost 数据: {merged.shape}")

# 销售额 vs 成本 可视化
plt.figure(figsize=(30,14))
sns.scatterplot(data=merged.sample(1000, random_state=42),x='cost_avg', y='amt_gmv', hue='cate_id', palette='Spectral'
                ,alpha=0.6, s=40)
plt.xscale('log')
plt.yscale('log')
x_ticks = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
x_labels = ['1', '5', '10', '15', '20', '25', '30', '35', '40', '45', '50', '55', '60', '65', '70', '75', '80', '85',
            '90', '95', '100']
plt.xticks(x_ticks, x_labels)


def format_num(value,pos):
    if value >= 10000:
        return f'{int(value/10000)}万'
    elif value >= 1000:
        return f'{int(value/1000)}千'
    else:
        return int(value)


plt.gca().yaxis.set_major_formatter(FuncFormatter(format_num))

plt.title("销售额与平均成本关系（按品类区分）")
plt.xlabel("平均成本（对数）")
plt.ylabel("销售额 GMV（对数）")
plt.legend(title='品类ID', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("Analyse/6_销售额_vs_成本.png", dpi=300)
plt.close()
print("已生成 销售额_vs_成本.png —— 图已优化为品类颜色区分")


behavior_summary = {
    '浏览次数(pv_ipv)': Item_feature['pv_ipv'].sum(),
    '浏览人数(pv_uv)': Item_feature['pv_uv'].sum(),
    '加购次数(cart_ipv)': Item_feature['cart_ipv'].sum(),
    '加购人数(cart_uv)': Item_feature['cart_uv'].sum() if 'cart_uv' in Item_feature.columns else 0,
    '收藏人数(collect_uv)': Item_feature['collect_uv'].sum(),
    '下单件数(qty_gmv)': Item_feature['qty_gmv'].sum(),
    '成交金额(amt_gmv)': Item_feature['amt_gmv'].sum(),
    '支付金额(amt_alipay)': Item_feature['amt_alipay'].sum(),
    '支付件数(qty_alipay)': Item_feature['qty_alipay'].sum(),
}

df_behavior = pd.DataFrame(list(behavior_summary.items()), columns=['行为类型', '数值'])

plt.figure(figsize=(10,6))
sns.barplot(data=df_behavior, x='行为类型', y='数值', palette='Spectral')
plt.xticks(rotation=45, ha='right')
plt.title("商品消费者行为总量对比")
plt.ylabel("总数 / 金额")
plt.tight_layout()
plt.savefig("Analyse/7_消费者行为对比图.png", dpi=300)
plt.close()
print("已生成：消费者行为对比图.png")

# 若存在日期字段，则绘制单日趋势图
if 'date' in Item_feature.columns:
    Item_feature['date'] = pd.to_datetime(Item_feature['date'])
    daily = Item_feature.groupby('date').agg({
        'pv_ipv': 'sum',
        'pv_uv': 'sum',
        'cart_ipv': 'sum',
        'collect_uv': 'sum',
        'qty_gmv': 'sum',
        'qty_alipay': 'sum'
    }).reset_index()

    plt.figure(figsize=(12,6))
    sns.lineplot(data=daily, x='date', y='pv_uv', label='浏览人数')
    sns.lineplot(data=daily, x='date', y='cart_ipv', label='加购次数')
    sns.lineplot(data=daily, x='date', y='collect_uv', label='收藏人数')
    sns.lineplot(data=daily, x='date', y='qty_gmv', label='下单件数')
    sns.lineplot(data=daily, x='date', y='qty_alipay', label='支付件数')

    plt.title("单日消费者行为趋势")
    plt.xlabel("日期")
    plt.ylabel("数量")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("Analyse/8_单日行为趋势图.png", dpi=300)
    plt.close()
    print("已生成：单日行为趋势图.png")
else:
    print("未检测到 date 字段，跳过单日趋势图绘制。")

print("全部可视化图表生成完毕！")