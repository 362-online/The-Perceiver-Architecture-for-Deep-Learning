"""
按照赛题一要求一，实现对数据的分析，用html可视化
author：殷慧明
contact information:3427419802@qq.com
"""
import os
import sys

IN_CONSOLE = 'PYCHARM_HOSTED' in os.environ or not sys.stdout.isatty()

if IN_CONSOLE:
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    print("📝 检测到在 Console 中运行，图表将保存到 'charts' 文件夹")
else:
    print("📊 支持图形界面，图表将显示在窗口中")

# 现在可以安全导入 pyplot
import matplotlib.pyplot as plt
import matplotlib

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def save_or_show(fig, filename):
    """根据环境决定保存或显示图表，智能检测图表类型"""
    if IN_CONSOLE:
        output_dir = 'charts'
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, filename)

        # 检测图表类型
        if hasattr(fig, 'savefig'):  # matplotlib 图表
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"💾 图表已保存: {filepath}")
            plt.close(fig)
        elif hasattr(fig, 'write_html'):  # plotly 图表
            # Plotly 图表保存为 HTML 以保留交互性
            if not filepath.endswith('.html'):
                filepath = os.path.splitext(filepath)[0] + '.html'
            fig.write_html(filepath)
            print(f"💾 交互式图表已保存: {filepath}")
        else:
            print(f"⚠️ 无法识别图表类型: {filename}")
    else:
        # GUI 模式：显示图表
        if hasattr(fig, 'show'):
            fig.show()
        else:
            plt.show()


import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings('ignore')

# 设置样式
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# 1. 数据加载与预处理模块

def load_and_preprocess_data(file_path):
    """
    加载并预处理数据
    """
    print("正在加载数据...")
    df = pd.read_csv(file_path, parse_dates=['date'])

    # 基础数据清洗
    df = df.dropna(subset=['date', 'id_x', 'item_id'])
    df = df.sort_values(['id_x', 'date'])

    # 数据验证：检查区域数量是否合理
    n_regions = df['id_x'].nunique()
    n_items = df['item_id'].nunique()
    n_samples = len(df)

    print(f"数据加载完成，形状: {df.shape}")
    print(f"时间跨度: {df['date'].min()} 至 {df['date'].max()}")
    print(f"区域数量: {n_regions}")
    print(f"商品数量: {n_items}")

    # 关键验证：区域数量不应超过样本数的10%
    if n_regions > n_samples * 0.1:
        print(f"\n⚠️ 警告：区域数量({n_regions})异常大，可能id_x不是区域编码！")
        print("建议检查数据，或修改代码使用正确的区域字段")
        print("程序将采用TOP 100个区域进行分析...\n")

        # 自动采样：取GMV贡献最大的100个区域
        top_regions = df.groupby('id_x')['amt_gmv'].sum().nlargest(100).index.tolist()
        df = df[df['id_x'].isin(top_regions)].copy()
        print(f"采样后数据形状: {df.shape}, 区域数量: {df['id_x'].nunique()}")

    # 创建区域名称映射
    region_map = {idx: f"区域_{idx}" for idx in df['id_x'].unique()}
    df['region_name'] = df['id_x'].map(region_map)

    # 计算衍生指标 - 添加 inf 和 NaN 检查
    print("正在计算衍生指标...")

    # 安全除法函数
    def safe_divide(numerator, denominator, default=np.nan):
        result = np.divide(numerator, denominator, out=np.full_like(numerator, default, dtype=float),
                           where=(denominator != 0) & ~np.isinf(denominator) & denominator.notna())
        return result

    df['conversion_rate'] = safe_divide(df['num_alipay'], df['pv_uv'])
    df['uv_value'] = safe_divide(df['amt_alipay'], df['pv_uv'])
    df['sales_per_user'] = safe_divide(df['qty_alipay'], df['unum_alipay'])

    # 数据质量检查：统计 inf 和 NaN
    print("\n数据质量检查:")
    for col in ['conversion_rate', 'uv_value', 'sales_per_user']:
        n_nan = df[col].isna().sum()
        n_inf = np.isinf(df[col]).sum()
        if n_nan > 0 or n_inf > 0:
            print(f"  {col}: NaN={n_nan}, Inf={n_inf}")
            # 清理 inf 值
            df.loc[np.isinf(df[col]), col] = np.nan

    # 清理后的统计
    print(f"\n清理后数据形状: {df.shape}")
    print(f"有效记录数: {len(df.dropna(subset=['conversion_rate', 'uv_value', 'sales_per_user']))}")

    return df

# 2. 全国总仓分析模块（Plotly交互版）

def analyze_national_warehouse(df):
    """
    全国总仓需求分布特征分析（交互式Plotly版）
    """
    print("\n" + "=" * 50)
    print("全国总仓需求分析")
    print("=" * 50)

    # 按日期聚合全国数据
    national_daily = df.groupby('date').agg({
        'amt_gmv': 'sum',
        'num_gmv': 'sum',
        'qty_gmv': 'sum',
        'unum_gmv': 'sum',
        'pv_uv': 'sum',
        'amt_alipay': 'sum',
        'num_alipay': 'sum'
    }).reset_index()

    # 计算关键指标
    total_gmv = national_daily['amt_gmv'].sum()
    total_orders = national_daily['num_gmv'].sum()
    total_users = national_daily['unum_gmv'].sum()
    avg_order_value = total_gmv / total_orders

    print(f"总GMV: ¥{total_gmv / 1e8:.2f}亿")
    print(f"总订单数: {total_orders / 1e4:.2f}万")
    print(f"总用户数: {total_users / 1e4:.2f}万")
    print(f"平均客单价: ¥{avg_order_value:.2f}")

    # 时间序列稳定性分析
    national_daily['amt_gmv_rolling'] = national_daily['amt_gmv'].rolling(7, min_periods=1).mean()

    # 创建交互式图表
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('GMV时间趋势', '日订单量分布', '访客数与GMV关系', '月度GMV平均分布'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.12
    )

    # 1. GMV趋势图
    fig.add_trace(
        go.Scatter(x=national_daily['date'], y=national_daily['amt_gmv'],
                   mode='lines', name='日GMV', line=dict(color='blue', width=1)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=national_daily['date'], y=national_daily['amt_gmv_rolling'],
                   mode='lines', name='7日移动平均', line=dict(color='red', width=2)),
        row=1, col=1
    )

    # 2. 订单数分布直方图
    fig.add_trace(
        go.Histogram(x=national_daily['num_gmv'], nbinsx=min(30, len(national_daily) // 2),
                     name='订单分布', marker_color='blue', opacity=0.7),
        row=1, col=2
    )

    # 3. UV与GMV散点图
    fig.add_trace(
        go.Scatter(x=national_daily['pv_uv'], y=national_daily['amt_gmv'],
                   mode='markers', name='UV vs GMV', marker=dict(color='green', size=6, opacity=0.6)),
        row=2, col=1
    )

    # 4. 月度分布柱状图
    monthly_gmv = national_daily.groupby(national_daily['date'].dt.month)['amt_gmv'].mean()
    fig.add_trace(
        go.Bar(x=monthly_gmv.index, y=monthly_gmv.values,
               name='月度GMV', marker_color='orange', opacity=0.8),
        row=2, col=2
    )

    # 更新布局
    fig.update_layout(
        height=800,
        title_text="全国总仓需求分布分析",
        title_x=0.5,
        showlegend=False,
        font=dict(family="SimHei, Arial Unicode MS, DejaVu Sans", size=12)
    )

    # 更新轴标签
    fig.update_xaxes(title_text="日期", row=1, col=1)
    fig.update_yaxes(title_text="GMV (元)", row=1, col=1)
    fig.update_xaxes(title_text="订单数量", row=1, col=2)
    fig.update_yaxes(title_text="天数", row=1, col=2)
    fig.update_xaxes(title_text="独立访客数", row=2, col=1)
    fig.update_yaxes(title_text="GMV (元)", row=2, col=1)
    fig.update_xaxes(title_text="月份", row=2, col=2)
    fig.update_yaxes(title_text="平均GMV (元)", row=2, col=2)

    save_or_show(fig, 'national_warehouse_analysis.html')

    return national_daily


# 3. 区域分仓分析模块（Plotly交互版）

def analyze_regional_warehouse(df):
    """
    区域分仓需求分布特征分析（交互式Plotly版）
    """
    print("\n" + "=" * 50)
    print("区域分仓需求分析")
    print("=" * 50)

    # 区域聚合数据
    regional_stats = df.groupby('region_name').agg({
        'amt_gmv': 'sum',
        'num_gmv': 'sum',
        'qty_gmv': 'sum',
        'unum_gmv': 'sum',
        'pv_uv': 'sum',
        'amt_alipay': 'sum',
        'num_alipay': 'sum',
        'item_id': 'nunique',
        'cate_level_id': 'nunique'
    }).reset_index()

    # 计算区域指标
    regional_stats['avg_order_value'] = regional_stats['amt_gmv'] / regional_stats['num_gmv']
    regional_stats['user_penetration'] = regional_stats['unum_gmv'] / regional_stats['pv_uv']
    regional_stats['gmv_per_uv'] = regional_stats['amt_gmv'] / regional_stats['pv_uv']
    regional_stats = regional_stats.sort_values('amt_gmv', ascending=False)

    print(f"\nTop 10 区域GMV排名:")
    print(regional_stats[['region_name', 'amt_gmv', 'num_gmv', 'unum_gmv']].head(10))

    # 限制可视化区域数量（最多50个）
    plot_regions = regional_stats.head(50)

    # 创建交互式子图
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('区域GMV对比', '区域客单价(AOV)对比', '区域流量与GMV关系', '商品丰富度与销售额关系'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.12
    )

    # 1. GMV区域对比柱状图
    colors = px.colors.qualitative.Set3[:len(plot_regions)]
    fig.add_trace(
        go.Bar(x=list(range(len(plot_regions))), y=plot_regions['amt_gmv'],
               name='区域GMV', marker_color=colors, opacity=0.8),
        row=1, col=1
    )

    # 2. 客单价对比柱状图
    fig.add_trace(
        go.Bar(x=list(range(len(plot_regions))), y=plot_regions['avg_order_value'],
               name='区域AOV', marker_color='coral', opacity=0.8),
        row=1, col=2
    )

    # 3. UV价值散点图（前30个区域）
    scatter_regions = plot_regions.head(30)
    fig.add_trace(
        go.Scatter(x=scatter_regions['pv_uv'], y=scatter_regions['amt_gmv'],
                   mode='markers', name='UV vs GMV',
                   marker=dict(color='purple', size=scatter_regions['unum_gmv'] / 100,
                               sizemode='diameter', sizemin=5, opacity=0.7)),
        row=2, col=1
    )

    # 4. 商品丰富度 vs 销售额
    fig.add_trace(
        go.Scatter(x=scatter_regions['item_id'], y=scatter_regions['amt_gmv'],
                   mode='markers', name='SKU vs GMV',
                   marker=dict(color='darkgreen', size=scatter_regions['cate_level_id'] * 2,
                               sizemode='diameter', sizemin=5, opacity=0.7)),
        row=2, col=2
    )

    # 更新布局
    fig.update_layout(
        height=800,
        title_text="区域分仓需求分布特征",
        title_x=0.5,
        showlegend=False,
        font=dict(family="SimHei, Arial Unicode MS, DejaVu Sans", size=12)
    )

    # 更新轴标签
    fig.update_xaxes(title_text=f"区域 (Top {len(plot_regions)})", row=1, col=1)
    fig.update_yaxes(title_text="GMV (元)", row=1, col=1)
    fig.update_xaxes(title_text=f"区域 (Top {len(plot_regions)})", row=1, col=2)
    fig.update_yaxes(title_text="客单价 (元)", row=1, col=2)
    fig.update_xaxes(title_text="独立访客数", row=2, col=1)
    fig.update_yaxes(title_text="GMV (元)", row=2, col=1)
    fig.update_xaxes(title_text="SKU数量", row=2, col=2)
    fig.update_yaxes(title_text="GMV (元)", row=2, col=2)

    save_or_show(fig, 'regional_warehouse_analysis.html')

    return regional_stats


# 4. 区域消费偏好分析模块（Plotly交互版）

def analyze_regional_preferences(df, regional_stats):
    """
    识别不同区域的消费偏好（交互式Plotly版）
    """
    print("\n" + "=" * 50)
    print("区域消费偏好分析")
    print("=" * 50)

    # 如果是采样数据，使用采样后的区域
    valid_regions = df['region_name'].unique()
    region_category = df.groupby(['region_name', 'cate_level_id']).agg({
        'amt_gmv': 'sum',
        'qty_gmv': 'sum',
        'num_gmv': 'sum',
        'pv_uv': 'sum'
    }).reset_index()

    # 计算每个区域的类目偏好指数
    region_category['category_share'] = region_category.groupby('region_name')['amt_gmv'].transform(
        lambda x: x / x.sum())

    # 找出每个区域Top3偏好的类目
    top_categories = region_category.groupby('region_name').apply(
        lambda x: x.nlargest(3, 'category_share')[['cate_level_id', 'category_share', 'amt_gmv']]
    ).reset_index()

    print("\n各区域TOP3偏好类目:")
    for region in top_categories['region_name'].unique()[:5]:  # 只显示前5个区域
        region_data = top_categories[top_categories['region_name'] == region]
        print(f"\n{region}:")
        for _, row in region_data.iterrows():
            print(f"  类目{int(row['cate_level_id'])}: 占比{row['category_share']:.2%}, GMV¥{row['amt_gmv']:,.0f}")

    if len(top_categories['region_name'].unique()) > 5:
        print(f"\n... 共 {len(top_categories['region_name'].unique())} 个区域，仅显示前5个")

    # 区域聚类分析（基于消费特征，限制为Top 50区域）
    features = ['amt_gmv', 'avg_order_value', 'user_penetration', 'gmv_per_uv', 'item_id']
    cluster_data = regional_stats.head(50).copy()

    # 在聚类前检查并清理 inf/NaN
    print("\n聚类前数据质量检查:")
    for col in features:
        n_nan = cluster_data[col].isna().sum()
        n_inf = np.isinf(cluster_data[col]).sum()
        if n_nan > 0 or n_inf > 0:
            print(f"  {col}: NaN={n_nan}, Inf={n_inf}")
            # 清理 inf/NaN
            cluster_data[col] = cluster_data[col].replace([np.inf, -np.inf], np.nan)
            cluster_data[col] = cluster_data[col].fillna(cluster_data[col].median())

    if len(cluster_data) >= 4:
        scaler = StandardScaler()
        regional_features_scaled = scaler.fit_transform(cluster_data[features])

        # KMeans聚类
        n_clusters = min(4, len(cluster_data) // 2)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
        cluster_data['cluster'] = kmeans.fit_predict(regional_features_scaled)

        # 将聚类结果合并回主表
        regional_stats['cluster'] = -1  # 默认值
        for idx, row in cluster_data.iterrows():
            mask = regional_stats['region_name'] == row['region_name']
            regional_stats.loc[mask, 'cluster'] = row['cluster']

        print("\n区域聚类结果:")
        for cluster in sorted(cluster_data['cluster'].unique()):
            regions_in_cluster = cluster_data[cluster_data['cluster'] == cluster]['region_name'].tolist()
            print(f"类别{cluster}: {', '.join(regions_in_cluster[:5])}{'...' if len(regions_in_cluster) > 5 else ''}")

    # 创建交互式图表
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('区域类目偏好热力图', '区域聚类分析', '价格敏感度分析', '区域渠道流量偏好'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.12
    )

    # 1. 类目偏好热图（Top 20区域 * Top 20类目）
    plot_region_cat = region_category[
        region_category['region_name'].isin(regional_stats.head(20)['region_name']) &
        region_category['cate_level_id'].isin(region_category['cate_level_id'].value_counts().head(20).index)
        ]

    if not plot_region_cat.empty:
        pivot_data = plot_region_cat.pivot(index='region_name', columns='cate_level_id', values='category_share')
        pivot_data = pivot_data.fillna(0)

        fig.add_trace(
            go.Heatmap(z=pivot_data.values,
                       x=pivot_data.columns,
                       y=pivot_data.index,
                       colorscale='YlOrRd',
                       showscale=True),
            row=1, col=1
        )

    # 2. 区域聚类散点图（如果有聚类结果）
    if len(cluster_data) >= 4 and len(cluster_data['cluster'].unique()) > 1:
        scatter_data = cluster_data[cluster_data['cluster'] != -1]
        if not scatter_data.empty:
            for cluster_id in scatter_data['cluster'].unique():
                cluster_subset = scatter_data[scatter_data['cluster'] == cluster_id]
                fig.add_trace(
                    go.Scatter(x=cluster_subset['avg_order_value'],
                               y=cluster_subset['user_penetration'],
                               mode='markers',
                               name=f'类别{cluster_id}',
                               marker=dict(size=cluster_subset['amt_gmv'] / 1e6,
                                           sizemode='diameter',
                                           sizemin=5,
                                           opacity=0.7)),
                    row=1, col=2
                )

    # 3. 价格敏感度分析
    plot_regions = regional_stats.head(30)
    fig.add_trace(
        go.Scatter(x=plot_regions['avg_order_value'],
                   y=plot_regions['user_penetration'],
                   mode='markers',
                   name='价格敏感度',
                   marker=dict(color='orange',
                               size=plot_regions['pv_uv'] / 1e4,
                               sizemode='diameter',
                               sizemin=5,
                               opacity=0.6)),
        row=2, col=1
    )

    # 4. 渠道偏好分析（Top 20区域）
    channel_regions = plot_regions.head(20)
    channel_data = df[df['region_name'].isin(channel_regions['region_name'])].groupby('region_name')[
        ['ztc_pv_uv', 'tbk_pv_uv', 'ss_pv_uv', 'jhs_pv_uv']].sum()

    if not channel_data.empty:
        channel_data = channel_data.div(channel_data.sum(axis=1), axis=0)
        # 转换为长格式绘制堆叠柱状图
        for i, col in enumerate(['ztc_pv_uv', 'tbk_pv_uv', 'ss_pv_uv', 'jhs_pv_uv']):
            fig.add_trace(
                go.Bar(x=channel_data.index,
                       y=channel_data[col],
                       name=['直通车', '淘宝客', '搜索', '聚划算'][i],
                       marker_color=px.colors.qualitative.Set2[i]),
                row=2, col=2
            )

    # 更新布局
    fig.update_layout(
        height=800,
        title_text="区域消费偏好特征分析",
        title_x=0.5,
        showlegend=True,
        font=dict(family="SimHei, Arial Unicode MS, DejaVu Sans", size=12),
        barmode='stack'
    )

    # 更新轴标签
    fig.update_xaxes(title_text="商品类目", row=1, col=1)
    fig.update_yaxes(title_text="区域", row=1, col=1)
    fig.update_xaxes(title_text="平均客单价", row=1, col=2)
    fig.update_yaxes(title_text="用户渗透率", row=1, col=2)
    fig.update_xaxes(title_text="平均客单价", row=2, col=1)
    fig.update_yaxes(title_text="用户渗透率", row=2, col=1)
    fig.update_xaxes(title_text="区域", row=2, col=2)
    fig.update_yaxes(title_text="流量占比", row=2, col=2)

    save_or_show(fig, 'regional_preferences.html')

    return region_category, regional_stats


# 5. 需求波动规律分析模块（Plotly交互版）

def analyze_demand_fluctuations(df, national_daily):
    """
    识别需求波动规律（交互式Plotly版）
    """
    print("\n" + "=" * 50)
    print("需求波动规律分析")
    print("=" * 50)

    # 时间序列分解（全国）
    national_daily.set_index('date', inplace=True)

    # 创建交互式图表
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('周需求模式', '节假日与非节假日需求对比', 'Top 20区域需求波动性', '月度需求趋势'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": True}]],
        vertical_spacing=0.12
    )

    # 1. 工作日vs周末
    weekday_gmv = df.groupby('day_of_week')['amt_gmv'].mean()
    fig.add_trace(
        go.Bar(x=weekday_gmv.index, y=weekday_gmv.values,
               name='周需求模式', marker_color='skyblue', opacity=0.8),
        row=1, col=1
    )

    # 2. 节假日对比
    holiday_comp = df.groupby('is_holiday')['amt_gmv'].mean()
    fig.add_trace(
        go.Bar(x=['非假日', '假日'], y=holiday_comp.values,
               name='节假日效应', marker_color=['green', 'red'], opacity=0.8),
        row=1, col=2
    )

    # 3. 区域波动性分析（基于Top 100区域）
    top_100_regions = df['region_name'].value_counts().head(100).index
    regional_volatility = df[df['region_name'].isin(top_100_regions)].groupby(['region_name', 'date']).agg({
        'amt_gmv': 'sum'
    }).reset_index()

    # 计算各区域的变异系数
    regional_cv = regional_volatility.groupby('region_name')['amt_gmv'].agg([
        'mean', 'std', lambda x: x.std() / x.mean()
    ]).rename(columns={'<lambda_0>': 'cv'}).reset_index()

    regional_cv = regional_cv.sort_values('cv', ascending=False)

    fig.add_trace(
        go.Bar(x=list(range(len(regional_cv.head(20)))), y=regional_cv['cv'][:20],
               name='区域波动性', marker_color='orange', opacity=0.8),
        row=2, col=1
    )

    # 4. 月度趋势
    monthly_trend = df.groupby('month').agg({
        'amt_gmv': 'sum',
        'num_gmv': 'sum'
    }).reset_index()

    fig.add_trace(
        go.Scatter(x=monthly_trend['month'], y=monthly_trend['amt_gmv'],
                   mode='lines+markers', name='GMV', line=dict(color='blue')),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=monthly_trend['month'], y=monthly_trend['num_gmv'],
                   mode='lines+markers', name='订单数', line=dict(color='red')),
        row=2, col=2, secondary_y=True
    )

    # 更新布局
    fig.update_layout(
        height=800,
        title_text="需求波动规律分析",
        title_x=0.5,
        showlegend=False,
        font=dict(family="SimHei, Arial Unicode MS, DejaVu Sans", size=12)
    )

    # 更新轴标签
    fig.update_xaxes(title_text="星期几 (0=周一)", row=1, col=1)
    fig.update_yaxes(title_text="平均GMV (元)", row=1, col=1)
    fig.update_xaxes(title_text="节假日", row=1, col=2)
    fig.update_yaxes(title_text="平均GMV (元)", row=1, col=2)
    fig.update_xaxes(title_text="区域排名", row=2, col=1)
    fig.update_yaxes(title_text="变异系数", row=2, col=1)
    fig.update_xaxes(title_text="月份", row=2, col=2)
    fig.update_yaxes(title_text="GMV (元)", color='blue', row=2, col=2)
    fig.update_yaxes(title_text="订单数量", color='red', secondary_y=True, row=2, col=2)

    save_or_show(fig, 'demand_fluctuations.html')

    # 时间序列分解（使用statsmodels）
    try:
        # 如果数据量太大，采样2/3数据
        if len(national_daily) > 365:
            decomp_data = national_daily['amt_gmv'].resample('D').mean().interpolate()
        else:
            decomp_data = national_daily['amt_gmv']

        decomposition = seasonal_decompose(decomp_data, model='additive', period=7, extrapolate_trend='freq')

        # 创建分解图表
        fig_decomp = make_subplots(
            rows=4, cols=1,
            subplot_titles=('观测值', '趋势', '季节性', '残差'),
            shared_xaxes=True,
            vertical_spacing=0.08
        )

        fig_decomp.add_trace(go.Scatter(x=decomposition.observed.index, y=decomposition.observed,
                                        mode='lines', name='观测值', line=dict(color='blue')), row=1, col=1)
        fig_decomp.add_trace(go.Scatter(x=decomposition.trend.index, y=decomposition.trend,
                                        mode='lines', name='趋势', line=dict(color='red')), row=2, col=1)
        fig_decomp.add_trace(go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal,
                                        mode='lines', name='季节性', line=dict(color='green')), row=3, col=1)
        fig_decomp.add_trace(go.Scatter(x=decomposition.resid.index, y=decomposition.resid,
                                        mode='lines', name='残差', line=dict(color='orange')), row=4, col=1)

        fig_decomp.update_layout(
            height=900,
            title_text="全国GMV时间序列分解",
            title_x=0.5,
            showlegend=False,
            font=dict(family="SimHei, Arial Unicode MS, DejaVu Sans", size=12)
        )

        fig_decomp.update_xaxes(title_text="日期", row=4, col=1)
        fig_decomp.update_yaxes(title_text="观测值", row=1, col=1)
        fig_decomp.update_yaxes(title_text="趋势", row=2, col=1)
        fig_decomp.update_yaxes(title_text="季节性", row=3, col=1)
        fig_decomp.update_yaxes(title_text="残差", row=4, col=1)

        save_or_show(fig_decomp, 'seasonal_decomposition.html')
    except Exception as e:
        print(f"时间序列分解失败: {e}")

    # 节假日效应
    holiday_effect = df.groupby(['is_holiday', 'day_of_week']).agg({
        'amt_gmv': 'mean',
        'num_gmv': 'mean',
        'pv_uv': 'mean'
    }).reset_index()

    holiday_effect['gmv_lift'] = holiday_effect.groupby('is_holiday')['amt_gmv'].transform(
        lambda x: x / x.mean() - 1
    )

    print("\n节假日效应:")
    print(holiday_effect)

    return holiday_effect, regional_cv


# 6. 交互式可视化模块（已优化）

def create_interactive_dashboard(df, regional_stats):
    """
    创建交互式仪表板（优化版）
    """
    print("\n正在生成交互式仪表板...")

    # 限制数据量防止内存问题
    plot_regional_stats = regional_stats.head(50)

    # 区域GMV分布
    fig = px.bar(plot_regional_stats, x='region_name', y='amt_gmv',
                 hover_data=['avg_order_value', 'unum_gmv', 'pv_uv'],
                 title='区域GMV分布 (Top 50)',
                 labels={'amt_gmv': 'GMV (元)', 'region_name': '区域名称'})
    fig.update_layout(xaxis_tickangle=-45)
    save_or_show(fig, 'interactive_gmv_distribution.html')

    # 时间序列交互图（按月聚合减少数据点）
    national_monthly = df.groupby(df['date'].dt.to_period('M')).agg({'amt_gmv': 'sum'}).reset_index()
    national_monthly['date'] = national_monthly['date'].dt.to_timestamp()

    fig = px.line(national_monthly, x='date', y='amt_gmv',
                  title='全国GMV月度趋势',
                  labels={'amt_gmv': 'GMV (元)', 'date': '日期'})
    save_or_show(fig, 'interactive_gmv_trend.html')

    # 区域偏好雷达图（限制为4个区域）
    from math import pi

    sample_regions = plot_regional_stats.head(4)['region_name'].tolist()
    categories = ['GMV份额', '客单价', '用户渗透', 'UV价值', '商品丰富度']

    # 标准化数据
    radar_data = plot_regional_stats.head(4).copy()
    for col in ['amt_gmv', 'avg_order_value', 'user_penetration', 'gmv_per_uv', 'item_id']:
        if col in radar_data.columns and radar_data[col].max() != radar_data[col].min():
            radar_data[col + '_norm'] = (radar_data[col] - radar_data[col].min()) / (
                    radar_data[col].max() - radar_data[col].min())
        else:
            radar_data[col + '_norm'] = 0

    fig = go.Figure()

    for i, region in enumerate(sample_regions):
        values = radar_data.iloc[i][
            ['amt_gmv_norm', 'avg_order_value_norm', 'user_penetration_norm',
             'gmv_per_uv_norm', 'item_id_norm']].tolist()
        values += values[:1]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill='toself',
            name=region
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1])
        ),
        title="区域特征雷达图对比 (Top 4)",
        showlegend=True
    )
    save_or_show(fig, 'interactive_radar_chart.html')

    print("✅ 交互式仪表板生成完成！")


# ==========================================
# 7. 主执行函数
# ==========================================

def main(file_path):
    """
    主执行函数
    """
    try:
        # 加载数据
        df = load_and_preprocess_data(file_path)

        # 全国总仓分析
        national_daily = analyze_national_warehouse(df)

        # 区域分仓分析
        regional_stats = analyze_regional_warehouse(df)

        # 消费偏好分析
        region_category, regional_stats = analyze_regional_preferences(df, regional_stats)

        # 需求波动分析
        holiday_effect, regional_cv = analyze_demand_fluctuations(df, national_daily)

        # 交互式仪表板
        create_interactive_dashboard(df, regional_stats)

        # 生成总结报告
        print("\n" + "=" * 60)
        print("分析报告总结")
        print("=" * 60)
        print(f"1. 全国总仓表现: 总GMV ¥{national_daily['amt_gmv'].sum() / 1e8:.2f}亿")
        print(f"2. 最佳表现区域: {regional_stats.iloc[0]['region_name']}")
        print(f"3. 最稳定区域: {regional_cv.iloc[-1]['region_name']}")

        n_clusters = len(regional_stats['cluster'].unique()) if 'cluster' in regional_stats.columns else 0
        print(f"4. 区域聚类: 识别出{n_clusters}类不同消费特征的区域群组")

        holiday_lift = (holiday_effect.loc[1, 'amt_gmv'] / holiday_effect.loc[0, 'amt_gmv'] - 1) * 100
        print(f"5. 需求规律: 节假日GMV提升{holiday_lift:.1f}%")

        # 保存分析结果
        output_results = {
            'national_daily': national_daily,
            'regional_stats': regional_stats,
            'region_category': region_category,
            'holiday_effect': holiday_effect,
            'regional_volatility': regional_cv
        }

        # 保存到Excel
        with pd.ExcelWriter('warehouse_analysis_results.xlsx') as writer:
            national_daily.to_excel(writer, sheet_name='全国日度数据')
            regional_stats.to_excel(writer, sheet_name='区域汇总统计')
            region_category.to_excel(writer, sheet_name='区域类目偏好')
            holiday_effect.to_excel(writer, sheet_name='节假日效应')
            regional_cv.to_excel(writer, sheet_name='区域波动性')

        print("\n💾 分析结果已保存至: warehouse_analysis_results.xlsx")

        # 在Console模式下提示图表保存位置
        if IN_CONSOLE:
            print(f"\n✅ 所有图表已保存到 '{os.path.abspath('charts')}' 文件夹")

        return output_results

    except Exception as e:
        print(f"\n❌ 分析过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# 执行入口

if __name__ == "__main__":
    # 设置数据文件路径（请根据实际情况修改）
    FILE_PATH = "../train_features.csv"

    # 检查数据文件是否存在
    if not os.path.exists(FILE_PATH):
        print(f"❌ 错误：未找到数据文件 '{FILE_PATH}'")
        print("请检查文件路径是否正确！")
        print("\n提示：您可以修改 FILE_PATH 变量为自己的数据文件路径")
        print("例如：FILE_PATH = '../data/your_dataset.csv'")
        sys.exit(1)

    # 执行分析
    results = main(FILE_PATH)