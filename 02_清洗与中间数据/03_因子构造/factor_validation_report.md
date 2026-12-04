# 申万版任务二：因子构造与校验

## 数据与口径

- 行业分类：申万一级行业（SW2021）
- 初始信号区间：2014-01至2023-12，共120个月
- 每期回看20个交易日，月频信号
- 股票池：全A、上市满6个月、剔除ST及摘帽3个月内、20日停牌不超过5日
- 个股收益：CSMAR Dretwd
- 成交量：CSMAR Dnshrtrd
- 行业收益：Tushare sw_daily的pct_change/100

## 因子公式

- ICM：按个股过去20日收益最高5日，对申万行业收益按权重 w_k = 2^(-(k-1)/(n-1)) 加权。
- VICM：按个股过去20日日收益×成交量最高5日加权。
- VICR：按个股过去20日日收益×成交量最低15日加权。
- CMC = VICM − VICR。

## 校验

- 因子面板：378,982行
- 月份：120
- 平均股票数：3158.2
- 因子缺失：{'ICM': 813, 'VICM': 813, 'VICR': 813, 'CMC': 813}
- 重复日期+股票：0
- CMC恒等式最大误差：2.220e-16
- 2014-01全股票池可计算覆盖率：60.31%
- 2014-02全股票池可计算覆盖率：59.74%
- 2014-03—2023全股票池平均可计算覆盖率：91.79%
- 2014-02存在813条因子缺失，原因是9个新增申万行业缺少完整20日历史；主检验从2014-03开始。

## 输出

- factor_panel.csv.gz
- factor_monthly_summary.csv
- factor_monthly_coverage.csv
- factor_distribution.csv
- factor_correlation.csv
- factor_monthly_mean.png
- factor_distribution.png
- manual_validation_000001_2023-12-29.csv
