# 0.3 mm Original · 安息角测量
Plate4 用 2,000 个直径 0.3 mm 的刚体颗粒测量安息角。测量盘静摩擦系数为 4.0，漏斗与闸门为 0.1。冻结的 20,000 组候选、原始随机种子和测量引擎随分支提供。
    
在装有 Isaac Lab 的 Linux 环境运行 `bash run_search.sh`。反向采集使用 `bash run_search_reverse.sh`。并行与续跑配置见 [采集协议](README.zh-CN.txt)。

下游试探库从正向结果的 25–30°、30–35° 和 35–40° 三档各取 400 种粉末。入选的实测 AoR 记录随 [试探模块](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/probes/inputs) 提供。
