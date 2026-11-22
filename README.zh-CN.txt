双向并行版本（2026-10-30）
正向启动：bash run_search.sh
反向启动：bash run_search_reverse.sh
两侧分别使用当前环境全部可见GPU，每卡4个环境。无需手工填写GPU数量。
正向运行原计划第1--20000行，反向运行第20000--1行。每侧均可独立跑满2万组。
允许两侧重复计算相同参数；两侧都跑完共4万次计算，但仍是2万组独立参数组合。
两侧使用相同candidate_key以便合并对照；统计不同粉末组合时应按candidate_key去重。
这指计划行顺序，不是七个物理参数同时从小到大/从大到小。
每侧使用自己的结果目录、锁和分片配置；可在两台没有共享存储的机器上同时运行。
只启动其中一个脚本也能完成全部2万组。两台机器可以有不同GPU数量。
同一机器同时启动两侧且不限制GPU，会叠加为每卡8个环境；可用GPU_LIST为两侧分配不同卡。
各侧续跑需保持该侧原总分片数；使用原方向脚本再次启动即可。
检查启动配置：bash run_search.sh --check 或 bash run_search_reverse.sh --check，不运行仿真。
原先单向和双向各1万组版本的输出目录保留；本版使用新的full_v2目录，不自动迁移旧结果。

0.3mm原2万组粉末：测量盘静摩擦4、漏斗静摩擦0.1的配对重测

用途
逐条沿用原search_d0p3mm_auto_gpu_high_aor计划，共20000次。
不重新采样，不缩小边界，不改变粉末参数、初始随机种子或三聚体比例。
粒子数从原4500改为2000；重新计算球体/三聚体数量。粒子数和装置摩擦同时改变，
新旧AoR差异不能只归因于摩擦。保留种子不代表不同粒子数下初始排列完全相同。
原规模：1000组基础六参数组合 × 四个三聚体比例 × (原样本+4组10%扰动)。
基础三聚体比例3%、12%、21%、30%，原扰动后的实际比例也原样保留。
每个新结果search_plan_row.reference_candidate_key指向旧样本。

一键运行（10243服务器）
bash /data/260010243/Adaptive_Powder_AoR_8GPU_InertiaAudit/Plate4_Paired_Search/run_search.sh

只检查，不启动仿真
bash /data/260010243/Adaptive_Powder_AoR_8GPU_InertiaAudit/Plate4_Paired_Search/run_search.sh --check

运行环境
脚本自动激活/opt/miniconda3中的isaaclab3；其它机器可设置CONDA_HOME、CONDA_ENV或CONDA_SH。
默认使用当前CUDA环境可见的全部GPU，每卡4个进程；每进程串行复用一个Isaac环境。
优先GPU_LIST，其次CUDA_VISIBLE_DEVICES，否则使用激活环境实际可见的CUDA设备数量。
不会因CUDA_VISIBLE_DEVICES=-1或空值而擅自使用其它卡。
可选GPU_LIST=0,2；可选PROCESSES_PER_GPU=2以降低并发。
可选--max-hours 12控制每个worker的运行时长；未设置则跑完全部剩余样本。

配置
唯一可编辑配置为search_config.json。reference目录是不可改写的原始计划/配置证据。
固定：0.3mm、2000粒、25D测量盘、35D下落高度、40D漏斗、8D出口、质量缩放50。
原legacy_sphere滚阻限幅、dt=1ms、最长观察15s、最短2s、连续3次稳定均保持原协议。
原释放合格阈值75%保持不变，不能把计算成功status=ok当作AoR质量合格。
粉末-测量盘静摩擦4.0；粉末-漏斗/闸门/底部收集盘静摩擦0.1。
动摩擦仍为各接触静摩擦乘以该样本原来的共享动/静摩擦比例；不是固定动摩擦。
底部收集盘沿用最近低漏斗试验的装置设置，落至其上的粉末仍使用原冻结机制。

原参数范围
粉末间静摩擦0.30--2.20；动/静比例0.55--0.95。
线性阻尼0--0.24；角阻尼0--12。
黏附键合数0--2.20；滚动阻力系数0--0.35。
已存在的实际样本值全部沿用，包括原来的参数边界裁剪和三聚体扰动。
除已明确指定的2000颗粒外，若要修改物理协议/粉末参数，此配对脚本会拒绝，需另立新的实验。

断点续跑
再次运行同一bash命令即可。每个完成样本单独保存JSON，未完成或error样本重新运行。
停止中的最后一个未完整写出的样本会重跑；已经写出的有效JSON不会重复执行。
完成的无效粉堆也是完成样本，保留quality_ok=false及失败原因，不无限重跑。
续跑前校验代码、配置、计划哈希，以及每条已完成记录的参数、接触摩擦、原样本映射。
禁止把旧2万组结果复制到新结果目录。旧结果不会作为新协议的已完成结果跳过。
首次启动后总分片数固定；更换卡数时必须调整每卡进程数保持原总分片数。
互斥锁阻止同目录重复启动。Ctrl+C或SIGTERM终止本启动器拥有的worker进程组。
也可在输出目录创建STOP_REQUESTED停止；续跑前需明确删除该文件。
脚本/配置更改后必须使用新输出目录，避免混合协议。

输出目录
默认：本文件夹/outputs/paired_d0p3mm_n2000_plate4_bidirectional_full_v2/forward/ 或 reverse/
可选--output-root另指定一个全新的根目录；程序自动追加forward/或reverse/。
manifest.json：输入和代码哈希。
plan.jsonl：新计划；old_new_key_mapping.json：新编号到原编号的对应表。
effective_config.json：冻结的完整配置；topology.json：总分片数。
results/shard_N/candidates/新编号.json：单样本结果及完整参数。
results/shard_N/raw_results.jsonl：追加日志；重试可能重复，统计以candidate JSON去重为准。
results/shard_N/progress.json：进度；logs/shard_N.log：运行日志。
run_status.json：完成、停止或失败状态。
此脚本不保存每一步轨迹。重放时应携带对应样本JSON、effective_config.json及本包engine代码。

验证边界
test_search.py不启动Isaac，检查2万组配对一致性、真实batch函数的参数应用、接触摩擦编码、
GPU可见性、旧结果混入拒绝以及输入被改动时拒绝续跑。
--check只检查CUDA可见性与启动配置，不运行物理仿真。
本包使用此前已运行验证的独立盘面摩擦仿真代码；本次未自动启动新的正式搜索。
