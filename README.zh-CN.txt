Plate4 1200种粉末 × 3个粉末–勺面摩擦：固定8mm试探采集

一键启动（Linux，前台占用终端）：
  cd /data/260010243/Powder_Probe_Plate4_1200x3_20261116
  bash run_forward.sh
反向启动：
  bash run_reverse.sh
续跑使用上述任一命令，不重新抽样，不覆盖完成记录。
另一终端查询进度：
  bash run_forward.sh --status
只检查任务配置，不调用仿真：
  bash run_forward.sh --dry-run

默认全部可见5090，每卡8个独立Isaac进程，每进程12环境；每卡96环境，4张卡共32进程、384环境。
已完成单卡8×12高三聚体压力测试，288次执行均有效；显存峰值26.25GiB，主机内存峰值25.60GiB。
多卡并行仍需整机CPU和内存足够；单卡结果不能保证四卡吞吐线性增长。
WORKERS_PER_GPU可调整每卡并行进程数，ENVS_PER_WORKER可调整每进程环境数；默认8和12。
遵守CUDA_VISIBLE_DEVICES与GPU_IDS，不自动回退其他型号。
PYTHON_BIN可指定Isaac Lab环境的Python，默认/opt/miniconda3/envs/isaaclab3/bin/python。
每个进程只创建一次Isaac应用和场景；每批12个组合完成后退出，再换下一批，避免反复在同一应用中重建场景。
正式清单300批，每批12组合×24试验=288次。启动耗时随硬件变化，不预设总时长。

正向/反向是同一张清单按AoR批次从低到高/从高到低领取，shake始终负X往返。
两者共享runs/collection_v1、任务锁和结果。两台机器若共享该目录，可从两端同时收集；相遇跳过已完成或已锁定批次。
依赖共享文件系统正确支持POSIX flock和原子重命名；仅异步文件复制的目录不能充当共享锁服务。
同一台4卡机器若希望同时从两端开始，需分配互不重叠的卡，在两个终端分别执行：
  GPU_IDS=0,1 bash run_forward.sh
  GPU_IDS=2,3 bash run_reverse.sh
单独运行任一入口已会使用全部可见5090，无须把两个默认入口同时启动。
GPU锁防止本采集器在同一显卡上重复启动；不检查或停止其他训练进程。
每批内部按固定动作顺序执行，反向只改变批次顺序，不改参数/种子/动作。

冻结抽样：
来自Plate4完整20,000组forward快照，通过quality_ok、settled、release>=.99、stationary>=.95、edge=1、fitbins>=4、R²>=.98。
合格且七参数唯一：25–30度918组、30–35度1038组、35–40度567组。
每5度档按AoR排序分四个等数量层，每层按七参数归一化距离做最远点采样100组，合计每档400、总1200组。
种子20261116。清单已生成，启动不重新执行build_manifest.py。
每种粉末勺面静摩擦区间[0.15,0.30+0.25*粉末静摩擦]，三等宽档各均匀随机抽一个值。
这是采样先验，不是已经标定的物理规律。勺面动摩擦=勺面静摩擦×原粉末动静比，因此动摩擦可小于0.15。
所有原始ID、AoR、质量检查、参数、参考粉末族ID都保留；inputs/selected_aor_records.jsonl.gz保存1200条原AoR记录。
训练划分至少按base_powder_id分组，建议按split_group_id（同一参考粉末及扰动家族）分组，避免相似样本泄漏。

8个动作，每个动作3次独立装填：
  shake8mm；速度0.10：Incline0、5、10、15度。
  shake8mm；速度0.15：Incline5、10、15、20度。
每组合24次，共3600组合、86400次，正反两端共同完成这一总数，不是各自再采86400次。

协议：独立reset及原准备动作 -> 记录M0 -> Incline -> 立刻shake负X完整往返 -> 立刻恢复-3度初始pitch -> 静置0.5秒 -> 记录M1。
Incline/恢复速度固定0.15。倾斜后与shake后都没有静置；无动作末尾roll。
reset准备沿用初始静置0.5秒、15度roll往返（速度0.25）；动作角度沿用环境定义。
沿用已修复摩擦的运动学目标驱动与独立粒子–粒子/粒子–勺面接触框架；环境源文件原样复制，未改变轨迹/物理参数。
0.3mm，1560刚体颗粒，密度2000kg/m³，数值质量倍增50，恢复系数0，球体/三聚体混合。
同一基础粉末的3种摩擦与8个动作共用对应重复编号的初始装填种子；每次仍独立reset并测量M0，不假定最终装填质量完全一致。

断点、质检和数据：
每完成一个动作的一次重复（最多12环境）即fsync写检查点，主调度器核对日志、参数、种子、阶段和质量后原子提交。
Ctrl+C、终端断开、重启后，保留已提交检查点，每个在运行的进程最多重做当时未提交的一批动作；改变GPU数量或WORKERS_PER_GPU不影响续跑。
ENVS_PER_WORKER改变会改变批次划分，已有正式目录拒绝这种续跑；如确需更改应另外处理，不能混接。
兼容旧ENVS_PER_GPU环境变量及--envs-per-gpu参数，其含义仍是每个进程的环境数；推荐使用新的明确名称。
contract.json中的历史字段envs_per_gpu仍用于固定每批环境数；启动日志另列workers_per_gpu、envs_per_worker和总环境数。
每个子进程继承任务和GPU锁；父调度器意外消失后，仍运行的子进程继续持锁，防止第二份抢跑。
出现接触patch溢出、CUDA错误等即停止，不自动增加缓冲、不静默跳过。故障前已提交的独立试验保留，故障当前未提交试验重跑。
质量增加单独标为valid=false，保存原始质量及未截断比例；不会删除异常或把异常计为有效训练样本。
结果应同时看completed_trials和valid_trials；完整采完且有异常时完成状态为complete_with_flagged_trials。
保存reset后、Incline后、shake后、回正稳定后的质量，各阶段仿真耗时和实际耗时，运行日志、摩擦材质审计。
全部完成自动校验唯一组合并汇总为runs/collection_v1/endpoint_records.jsonl；completion.json包含计数和SHA256。
正式结果一行一个粉末–摩擦组合，含24条probes及来源参数。已有旧版6动作感知训练器需要适配8动作格式后再训练，不能直接混入旧协议数据。
normalized_record沿用旧感知归一化：[Incline/30,(shake_mm-2)/14,(speed-.1)/.15,retention]。
绝对参数始终另存；本次范围变窄不重新压缩归一化到0–1。
模拟质量单位kg，mass_scale=50另列，不能把模拟质量直接当真机克数。

独立小规模冒烟测试（不写正式采集目录）：
  bash run_forward.sh --smoke
只用第一批组合做两端动作，用于检查摩擦绑定、物理执行、日志和落盘；只有一个批次，实际只会启动一个Isaac进程。
模拟续跑检查：
  bash run_forward.sh --smoke --step-limit 1 --max-batches 1
  bash run_reverse.sh --smoke
离线测试：
  "$PYTHON_BIN" -m unittest -v test_collection

环境来源、哈希：environment_source.json。所有.sh为UTF-8无BOM、LF换行。
本目录是独立副本，不修改既有训练、旧试探库或Plate4 AoR测量结果。
