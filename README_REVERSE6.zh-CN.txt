反向搜索：默认每张可见GPU运行6个环境

启动：
bash /data/260010243/Adaptive_Powder_AoR_8GPU_InertiaAudit/Plate4_Paired_Search/run_search_reverse_6env.sh

只检查启动配置，不运行仿真：在上述命令末尾添加 --check。
继续自动激活isaaclab3，使用全部当前可见GPU。GPU_LIST/CUDA_VISIBLE_DEVICES仍可限制范围。
若显式设置PROCESSES_PER_GPU，该环境变量优先于本入口默认的6。
仍运行完整2万组，按原计划从尾到头；0.3mm、2000颗粒、盘面静摩擦4、漏斗0.1。

结果目录：
本文件夹/outputs/paired_d0p3mm_n2000_plate4_reverse6_v1/reverse/
新目录避免与原反向搜索的分片数冲突；不自动迁移旧结果。
重复执行同一命令可续跑，但本目录首次运行后总分片数必须保持一致。

正向仍使用run_search.sh，默认每卡4个环境。
原run_search_reverse.sh仍保留每卡4环境入口，避免修改原运行所校验的文件。
同一批GPU上若正向4环境与新反向6环境同时运行，将合计每卡10个环境。
目前只验证脚本和GPU识别，没有完成每卡6环境的仿真负载测试。
增加并发不一定提高吞吐量，也不代表此前反向停止的问题已解决。
