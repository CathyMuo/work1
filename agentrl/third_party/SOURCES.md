# 第三方代码的来源与改动

厂内只能拉取本仓库，所以把训练要用的第三方代码按最小范围收在这里。没有收入任何权重、数据和图片。

| 来源 | 提交 | 许可证 | 用了什么 |
|---|---|---|---|
| `github.com/langfengQ/verl-agent` | `20bd331bdbc9026a5668e11362178e10ab7400c8` | Apache-2.0 | `verl/` 的一个子集；GraphGPO 的状态图与优势计算；ALFWorld 的提示模板、动作解析和状态跟踪 |
| `github.com/liujunzhuo/SMRC-SD`（基于 verl-agent） | `6fb24338b220b55eef3e101aadc0ea63882f0dc0` | Apache-2.0 | “一整轮采样只同步一次权重”的作用域、采样种子可以外给；“先替它走几步”的做法只作参考，代码是重写的 |

许可证全文见 `LICENSE`，两个来源的 `Notice.txt` 相同，原样保留在 `Notice.txt`。每个文件保留原来的版权头；改过的文件在版权头后面用 `[agentrl]` 开头的几行写明改了什么。`agentrl/alf_text.py` 也改写自 verl-agent，说明在它的文件头。

## 会在厂内执行的部分里有什么

收入前逐个文件看过联网、下载、调用命令行和写盘的地方：

| 类别 | 原代码里有的 | 这里怎么处理 |
|---|---|---|
| 联网与下载 | 从 hdfs 或模型站点复制模型；wandb、swanlab、mlflow 等在线日志 | 全部去掉。模型只从本地目录读，日志只写本地文件。启动时另设 `HF_HUB_OFFLINE=1` 等离线变量，关掉 Ray 与 vLLM 的使用统计 |
| 网络端口 | 工作进程用 `socket` 取一个空闲端口，供本机四个进程互相连接 | 保留，只在本机内使用 |
| 调用命令行 | hdfs 命令、ROCm 查询 | 全部去掉。自有代码里只有自检调用 `nvidia-smi`，以及冒烟和队列脚本启动本仓库自己的 Python 模块 |
| 写盘 | 检查点；`log_to_file` 往 `logs/` 写日志；`DataProto.save_to_disk` | 检查点只写到运行目录。后两个函数还在文件里，但没有任何地方调用 |
| 删除文件 | 检查点管理器自动删旧检查点 | 去掉。旧检查点由 `agentrl/train.py` 删，只删本次运行自己写的 `ckpt/uNNNN` |
| 执行任意代码 | `trust_remote_code` | 保留参数，固定传 `False` |

另外，Ray 自己会在系统临时目录建会话目录；textworld 打开游戏时会在系统临时目录放一份规划库的副本。

## 逐文件清单

“原文散列”是来源文件 SHA-256 的前 16 位。没有写改动的文件与来源一致（最多差文件末尾一个换行）。

| 这里的文件 | 来源文件 | 原文散列 | 行数 | 改动 |
|---|---|---|---|---|
| `verl/protocol.py` | `verl/protocol.py` | `49500f352ed4d54d` | 898 → 898 | 原样 |
| `verl/single_controller/__init__.py` | `verl/single_controller/__init__.py` | `bc8a469c28cee85f` | 26 → 26 | 原样 |
| `verl/single_controller/base/__init__.py` | `verl/single_controller/base/__init__.py` | `90b679f1bb261ca6` | 18 → 18 | 原样 |
| `verl/single_controller/base/worker_group.py` | `verl/single_controller/base/worker_group.py` | `3ec541b5332da2d8` | 248 → 248 | 原样 |
| `verl/single_controller/base/register_center/__init__.py` | `verl/single_controller/base/register_center/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/single_controller/base/register_center/ray.py` | `verl/single_controller/base/register_center/ray.py` | `94b1003e314155fd` | 38 → 38 | 原样 |
| `verl/single_controller/ray/__init__.py` | `verl/single_controller/ray/__init__.py` | `417d3731d4c7ffa3` | 17 → 17 | 原样 |
| `verl/trainer/__init__.py` | `verl/trainer/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/trainer/ppo/__init__.py` | `verl/trainer/ppo/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/utils/checkpoint/__init__.py` | `verl/utils/checkpoint/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/utils/device.py` | `verl/utils/device.py` | `c1524b64573baaea` | 95 → 95 | 原样 |
| `verl/utils/debug/__init__.py` | `verl/utils/debug/__init__.py` | `6dc67ebdbc60ca6c` | 18 → 18 | 原样 |
| `verl/utils/debug/performance.py` | `verl/utils/debug/performance.py` | `cfb7c665827aa6e3` | 105 → 105 | 原样 |
| `verl/utils/logger/__init__.py` | `verl/utils/logger/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/utils/logger/aggregate_logger.py` | `verl/utils/logger/aggregate_logger.py` | `ff89cf1096a5322a` | 65 → 65 | 原样 |
| `verl/utils/logging_utils.py` | `verl/utils/logging_utils.py` | `72f6abe76274ecee` | 32 → 32 | 原样 |
| `verl/utils/torch_dtypes.py` | `verl/utils/torch_dtypes.py` | `fc10a925f0ff4c1d` | 82 → 82 | 原样 |
| `verl/workers/__init__.py` | `verl/workers/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/workers/actor/__init__.py` | `verl/workers/actor/__init__.py` | `3053474474716dc5` | 18 → 18 | 原样 |
| `verl/workers/actor/base.py` | `verl/workers/actor/base.py` | `fe023ef5dece8e91` | 67 → 67 | 原样 |
| `verl/workers/rollout/base.py` | `verl/workers/rollout/base.py` | `d59145537f10a1b8` | 35 → 35 | 原样 |
| `verl/workers/sharding_manager/__init__.py` | `verl/workers/sharding_manager/__init__.py` | `e65abd77db034b4f` | 13 → 13 | 原样 |
| `verl/workers/sharding_manager/base.py` | `verl/workers/sharding_manager/base.py` | `23a713b4f06336e6` | 32 → 32 | 原样 |
| `verl/__init__.py` | `verl/__init__.py` | `3d8e12b78a037adb` | 60 → 34 | 去掉从 ModelScope 下载模型的分支；去掉昇腾版本检查 |
| `verl/utils/__init__.py` | `verl/utils/__init__.py` | `6949d080c6362fcf` | 18 → 18 | 原样 |
| `verl/utils/tokenizer.py` | `verl/utils/tokenizer.py` | `f2d489cc98e2be2b` | 83 → 83 | 原样 |
| `verl/single_controller/base/decorator.py` | `verl/single_controller/base/decorator.py` | `415b902af758e6c2` | 547 → 353 | 去掉 Megatron 的五种分发方式 |
| `verl/single_controller/base/worker.py` | `verl/single_controller/base/worker.py` | `1226d953f4199bd6` | 335 → 323 | 取本机地址先用 Ray 的公开接口，没有再退回原来的私有接口；去掉 AMD 显卡分支 |
| `verl/single_controller/ray/base.py` | `verl/single_controller/ray/base.py` | `1475aab07df18a9b` | 819 → 826 | 查询进程状态的接口改为用到时再导入（新版 Ray 挪了位置）；只有一个资源组时不再查各节点地址 |
| `verl/utils/ray_utils.py` | `verl/utils/ray_utils.py` | `285ae6cf8d2f8149` | 92 → 44 | 只留 ray_noset_visible_devices |
| `verl/trainer/ppo/core_algos.py` | `verl/trainer/ppo/core_algos.py` | `5043f97b87b00ab5` | 714 → 230 | 只留 GRPO 优势、策略损失、KL 惩罚和损失汇总四个函数 |
| `verl/utils/py_functional.py` | `verl/utils/py_functional.py` | `64b32ddbf7c5490b` | 278 → 126 | 去掉超时装饰器、NestedNamespace 和配置转换函数 |
| `verl/utils/torch_functional.py` | `verl/utils/torch_functional.py` | `6b3cc213cb26668e` | 719 → 251 | 只留训练用到的十三个函数 |
| `verl/utils/model.py` | `verl/utils/model.py` | `eb493ec8a924ca77` | 448 → 102 | 只留读模型配置和报参数量的函数 |
| `verl/utils/fsdp_utils.py` | `verl/utils/fsdp_utils.py` | `b2a9ef9df5a75f84` | 489 → 235 | 去掉并行读权重、第二版 FSDP 的装配和 LoRA 取参函数 |
| `verl/utils/seqlen_balancing.py` | `verl/utils/seqlen_balancing.py` | `330e5082c3b0779c` | 295 → 264 | 去掉一个只写日志的函数 |
| `verl/utils/checkpoint/checkpoint_manager.py` | `verl/utils/checkpoint/checkpoint_manager.py` | `5ff9f3d412aedad6` | 171 → 92 | 去掉 hdfs 参数和自动删除旧检查点的函数（旧检查点由 agentrl 的训练脚本管理） |
| `verl/utils/checkpoint/fsdp_checkpoint_manager.py` | `verl/utils/checkpoint/fsdp_checkpoint_manager.py` | `8c552fae85be2a07` | 252 → 174 | 去掉 hdfs、读完即删、轮换旧检查点和另存整份模型的分支 |
| `verl/workers/actor/dp_actor.py` | `verl/workers/actor/dp_actor.py` | `38cdd5545a62aeb8` | 447 → 404 | 去掉长序列并行（Ulysses）分支；去掉 GSPO 损失；没有 flash-attn 时不再导入失败，改为用到才报错 |
| `verl/workers/rollout/__init__.py` | `verl/workers/rollout/__init__.py` | `4e772ac911483c3f` | 19 → 20 | 只留 vLLM 采样 |
| `verl/workers/rollout/vllm_rollout/__init__.py` | `verl/workers/rollout/vllm_rollout/__init__.py` | `504f49b0c2424855` | 52 → 17 | 去掉 0.6.3 及更早 vLLM 的分支和 AMD 分支，只留 SPMD 方式 |
| `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | `126457ed031f0172` | 451 → 309 | 去掉旧版 vLLM、Megatron、LoRA、图片和异步采样分支；引擎的 seed 不再当作每条请求的 seed（照 SMRC-SD 提交 6fb2433 的改法），否则同组八条会一模一样 |
| `verl/workers/sharding_manager/fsdp_vllm.py` | `verl/workers/sharding_manager/fsdp_vllm.py` | `d96e95942a2dd59d` | 292 → 178 | 去掉 LoRA、混合专家和 0.6.3 及更早 vLLM 的分支；采样随机种子可以从外面给（照 SMRC-SD 提交 6fb2433 的改法） |
| `verl/workers/fsdp_workers.py` | `verl/workers/fsdp_workers.py` | `f3ab11f38ac0886f` | 1471 → 644 | 只留 ActorRolloutRefWorker；去掉价值网络、打分模型、LoRA、图文模型、sglang、第二版 FSDP、Ulysses、Liger 和余弦学习率；去掉 hdfs 与复制模型的步骤，模型直接从本地目录读；加入“一整轮采样只同步一次权重”的作用域（取自 SMRC-SD 提交 6fb2433 的同名文件）；注意力实现可以在配置里改（默认仍是 flash_attention_2） |
| `graphgpo/core_graph.py` | `recipe/GraphGPO/core_graph.py` | `4dfe370d878d7c79` | 903 → 367 | 来源文件没有许可证头，这里按来源仓库的 LICENSE 与 Notice 补上；去掉画图和分析函数（连同 networkx、matplotlib 依赖）、调试用的找路函数；compute_graph_path_returns 改为返回 numpy 数组，由调用方转成张量；没有 torch 时也能导入（只能建图和算每步回报） |
| `graphgpo/core_gigpo.py` | `gigpo/core_gigpo.py` | `fa709b91baf2331c` | 385 → 233 | 只留 GraphGPO 用到的四个函数；去掉按相似度合并观测的分支（官方配置就没有开）和打印；没有 torch 时也能导入 |
| `verl/version/version` | `verl/version/version` | - | - | 原样 |
