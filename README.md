<div align="center">

# CoEvoAgent
### 基于强化学习的技能与策略协同进化 Web Agent 框架

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![GRPO](https://img.shields.io/badge/RL-LoRA%20%2B%20GRPO-7257D9)
![WebShop](https://img.shields.io/badge/Environment-WebShop-00897B)
[![License](https://img.shields.io/badge/License-MIT-334155)](LICENSE)

[实验成果](#实验成果) · [运行原理](#运行原理) · [快速开始](#快速开始) · [实验设计](#实验设计) · [代码导航](#代码导航)

</div>

**当 Web Agent 买错商品时，应该给它一个更好的工具，还是教它在正确的时机使用已有工具？**

CoEvoAgent 在 WebShop 中交替做这两件事。外层从学生模型的失败轨迹中发现能力缺口，生成并验证可复用的浏览器技能。内层固定技能库，让学生模型通过多轮交互学习何时搜索、比较、选规格和下单。下一轮再从新策略仍然犯的错误出发。

## 实验成果

> **在同一批 50 道 WebShop 任务上，π5 将 7B 模型的平均奖励从 0.0946 提升至 0.8953，满分任务从 4 道增至 36 道。**
>
> 按平均奖励排名，**π5** 在已比较的版本中表现最好。**π6** 则拿到了最高满分率，达到 **74%（37/50）**。

| Qwen2.5-Coder-7B-Instruct | 平均奖励 ↑ | 满分率 ↑ | 满分任务 ↑ | 策略输出错误 ↓ |
| :--- | ---: | ---: | ---: | ---: |
| 未训练基线 + 初始技能库 | 0.0946 | 8% | 4 / 50 | 42 |
| π1 · 固定初始技能库，完成 20 轮 GRPO | 0.7851 | 46% | 23 / 50 | 0 |
| π4 | 0.8210 | 60% | 30 / 50 | 0 |
| **π5 · 平均奖励最高** | **0.8953** | 72% | 36 / 50 | 0 |
| π6 · 满分率最高 | 0.8900 | **74%** | **37 / 50** | 0 |

**π5 的提升来自哪里？** 固定 π4 策略，换用新技能库后，平均奖励提高了 0.0318。固定新库继续训练策略，又提高了 0.0425。两步合计多拿了 6 道满分，平均步数从 4.26 降至 4.08。

<details>
<summary><strong>展开查看 π4 → π6 的配对实验与评测口径</strong></summary>

| 对照条件 | 平均奖励 | 满分率 | 平均步数 |
| :--- | ---: | ---: | ---: |
| π4 + π4 技能库 | 0.8210 | 60% | 4.26 |
| π4 + π5 技能库 | 0.8528 | 68% | 4.06 |
| π5 + π5 技能库 | **0.8953** | 72% | 4.08 |
| π6 + 同一技能库 | 0.8900 | **74%** | 4.12 |

**为什么 π6 多拿一道满分，平均奖励却略低？** 两版的技能库哈希和评估配置一致，47 道题得分相同。π6 将一道题从 0.2500 提高到 1.0000，但另外两道分别从 0.8571 降至 0.2857、从 0.4444 降至 0。合计平均奖励下降 0.0053。

以上各组使用相同的 50 个任务 ID 与指令。平均奖励包含部分得分，满分率只统计获得满分的任务。该测试集已用于历史失败分析，以上为项目内回顾性对比，尚需在全新留出集上验证泛化效果。

</details>

## 运行原理

```mermaid
flowchart LR
    A[学生策略 + 当前技能库] --> B[分析失败轨迹]
    B --> C[折扣 UCB 选择探索主题]
    C --> D[Teacher 合成候选技能]
    D --> E{固定策略配对验证}
    E -->|平均奖励提升| F[接纳新版本]
    E -->|持平或退化| G[保留原版本]
    F --> H[冻结技能库]
    G --> H
    H --> I[多轮 LoRA-GRPO]
    I --> J[验证并选择策略]
    J --> A
```

以「预算内买到指定颜色和尺码的商品」为例，轨迹能区分两类失败。

- **工具缺能力**。搜索工具只返回第一件商品。Teacher 可以提出比较多个候选的技能，先通过依赖、去重与回放检查，再让同一个学生模型在同一批任务上分别使用新旧库。只有平均奖励提高才接纳。
- **策略没用好工具**。已有规格选择工具，但模型选完颜色就下单。内层让模型针对同一任务尝试多条路径，比较组内奖励，只训练模型生成的动作 token，网页内容和工具回执作为观察保留。

### 三个关键设计

| 机制 | 如何工作 |
| --- | --- |
| 分层技能库 | 原子技能封装单步操作，组合技能编排工作流。依赖图支持级联回归，调用卡片与维护笔记分离。 |
| 失败驱动的探索 | 根据近期失败和历史收益分配探索机会，让长期无收益的主题休眠，并跟踪新出现的失败类型。 |
| 可恢复的训练 | 保存采样时的 token ID、轨迹与优化器状态。超长输入优先移除旧工具交互，中断后可复用已完成的轨迹。 |

## 快速开始

以下命令在本机启动实验面板，可先查看界面和运行测试，无需下载 7B 权重。

```bash
git clone https://github.com/Jinniandongtian/CoEvoAgent.git
cd CoEvoAgent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
```

打开 [本地 Dashboard](http://127.0.0.1:8000) 查看实验进度、技能变更和评估对比。新克隆的仓库不含历史日志。面板可启动任务和操作本地文件，请仅在可信网络使用。

```bash
# 在项目根目录运行上下文保护测试
python -m unittest discover -s tests -p 'test_rl_context.py'

# 查看联合训练入口与参数
python -m skillweaver.rl.hierarchical_pipeline --help
```

**训练准备**　需要 WebShop 数据与服务、Qwen 基座、初始技能库、Student 适配器和 Teacher API 配置。参考 [训练依赖](scripts/rl/requirements-train.txt) 与 [联合配置](configs/rl/joint_webshop.json) 选择匹配的 CUDA 环境。部署脚本沿用历史目录名 `$SW_TRAIN_ROOT/SkillWeaver`，Python 包名保留为 `skillweaver`。使用远程同步前请替换示例服务器配置，密钥仅保存在本地。

## 实验设计

| 数据分区 | 用途 |
| --- | --- |
| `train_explore` | 探索网页、合成技能 |
| `train_feedback` | 新旧技能库配对验证、策略选优 |
| `train_rl` | 采样交互轨迹、更新策略 |
| `test` | 冻结后的最终评估，不参与技能准入和模型选优 |

联合配置中，内层每轮采样 **8 个任务 × 6 条轨迹**，每 24 条轨迹进行一次优化，默认训练 8 轮、每 2 轮验证。轨迹包含多个浏览器决策步。比较不同代际时，可固定策略替换技能库，再固定技能库替换策略，分别观察两者带来的变化。

## 代码导航

| 入口 | 内容 |
| --- | --- |
| [课程调度](skillweaver/rl/curriculum_bandit.py) · [外层探索](skillweaver/rl/train_outer_webshop.py) | 从失败主题到技能准入 |
| [技能库](skillweaver/knowledge_base/) · [质量门控](skillweaver/evolution/) | 技能契约、版本管理、去重与回放 |
| [工具执行](skillweaver/execution/tool_dispatcher.py) | 单次调用、批量技能序列与执行回执 |
| [采样策略](skillweaver/rl/local_policy.py) · [GRPO](skillweaver/rl/grpo.py) | 批量生成、动作概率与梯度更新 |
| [联合流程](skillweaver/rl/hierarchical_pipeline.py) · [多代调度](scripts/rl/run_joint_series.py) | 训练、验证、评估及跨代衔接 |

## 致谢与许可

本项目在 [SkillWeaver](https://github.com/OSU-NLP-Group/SkillWeaver) 的技能学习框架上扩展，使用 [WebShop](https://github.com/princeton-nlp/WebShop) 作为购物任务环境。项目代码采用 [MIT License](LICENSE)，外部模型和数据集遵循各自的许可。
