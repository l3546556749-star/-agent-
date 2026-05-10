# 手语识别系统 — 多 Agent 协作架构

四个独立 Agent 通过消息总线通信，协同完成实时手语识别。

## 1. 核心痛点

全球超 7000 万听障人士以手语为第一语言，但健听人普遍不会手语。
手语识别面临时空复杂（空间手形 + 时间运动轨迹）、环境鲁棒性差、
实时性要求高（200ms 内完成）三大挑战。本项目采用多 Agent 分工
协作 + 轻量模型路线解决上述问题。

## 2. 核心逻辑流

摄像头帧 → MediaPipe 关键点提取 → 四个 Agent 依次推理：

| Agent | 职责 | 模型 | 输入 | 输出 |
|-------|------|------|------|------|
| HandShape | 空间感知 | MLP 3层 | 单帧126维关键点 | 30类手形基元 |
| Motion | 时序推理(长链核心) | Bi-LSTM+Attention | 滑动窗口30帧 | 50类运动模式 |
| Semantic | 上下文纠错 | 规则引擎/可选LLM | 手形+运动结果 | 语义修正建议 |
| Fusion | 融合决策 | 加权投票+平滑 | 前三Agent结果 | 最终词汇 |

长链推理：MotionAgent 的 Bi-LSTM 跨 30 帧（约 1 秒）传递隐状态，
形成对起手到收手完整动作的时序理解，Attention 自动聚焦峰值帧。

多 Agent 协作：Agent 间通过 MessageBus pub/sub 松耦合通信。
FusionAgent 按权重（手形0.35/运动0.40/语义0.25）汇总投票，
连续 3 轮分歧时触发冲突消解。

## 3. 使用

```bash
pip install -r requirements.txt
python inference/multi_agent_demo.py
```

Demo 界面实时展示 4 个 Agent 面板（识别结果+置信度进度条）
及最终融合输出。

## 4. 项目结构

agents/ 存放四个 Agent，orchestrator/ 存放 MessageBus 和 Coordinator，
models/ 提供 MediaPipe 和共享 LSTM 组件，inference/ 为 Demo 入口。

MIT License
