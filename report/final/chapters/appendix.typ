#import "../amznotes-typst.typ":*
#import "@preview/tablem:0.3.0": tablem, three-line-table

= Appendix

我们小组的任务分工与贡献如下表所示：

// TODO: 填一下占比
#figure(
  three-line-table[
    | 任务 | 负责人 | 主要贡献 | 占比 |
    |---|---|---|---:|
    | 任务一 | 周小灵 | GRPO 训练、SFT warmup、训练稳定性与消融实验 |  |
    | 任务二 | 高诗奇 | 数据集构造、数据划分、R1 prompt 模板 |  |
    | 任务三 | 李雅茜 | 验证器、奖励函数、边界测试和接口文档 |  |
    | 任务四 | 赵知鱼 | Baseline、Best-of-N、test-time compute 与失败分析 |  |
    | 任务五 | 任朱明 | 结果聚合、可视化、错误分析、最终报告与展示整合 |  |
  ]
)

