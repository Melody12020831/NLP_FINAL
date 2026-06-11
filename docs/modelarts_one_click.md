# ModelArts 一键配置与 GRPO 训练

登录 ModelArts Notebook 后，在终端中运行：

```bash
git clone https://github.com/TillyEndless/NLP_Final.git
cd NLP_Final
git checkout main
bash scripts/modelarts_setup_and_train.sh
```

默认行为：

- 创建并激活 `conda` 环境 `nlp-final`
- 安装 `requirements.txt`、`peft`、`huggingface_hub`
- 下载 `Qwen/Qwen2.5-1.5B-Instruct`
- 尝试下载 `nlile/24-game` 和 `test-time-compute/game-of-24`
- 准备数据并运行 verifier / reward / TRL smoke test
- 启动 `MAX_TRAIN_SAMPLES=8` 的 GRPO debug 训练

常用配置：

```bash
# 国内网络可尝试 Hugging Face 镜像
HF_ENDPOINT=https://hf-mirror.com bash scripts/modelarts_setup_and_train.sh

# 32 条样本 debug
RUN_MODE=debug32 bash scripts/modelarts_setup_and_train.sh

# 完整训练，建议确认 smoke/debug32 通过后再跑
RUN_MODE=full USE_LORA=true bash scripts/modelarts_setup_and_train.sh

# 指定 GPU
CUDA_VISIBLE_DEVICES=0 RUN_MODE=debug32 bash scripts/modelarts_setup_and_train.sh
```

重要说明：

- 如果正式 raw 数据下载失败，脚本默认会退回 synthetic fallback，方便 smoke/debug，但不能作为正式实验结果。
- 若要禁止 fallback，可设置 `ALLOW_SYNTHETIC_FALLBACK=false`。
- 正式结果应使用 `python -m src.data.prepare_24game --mode formal` 生成的数据。
- 训练输出默认写入 `checkpoints/grpo_24game/` 和 `results/grpo/`。
