# Transformer from Scratch (Encoder–Decoder) — PyTorch

**Repository**: https://github.com/yqqingW/PythonProject

## 1. 硬件要求
- CPU：4 核或以上  
- 内存：≥16 GB  
- GPU：NVIDIA GPU，显存 ≥8 GB  
- 存储：≥10 GB  
- 操作系统：Ubuntu 20.04 / Windows 10  

## 2. 软件环境
- Python ≥3.10  
- 依赖库（可通过 `requirements.txt` 安装）：

```text
torch>=2.0
transformers>=4.30.0
datasets>=2.10.0
sentencepiece
numpy
tqdm
matplotlib
sacrebleu
```

安装命令：
```bash
pip install -r requirements.txt
```
## 3. 数据准备

Tiny Shakespeare：data/tiny_shakespeare.txt 已包含

IWSLT2017：训练脚本会自动从 HuggingFace datasets 下载

## 4. 重现实验 exact 命令（含随机种子）
(1)Tiny Shakespeare（字符级 LM）
```bash
python src/train.py \
    --dataset tiny_shakespeare \
    --epochs 5 \
    --batch_size 64 \
    --seed 42 \
    --save_dir results/tiny \
    --d_model 256 \
    --n_layers 4 \
    --n_heads 8 \
    --d_ff 1024 \
    --max_len 128
```

(2)IWSLT2017（EN → DE 翻译）
```bash
python src/train.py \
    --dataset iwslt \
    --epochs 3 \
    --batch_size 32 \
    --seed 42 \
    --save_dir results/iwslt \
    --d_model 256 \
    --n_layers 4 \
    --n_heads 8 \
    --d_ff 1024 \
    --max_len 128
```
(3) 消融实验（去掉位置编码）
在 src/model.py 中注释掉：
```python
# x = self.pos_emb(x)
```
运行命令：
```bash
python src/train.py \
    --dataset tiny_shakespeare \
    --epochs 3 \
    --batch_size 64 \
    --seed 42 \
    --save_dir results/tiny_no_pos \
    --d_model 256 \
    --n_layers 4 \
    --n_heads 8 \
    --d_ff 1024 \
    --max_len 128
```
## 5. 输出说明
- Tiny Shakespeare 训练结果：`results/tiny/`，包含最佳模型 `best.pt` 和训练/验证损失曲线 `loss.png`
- IWSLT2017 训练结果：`results/iwslt/`，包含最佳模型 `best.pt` 和训练/验证损失曲线 `loss.png`
- 消融实验 训练结果：`results/tiny_no_pos/`， 无位置编码结果曲线 `loss.png`
- 
## 6. 快速运行（可选）
在项目根目录执行：

- 训练 Tiny Shakespeare：
```bash
python src/train.py --dataset tiny_shakespeare --epochs 5 --batch_size 64 --seed 42 --save_dir results/tiny
```
训练 IWSLT2017：
```bash
python src/train.py --dataset iwslt --epochs 3 --batch_size 32 --seed 42 --save_dir results/iwslt
```
消融实验：
```bash
python src/train.py --dataset tiny_shakespeare --epochs 3 --batch_size 64 --seed 42 
```

