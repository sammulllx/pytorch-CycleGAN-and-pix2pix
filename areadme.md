# pytorch-CycleGAN-and-pix2pix 中文实操教程

这份文档面向你当前这台机器环境：

- WSL 中的 Ubuntu
- NVIDIA GeForce RTX 5090
- Windows 侧驱动支持 CUDA 12.9
- 仓库路径：`/home/sam/zcc/pytorch-CycleGAN-and-pix2pix`

这份教程不是照搬官方 README，而是基于我已经在这台机器上实际跑通后的整理版。重点是：

- 给出可以直接复制执行的命令
- 说明每个示例会生成什么结果
- 避开这台 WSL 环境里已经确认会踩到的坑

## 1. 先说结论

这个仓库现在已经在你的机器上验证通过了：

- PyTorch 环境可用
- CUDA 可用
- 5090 可识别
- CycleGAN 预训练推理可跑
- pix2pix 预训练推理可跑
- CycleGAN 训练/测试链路可跑
- pix2pix 训练/测试链路可跑
- colorization 训练/测试链路可跑
- 单图输入的 `test_single.sh` 例子可跑
- 仓库自带基础回归测试 `scripts/test_before_push.py` 已通过

## 2. 环境激活

每次开始前先进入环境：

```bash
source /home/sam/miniconda3/etc/profile.d/conda.sh
conda activate pytorch-img2img
cd /home/sam/zcc/pytorch-CycleGAN-and-pix2pix
```

验证 GPU：

```bash
python -c "import torch; print(torch.__version__); print('cuda=', torch.cuda.is_available()); print('torch_cuda=', torch.version.cuda); print('count=', torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

预期应看到类似：

```text
2.9.1+cu128
cuda= True
torch_cuda= 12.8
count= 1
NVIDIA GeForce RTX 5090
```

## 3. 这台 WSL 机器上的关键注意事项

### 3.1 一定要加 `--num_threads 0`

在这台 WSL 环境里，如果 `DataLoader` 使用默认多线程，训练或测试时可能报：

```text
OSError: [Errno 95] Operation not supported
```

所以本教程里的 `train.py` 和 `test.py` 命令一律带：

```bash
--num_threads 0
```

仓库里的辅助脚本我也已经改过了，直接执行脚本也会带这个参数。

### 3.2 `--use_wandb` 可以用，但建议离线

如果你只是本地跑通，不想上传云端，可以这样运行：

```bash
WANDB_MODE=offline python train.py ...
```

### 3.3 官方大数据集下载很慢

Berkeley 源站能下，但速度不快。首次下载时请耐心等。

## 4. 已经跑通的示例总览

本教程覆盖这些实例：

1. 预训练 CycleGAN：`horse2zebra`
2. 预训练 pix2pix：`facades_label2photo_pretrained`
3. CycleGAN 训练 + 测试：mini 数据集版
4. pix2pix 训练 + 测试：mini 数据集版
5. colorization 训练 + 测试：mini 数据集版
6. pix2pix 训练 + 测试：真实 `facades` 数据集缩短版
7. 单边输入推理：`scripts/test_single.sh`

说明：

- 官方 README 中 `maps` 的全量训练命令是长时间训练任务，数据集也更大。
- 这次我没有做 `maps` 的完整长训，但已经用同一条代码路径在 mini 数据集和真实 `facades` 数据集上验证通过，所以运行链路是通的。

## 5. 示例一：预训练 CycleGAN（horse2zebra）

这是最适合先验证环境是否正常的例子。

### 5.1 下载预训练模型

```bash
bash ./scripts/download_cyclegan_model.sh horse2zebra
```

模型文件会放在：

```text
./checkpoints/horse2zebra_pretrained/latest_net_G.pth
```

### 5.2 下载数据集

```bash
bash ./datasets/download_cyclegan_dataset.sh horse2zebra
```

### 5.3 运行推理

```bash
python test.py \
  --dataroot datasets/horse2zebra/testA \
  --name horse2zebra_pretrained \
  --model test \
  --no_dropout \
  --num_threads 0
```

### 5.4 结果位置

结果在：

```text
./results/horse2zebra_pretrained/test_latest/
```

其中网页索引通常是：

```text
./results/horse2zebra_pretrained/test_latest/index.html
```

## 6. 示例二：预训练 pix2pix（facades_label2photo）

### 6.1 下载预训练模型

```bash
bash ./scripts/download_pix2pix_model.sh facades_label2photo
```

模型文件在：

```text
./checkpoints/facades_label2photo_pretrained/latest_net_G.pth
```

### 6.2 下载 facades 数据集

```bash
bash ./datasets/download_pix2pix_dataset.sh facades
```

### 6.3 运行推理

```bash
python test.py \
  --dataroot ./datasets/facades/ \
  --direction BtoA \
  --model pix2pix \
  --name facades_label2photo_pretrained \
  --num_threads 0
```

如果你只想先快速验证，可以加：

```bash
--num_test 1
```

### 6.4 结果位置

```text
./results/facades_label2photo_pretrained/test_latest/
```

## 7. 示例三：CycleGAN 训练 + 测试（mini 数据集）

这是最推荐的“训练链路 smoke test”。

### 7.1 下载 mini 数据集

```bash
bash ./datasets/download_cyclegan_dataset.sh mini
```

### 7.2 训练

```bash
python train.py \
  --model cycle_gan \
  --name temp_cyclegan \
  --dataroot ./datasets/mini \
  --n_epochs 1 \
  --n_epochs_decay 0 \
  --save_latest_freq 10 \
  --print_freq 1 \
  --num_threads 0
```

### 7.3 测试

```bash
python test.py \
  --model test \
  --name temp_cyclegan \
  --dataroot ./datasets/mini \
  --num_test 1 \
  --model_suffix _A \
  --no_dropout \
  --num_threads 0
```

### 7.4 结果位置

```text
./results/temp_cyclegan/test_latest/
```

## 8. 示例四：pix2pix 训练 + 测试（mini 数据集）

### 8.1 下载 mini_pix2pix 数据集

```bash
bash ./datasets/download_cyclegan_dataset.sh mini_pix2pix
```

### 8.2 训练

```bash
python train.py \
  --model pix2pix \
  --name temp_pix2pix \
  --dataroot ./datasets/mini_pix2pix \
  --n_epochs 1 \
  --n_epochs_decay 5 \
  --save_latest_freq 10 \
  --num_threads 0
```

### 8.3 测试

```bash
python test.py \
  --model pix2pix \
  --name temp_pix2pix \
  --dataroot ./datasets/mini_pix2pix \
  --num_test 1 \
  --num_threads 0
```

### 8.4 结果位置

```text
./results/temp_pix2pix/test_latest/
```

## 9. 示例五：colorization 训练 + 测试（mini 数据集）

### 9.1 下载 mini_colorization 数据集

```bash
bash ./datasets/download_cyclegan_dataset.sh mini_colorization
```

### 9.2 训练

```bash
python train.py \
  --model colorization \
  --name temp_color \
  --dataroot ./datasets/mini_colorization \
  --n_epochs 1 \
  --n_epochs_decay 0 \
  --save_latest_freq 5 \
  --num_threads 0
```

### 9.3 测试

```bash
python test.py \
  --model colorization \
  --name temp_color \
  --dataroot ./datasets/mini_colorization \
  --num_test 1 \
  --num_threads 0
```

### 9.4 结果位置

```text
./results/temp_color/test_latest/
```

### 9.5 一个正常的警告

colorization 测试时你可能看到类似：

```text
Conversion from CIE-LAB ... clipped to zero
```

这是颜色空间转换时的常见警告，这次实际测试中也出现过，不影响流程跑通。

## 10. 示例六：pix2pix 训练 + 测试（真实 facades 数据集缩短版）

这是比 mini 更接近 README 真正示例的版本。

### 10.1 下载 facades 数据集

```bash
bash ./datasets/download_pix2pix_dataset.sh facades
```

### 10.2 训练

为了避免一次跑太久，这里用真实数据但只取前 10 张做验证：

```bash
WANDB_MODE=offline python train.py \
  --dataroot ./datasets/facades \
  --name facades_pix2pix \
  --model pix2pix \
  --netG unet_256 \
  --direction BtoA \
  --lambda_L1 100 \
  --dataset_mode aligned \
  --norm batch \
  --pool_size 0 \
  --use_wandb \
  --max_dataset_size 10 \
  --n_epochs 1 \
  --n_epochs_decay 0 \
  --save_latest_freq 10 \
  --num_threads 0
```

### 10.3 测试

```bash
python test.py \
  --dataroot ./datasets/facades \
  --name facades_pix2pix \
  --model pix2pix \
  --direction BtoA \
  --netG unet_256 \
  --dataset_mode aligned \
  --norm batch \
  --num_threads 0 \
  --num_test 1
```

### 10.4 结果位置

```text
./results/facades_pix2pix/test_latest/
```

## 11. 示例七：单边输入推理（test_single.sh）

官方 README 提到了 `scripts/test_single.sh`，但 facades 下载后默认只有拼接图，没有 `testB/` 目录。所以要先把右半边标签图切出来。

### 11.1 生成 `datasets/facades/testB`

```bash
python - <<'PY'
from pathlib import Path
from PIL import Image
src = Path('datasets/facades/test')
dst = Path('datasets/facades/testB')
dst.mkdir(exist_ok=True)
for img_path in src.glob('*.jpg'):
    im = Image.open(img_path)
    w, h = im.size
    im.crop((w // 2, 0, w, h)).save(dst / img_path.name)
print("done")
PY
```

### 11.2 执行脚本

```bash
bash ./scripts/test_single.sh
```

本仓库中的脚本已经被改成：

```bash
python test.py --dataroot ./datasets/facades/testB/ --name facades_pix2pix --model test --netG unet_256 --direction BtoA --dataset_mode single --norm batch --num_threads 0
```

### 11.3 结果位置

```text
./results/facades_pix2pix/test_latest/
```

## 12. 仓库自检

我已经把这套环境适配到可以直接跑仓库自带基础测试：

```bash
python -m pytest -q -s scripts/test_before_push.py
```

我本次实际跑出来的结果是：

```text
6 passed in 32.31s
```

## 13. 如果你想直接执行脚本

我已经修过这些脚本，可以直接用：

```bash
bash ./scripts/train_cyclegan.sh
bash ./scripts/test_cyclegan.sh

bash ./scripts/train_pix2pix.sh
bash ./scripts/test_pix2pix.sh

bash ./scripts/train_colorization.sh
bash ./scripts/test_colorization.sh

bash ./scripts/test_single.sh
```

说明：

- 这些脚本已经带了 `--num_threads 0`
- 训练脚本末尾原来多余的反引号也已经修掉

## 14. 常见问题

### 14.1 `torch.cuda.is_available()` 是 `False`

先执行：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

如果不是 `2.9.1+cu128` 或 `cuda=False`，说明当前不是你已经配置好的环境，请重新：

```bash
conda activate pytorch-img2img
```

### 14.2 训练时报 `OSError: [Errno 95] Operation not supported`

直接检查命令有没有带：

```bash
--num_threads 0
```

### 14.3 预训练模型加载时报 `unexpected EOF`

这通常是 `.pth` 下载中断导致文件损坏。删掉损坏文件后重新下载即可。

### 14.4 下载很慢

Berkeley 下载源速度可能比较慢，属于正常现象。大文件尤其慢，例如：

- `maps.zip`
- `facades_label2photo.pth`
- `horse2zebra.zip`

## 15. 建议的使用顺序

如果以后你想重新验证一遍，建议按这个顺序来：

1. 先验证环境和 GPU
2. 再跑 `horse2zebra` 预训练推理
3. 再跑 mini 数据集的训练/测试
4. 最后再跑真实 `facades` 缩短版训练

这套顺序最省时间，也最容易定位问题。
