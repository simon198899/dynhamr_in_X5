# Dyn-HaMR 边缘端推理管线开发总结

> **项目**: Dyn-HaMR — 从单目视频中恢复 4D 交互手部运动  
> **论文**: CVPR 2025 Highlight (arXiv:2412.12861)  
> **目标**: 将原始离线推理管线解耦，部署到地瓜 RDK X5 嵌入式平台  
> **日期**: 2026-07-15 ~ 2026-07-16

---

## 一、原始 Dyn-HaMR 推理管线

### 1.1 架构概览

原始系统是一个**离线批处理管线**，在 GPU 上运行，分为 4 个主要阶段：

```
输入视频
  │
  ├── E0: 预处理 (preproc/)
  │     ├── extract_frames.py    抽取视频帧
  │     ├── launch_slam.py       DROID-SLAM 运行 (可选, 动态相机)
  │     ├── launch_hamer.py      HaMeR 2D关键点提取
  │     └── export_hamer.py      导出 HaMeR 预测结果
  │
  ├── E1: 输入准备 (data/)
  │     └── dataset.py           加载帧 + 2D关键点 + SLAM相机 + MANO模型
  │
  ├── E2: 场景初始化 (optim/base_scene.py)
  │     └── BaseSceneModel       初始化MANO参数 (trans, root_orient, hand_pose, betas)
  │
  ├── E3: 多阶段优化 (optim/)
  │     ├── RootOptimizer        第一阶段: 优化全局移动/旋转
  │     └── SmoothOptimizer      第二阶段: 优化平滑运动
  │
  └── E4: 后处理 + 可视化 (HMP/fitting.py, vis/)
        ├── run_prior()          NEMF 运动先验优化
        └── viewer.py            3D可视化渲染
```

### 1.2 关键模块

| 模块 | 路径 | 功能 |
|------|------|------|
| **body_model/** | `code/dyn-hamr/body_model/` | MANO 手部模型封装 (smplx-based), 21关节点输出 |
| **optim/** | `code/dyn-hamr/optim/` | 优化器: RootOptimizer → SmoothOptimizer, L-BFGS/Adam |
| **HMP/** | `code/dyn-hamr/HMP/` | 运动先验 (NEMF), 离线 fitting, 关节角度约束 |
| **geometry/** | `code/dyn-hamr/geometry/` | 相机模型, 旋转转换, 网格操作 |
| **data/** | `code/dyn-hamr/data/` | 数据集加载, 视频预处理 |
| **vis/** | `code/dyn-hamr/vis/` | Open3D 可视化, 渲染 |

### 1.3 原始管线依赖

- **GPU**: CUDA, PyTorch with autograd
- **外部模型**: HaMeR (2D→3D手部检测), DROID-SLAM (相机定位)
- **运动先验**: VPoser (姿势先验), NEMF (神经运动场)
- **优化器**: L-BFGS / Adam, 批量优化整个序列
- **离线**: 需要完整视频序列, 不支持实时

---

## 二、解耦架构设计

### 2.1 核心理念

将离线批处理管线**拆解为 3 个独立模块**，每个模块可以独立运行或组合：

```
摄像头 → E1(2D感知) → E2(3D提升) → E3(3D跟踪)
  ↑ 硬件ISP    ↑ MediaPipe   ↑ MLP/ONNX    ↑ MANO+优化
```

### 2.2 模块职责

```
┌──────────────────────────────────────────────────────────────┐
│ 模块         输入              输出               延迟       │
├──────────────────────────────────────────────────────────────┤
│ E1 感知      摄像头 NV12 帧   21个2D关键点 +     293ms/次  │
│ (MediaPipe)                    手性标签 +        (3 Hz)    │
│                               world_landmarks              │
├──────────────────────────────────────────────────────────────┤
│ E2 提升      E1 的 21×2D        hand_pose(45) +   0.03ms    │
│ (MLP ONNX)   关键点             root_orient(3) +  (33K Hz)  │
│                                 trans(3)                    │
├──────────────────────────────────────────────────────────────┤
│ E3 跟踪      E2 MANO参数 +      refined trans +   576ms/次  │
│ (MANO+Opt)   E1 2D关键点        root_orient +     (1.7 Hz)  │
│                                 MANO 21×3D关节               │
└──────────────────────────────────────────────────────────────┘
```

### 2.3 与原始管线的对比

| 维度 | 原始 Dyn-HaMR | 边缘解耦版本 |
|------|:------------:|:-----------:|
| **执行方式** | 离线批处理 | 实时流式 |
| **运行平台** | GPU (CUDA) | ARM CPU (RDK X5) |
| **E1 2D关键点** | HaMeR / PyMAF-X | MediaPipe (TFLite CPU) |
| **E2 3D提升** | 预训练的 HMR-like 模型 | HandLiftingMLP (160K参数) |
| **E3 优化** | L-BFGS 批量优化 | 数值梯度 + 归一化步长 |
| **运动先验** | VPoser + NEMF | 无 (简化) |
| **相机** | DROID-SLAM | 固定内参 / 可选Kalman |
| **多手** | 支持 (左右手分离) | 支持 (tracker array) |

### 2.4 文件结构

```
edge/
├── dynhamr_shared/               # 共享库 (从原始code/body_model/精简)
│   ├── mano_wrapper.py           MANO 模型封装 (CPU-only)
│   ├── utils.py                  run_mano() 前向推理
│   ├── camera.py                 相机投影 (替代 geometry/camera.py)
│   ├── rotation.py               旋转转换 (替代 geometry/rotation.py)
│   ├── losses.py                 损失函数 (替代 optim/losses.py)
│   ├── bio_loss.py               生物力学约束
│   └── specs.py                  MANO 关节点定义
│
├── module_e1_perception/         # E1: 2D手部感知
│   ├── camera_capture.py         Horizon RDK MIPI相机封装
│   ├── keypoint_2d.py            MediaPipe Hand Landmark 检测
│   ├── e1_pipeline.py            基础E1管线
│   ├── e1_pipeline_fast.py       异步E1管线 (MP在后台线程)
│   └── e1_pipeline_v{2,3}.py     E1管线变体
│
├── module_e2_lifting/            # E2: 2D→3D提升
│   ├── model.py                  HandLiftingMLP (63→256→512→256→51)
│   ├── inference.py              PyTorch+ONNX推理封装
│   ├── test_accuracy.py          精度测试脚本
│   ├── train.py                  端到端训练 (含数据生成)
│   ├── train_fast.py             从预生成npz快速训练
│   ├── gen_data.py               MANO合成数据生成器
│   └── models/
│       ├── e2_lifting.pth        PyTorch权重 (1.2MB)
│       ├── e2_lifting.onnx       ONNX模型 (1.1MB)
│       ├── e2_lifting.onnx.data  ONNX外部数据
│       └── train_data.npz        合成训练数据 (6.9MB)
│
├── module_e3_tracking/           # E3: 3D手部跟踪
│   ├── e3_pipeline.py            完整E3管线 (Kalman + Optimizer + MANO)
│   ├── online_optimizer.py       在线数值梯度优化器 (归一化步长)
│   ├── ik_solver.py              MediaPipe IK反向求解
│   ├── kalman_3d.py              6-DOF 腕部Kalman滤波器
│   └── depth_estimator.py        深度/trans估计 (基于bbox)
│
├── run_e2e3.py                   ← 当前主力管线 (E1+E2+E3+光流)
├── run_e1_fast.py                E1-only 管线 (仅2D感知)
├── run_e3_ik.py                  E3-IK 管线 (MediaPipe内置IK)
├── run_e3_final.py               E3 完整管线 (HaMeR-style tracker)
├── snapshot_e2e3.py              单帧抓拍+E2E3推理+保存
│
├── models/
│   └── MANO_RIGHT.pkl            MANO右手模型 (3.8MB)
│
└── e1_preview/                   存档图片
    └── *.jpg, *.png
```

---

## 三、当前工程状态

### 3.1 RDK X5 设备状态

| 项目 | 值 |
|------|-----|
| **设备** | 地瓜 RDK X5 |
| **IP** | 192.168.2.102 |
| **系统** | Ubuntu 22.04 (ARM64) |
| **内核** | Linux 6.1.83 |
| **内存** | 7GB (~6GB可用) |
| **CPU** | ARM Cortex-A55 x 4 @ 1.5GHz |
| **BPU** | 地平线 BPU (未使用, E2推理在CPU) |
| **摄像头** | SC132GS MIPI CSI, 1088×1280@60fps → VSE缩放到320×320 |
| **温度** | CPU 59°C, BPU 59°C, DDR 60°C |

### 3.2 当前运行管线 (v11)

```
run_e2e3.py  (PID动态, /app/dynhamr/run_e2e3.py)

架构:
  ┌─ Render Thread (60Hz) ─────────────────────────────┐
  │  cam.get_img() → Y提取 → LK光流追踪 → 渲染 → imshow │
  │                                  ↑                  │
  │                     MP锚点(每~300ms)                 │
  └─────────────────────────────────────────────────────┘
  
  ┌─ MP Thread (3Hz, async) ───────────────────────────┐
  │  NV12→BGR → MediaPipe detect → E2 ONNX → 手腕锚定  │
  │  → MANO forward → 更新共享cache                     │
  └─────────────────────────────────────────────────────┘

  ┌─ E3 Thread (1.7Hz, async) ─────────────────────────┐
  │  取最新关键点 → 数值梯度优化 → 手腕再锚定 → 更新cache │
  └─────────────────────────────────────────────────────┘
```

### 3.3 性能指标

| 指标 | 数值 |
|------|:----:|
| **显示帧率** | 54-60 FPS |
| **光流延迟** | ~2.5ms |
| **MediaPipe 延迟** | ~293ms (3.4Hz) |
| **E2 ONNX 推理** | 0.03ms |
| **E3 优化** | ~576ms (1.7Hz, 异步) |
| **MANO forward** | ~16ms/次 |
| **管道总延迟 (骨架→画面)** | ~20ms (软件) + ~33ms (VSE缓冲) |
| **内存占用** | ~462MB RSS |

### 3.4 关键特性

| 特性 | 状态 |
|------|:----:|
| 实时流畅追踪 | ✅ 60FPS |
| 多手支持 | ✅ 最多4手 |
| 手腕锚定 (MANO对齐) | ✅ trans = f(MP wrist, depth) |
| 光流插值 | ✅ LK pyramidal, 21点 |
| MP锚点修正 | ✅ 3Hz后台异步 |
| VNC远程显示 | ✅ 端口5900 |
| HTTP MJPEG推流 | ✅ 端口8080 |
| E2精度测试 | ✅ 完整benchmark |
| ONNX推理 | ✅ 0.03ms/样本 |
| E3优化器 | ✅ 归一化步长, 有效降误 |

---

## 四、问题与解决方案总览

### 4.1 架构与部署问题

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 1 | **窗口关闭后无法恢复管线** | SSH session断开, 进程状态丢失 | 用paramiko重新连接; 发现PID 12323的`run_e3_ik.py`仍在运行(15小时+), 以nohup+后台启动 | 整个恢复流程 |
| 2 | **RDK X5 IP不明确** | 多个子网和设备 | ARP扫描 + ping探测, 用户确认192.168.2.102 | - |
| 3 | **SSH密码认证** | 无sshpass, Windows终端环境受限 | 使用Python paramiko库替代ssh命令行 | - |
| 4 | **E2模块文件同步** | 本地代码与远程不一致 | md5对比, SFTP按需同步6个差异文件 | `module_e2_lifting/*` |
| 5 | **旧版optimizer.py冲突** | `/app/dynhamr/online_optimizer.py` (旧根目录副本) 被优先导入 | `rm /app/dynhamr/online_optimizer.py` + 清理`__pycache__` | - |
| 6 | **X11 display授权** | SSH session无XAUTHORITY | `export XAUTHORITY=/var/run/lightdm/root/:0` | - |
| 7 | **import路径问题** | `from .model import` 相对导入在独立脚本中失败 | `sys.path.insert` + 绝对import | `test_accuracy.py` |

### 4.2 性能与延迟问题

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 8 | **骨架延迟300ms+ (幻灯片效果)** | MediaPipe detect阻塞MP主线程293ms, 优化器又阻塞576ms | **光流插值**: LK追踪在渲染线程每帧跑(2.5ms), MP异步修正; 优化器独立线程 | `run_e2e3.py` v7+ |
| 9 | **显示帧率从46→54FPS** | Y平面双重色域转换 (NV12→Y→BGR 两次cvtColor) | 直接提取NV12的Y平面, 单次`cvtColor(Y→BGR)`渲染 | `run_e2e3.py` v8 |
| 10 | **VSE硬件30fps瓶颈** | RDK ISP/VSE将1088×1280→320×320输出限制在30fps | 软件管道不受限(光流+渲染<5ms), 接受~33ms帧间延迟 | - |
| 11 | **HTTP MJPEG卡顿** | JPEG编码每帧, 无硬件加速 | 改用x11vnc (VNC协议) 或直接HDMI显示 | - |
| 12 | **GBK编码错误** | Windows终端不支持emoji字符 (✅❌⚠️) | 替换为`[PASS]`, `[FAIL]`, `[WARN]` | `test_accuracy.py`, 所有日志 |

### 4.3 E2 模块问题

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 13 | **E2 27mm trans误差, 35mm 3D关节误差** | 160K MLP在合成数据上欠拟合; 真实场景更差 | 这是E2的预期行为 — 它给E3提供初始猜测, 不替代E3 | `test_accuracy.py` |
| 14 | **E2精度测试import错误** | `from inference import E2Predictor` 因相对导入失败 | 直接使用`HandLiftingMLP.pack/unpack` + ONNX session; 绕过`E2Predictor`封装类 | `test_accuracy.py` |
| 15 | **test_accuracy.py形状不匹配** | `run_mano`的`is_right`参数期望`(B,)`但传入`(B,1,1)` | 改为`torch.ones(N)` — 但batch_size>1仍有bug, 最终逐样本循环 | `test_accuracy.py` |
| 16 | **E2训练val_loss=0.2473** | 合成数据生成时MANO batch_size=1逐样本(shape限制) | 不影响推理; 使用`train_fast.py`从npz快速训练 (离线MANO, 每epoch几秒) | `train.py`, `train_fast.py` |

### 4.4 E3 优化器问题 (最关键)

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 17 | **优化器完全无效 (opt=62→62px)** | `_forward()`硬编码`hand_pose=zeros(45)` — 优化器用平板手拟合有手指姿态的2D点, 梯度方向错误 | **方案A**: 加入`self.hand_pose`字段, `set_init/update_params`时保存E2预测的手姿态, `_forward`使用此值 | `online_optimizer.py` |
| 18 | **优化器梯度爆炸 (loss 3751 → 10^17)** | 数值梯度 = loss差分/eps, loss高达3751时梯度巨大 (1mm trans扰动=3万loss变化); lr×grad = 151米步长 | **归一化梯度**: `delta = -step_size × grad / |grad|`, 固定物理步长(1cm trans, 3° rot) | `online_optimizer.py` |
| 19 | **优化器误差收敛: 80→63px (#1), 51→36px (#2), 30→22px (#3), 24→22px (#4)** | trans+root优化已经收敛到残差极限(~22px) — 手指姿态(45维)不能被优化因被固定 | 预期行为; 方案C (autograd优化hand_pose) 可以将残差推更远 | - |
| 20 | **debug条件错误 (前3次MP无手消耗配额)** | debug在hand==0时触发但无优化运行 | 改用`_call_count`内部计数器, 前5次有效优化打印 | `online_optimizer.py` |

### 4.5 MANO 模型问题

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 21 | **橙色(MANO)骨架完全偏离手实际位置** | E2预测的trans(3D位置)在真实场景中误差30-150mm, MANO手腕远离MP手腕 | **手腕锚定**: `trans = wrist_anchor_trans(kp[0], depth_e2)` — 用MP手腕2D坐标 + E2深度反算trans, 确保手腕重合 | `run_e2e3.py` |
| 22 | **MANO batch推理形状错误** | `run_mano`的`is_right` broadcasting在第49行失败: `(2*is_right_exp-1)*joints[:,:,:,0]` | 逐样本MANO forward (batch_size=1, 每样本16ms) | `test_accuracy.py`, `utils.py` |

### 4.6 多手支持问题

| # | 问题 | 原因 | 解决方案 | 涉及文件 |
|---|------|------|----------|----------|
| 23 | **仅检测一只手** | 只处理`r.keypoints[0]`, 其他手被忽略 | `trackers[hand_idx]`数组 + `caches{hand_idx}`字典 支持 MAX_HANDS=4; FlowTracker实例每手独立 | `run_e2e3.py` |

### 4.7 恢复上一会话 (窗口关闭前)

| # | 问题 | 原因 | 解决方案 |
|---|------|------|----------|
| 24 | **窗口关闭后状态丢失** | Windows Terminal窗口关闭 = SSH断开, nohup后台进程不受影响 | paramiko重连 → 找到PID 12323 (`run_e3_ik.py`, 已运行15小时) → 确认管线健康 |
| 25 | **X5上GPU device错误** | ONNX Runtime尝试读`/sys/class/drm/card0` | 无影响, CPU执行正常; 使用`CPUExecutionProvider` |

### 4.8 网络与工具问题

| # | 问题 | 原因 | 解决方案 |
|---|------|------|----------|
| 26 | **ssh命令行频繁超时 (exit 255)** | Bash超时机制与paramiko channel管理冲突 | 改用Python paramiko直接执行; 长时间命令上传bash脚本再执行 |
| 27 | **paramiko exec_command超时** | 默认无timeout参数 | 使用`exec_command(..., timeout=N)` 控制; 后台脚本用nohup+disown |
| 28 | **SFTP偶尔超时** | 网络抖动 | base64编码文件通过stdout传输 (fallback方案) |
| 29 | **多行脚本引号转义** | Windows Python字符串中bash引号冲突 | 上传Python/temp文件 → 在X5本地执行 |

---

## 五、技术要点总结

### 5.1 光流插值架构

这是解决实时性问题的**核心创新**。不用等待昂贵的MediaPipe检测，而是：

```
每个16ms帧:
  1. 读Y平面                            ~0ms
  2. LK光流追踪21个关键点到当前帧         ~2.5ms  ← 关键
  3. 渲染骨架 + HUD                     ~3ms
  4. cv2.imshow                         ~3ms
  ─────────────────────────────────────
  总计                                 ~8ms  ← 60FPS轻松

每隔~300ms (异步):
  MediaPipe检测 → E2 ONNX → 手腕锚定 → 重置LK追踪器起点
```

LK光流在相邻帧之间非常准确（手部运动在16ms内不超过几个像素），所以骨架紧贴手指。MP锚点每300ms修正累积漂移。

### 5.2 手腕锚定算法

```
E2 预测 trans (不准确)
     ↓
MP 关键点[0] = 手腕2D像素坐标 (准确)
     ↓
depth = max(E2.trans.z, 0.15)  # 来自E2深度估计
     ↓
trans.x = (wrist_x - CX) * depth / FX
trans.y = (wrist_y - CY) * depth / FY
trans.z = depth
     ↓
MANO手腕 = 2D像素位置的3D反投影 → 与MP骨架完全对齐
```

### 5.3 归一化梯度优化器

```
标准 (梯度爆炸):
  loss = sum(weight × (kp_mano - kp_mp)²)   → 3000+
  grad = (loss(pos+ε) - loss(pos-ε)) / 2ε    → 30000+
  delta = lr × grad                          → 151米!
  param = param - delta                      → 发散

归一化 (稳定):
  step_t = 0.01  (1cm trans步长)
  step_r = 0.05  (3° rotation步长)
  delta_t = -step_t × grad_t / |grad_t|
  delta_r = -step_r × grad_r / |grad_r|
  → 每次沿梯度方向走固定物理距离, 稳定收敛
```

---

## 六、已知局限与改进方向

| 方向 | 描述 | 优先级 |
|------|------|:------:|
| **E2精度不足** | hand_pose预测在真实数据上偏差大, 橙色手指姿态不准确 | 高 |
| **自动标注→再训练** | 用当前管线(E1+光流+E3优化)自动标注真实数据, 重新训练E2 | 高 |
| **BPU加速E2** | ONNX模型在CPU推理(0.03ms), 移到BPU可以解放CPU | 中 |
| **方案C: autograd优化器** | 同时优化hand_pose(45维) + trans + root_orient, PyTorch autograd替代数值差分 | 中 |
| **VSE输出60fps** | 当前30fps, 改ISP配置可降低绝对延迟~33ms→16ms | 中 |
| **多手标定关系** | 两只手之间的空间关系约束可以改善交互场景 | 低 |
| **卡尔曼深度** | 深度估计(Kalman filter)可以平滑跳跃 | 低 |

---

## 七、操作速查

```bash
# 连接RDK X5 (从paramiko, IP 192.168.2.102, user/pass: root/root)

# 启动管线 (HDMI显示)
XAUTHORITY=/var/run/lightdm/root/:0 DISPLAY=:0 \
  nohup python3 -B -u /app/dynhamr/run_e2e3.py > /tmp/e2e3.log 2>&1 &

# 启动VNC远程查看
nohup x11vnc -display :0 -auth /var/run/lightdm/root/:0 \
  -forever -shared -nopw -rfbport 5900 > /tmp/vnc.log 2>&1 &

# 查看实时日志
tail -f /tmp/e2e3*.log | grep E2E3

# 抓单帧测试
python3 -B /app/dynhamr/snapshot_e2e3.py

# E2精度测试
python3 -B /app/dynhamr/module_e2_lifting/test_accuracy.py \
  --samples 300 --backend torch

# 从PC同步文件到X5 (paramiko SFTP)
# 上传: sftp.put(local_path, remote_path)

# 重启管线
pkill -f run_e2e3.py
# 清理 pycache 后再启动
```

---

*文档生成: 2026-07-16 | 作者握手部追踪管线团队*
