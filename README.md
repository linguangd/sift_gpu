# SIFT-GPGPU

SIFT（尺度不变特征变换）特征提取算子的 GPGPU 实现：主机侧用 C++ 和 CUDA Driver API，设备侧核函数源码在运行时由 **NVRTC** 编译成 PTX 执行（不需要 `nvcc` 编译 `.cu`）。


## 目录结构

```
.
├─ README.md
├─ build.bat               一键编译脚本（按本机环境修改两处路径，见下文）
├─ test_sift_gpu.py.py     旋转20°匹配测试脚本（直接读取 PNG，导出 .bin 并生成匹配图）
├─ data/
│  ├─ scale_640x480.png    最小样例图（640×480）
│  ├─ q_ref.png            旋转匹配测试参考图
│  └─ q_rot20.png          旋转20°扰动测试图
└─ src/
   ├─ sift.h               数据结构与接口声明
   ├─ main.cpp             命令行入口（读 .png/.bgr、调用 GPU 实现、输出结果）
   ├─ sift_gpu.cpp         GPU 主机侧：显存规划、NVRTC 编译与核函数发射
   ├─ sift_kernels.cu      GPU 核函数源码（运行时由 NVRTC 编译，必须随程序保留）
   └─ sift_cpu.cpp         CPU 参考实现及关键点导出函数（main.cpp 链接需要）
```

> `src/sift_kernels.cu` 是纯文本核函数源码，程序运行时读取它并交给 NVRTC 编译。默认读取相对路径 `src/sift_kernels.cu`，请在 `sift_gpu` 目录下运行程序，或用 `--kernel` 指定绝对路径。

## 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10/11 x64 |
| 显卡 | NVIDIA GPU，支持 CUDA。默认目标架构为 `compute_75`（RTX 2070 Super / Turing 及更新的显卡可用；其他架构见下方说明） |
| 显卡驱动 | 与所装 CUDA Toolkit 匹配的 NVIDIA 驱动 |
| CUDA Toolkit | 11.4 或更高（需包含 `include/nvrtc.h`、`include/cuda.h` 与 `lib/x64/nvrtc.lib`、`lib/x64/cuda.lib`）；**只装驱动不够** |
| 编译器 | Visual Studio 2019/2022/2026（或 Build Tools）的 MSVC x64 C++ 工具链 |

Linux 下未提供现成脚本，但源码是标准 C++17 + CUDA Driver API/NVRTC，理论上把 MSVC 换成 GCC/Clang 并链接 `-lnvrtc -lcuda`（需 OpenMP）即可移植。

## 编译

`build.bat` 里有**两处硬编码路径**，换机器后通常需要修改：

```bat
@echo off
if not exist build mkdir build
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.4
cl /nologo /O2 /std:c++17 /EHsc /openmp /MD /DNDEBUG src\main.cpp src\sift_cpu.cpp src\sift_gpu.cpp /I"%CUDA%\include" /Fe:build\siftbench.exe /Fo:build\ /link /LIBPATH:"%CUDA%\lib\x64" nvrtc.lib cuda.lib gdiplus.lib
if errorlevel 1 exit /b 1
echo BUILD_OK
```

**1）修改第 3 行的 `vcvars64.bat` 路径**

找到你本机 Visual Studio 的 `vcvars64.bat`。常见位置：

| Visual Studio | 常见路径 |
|---|---|
| VS 2022 / 2026 Community | `C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`（版本号目录也可能是 `18`） |
| VS 2022 / 2026 Professional | `C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat` |
| VS 2022 Build Tools | `C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat` |
| VS 2019 Community | `C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat` |



**2）修改第 4 行的 `CUDA` 路径**

用以下任一方式确认 CUDA Toolkit 安装目录，然后替换第 4 行：

```bat
echo %CUDA_PATH%
nvcc --version
dir "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
```

例如：

```bat
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4
```

注意 `set CUDA=...` **不要加双引号**。确认 `%CUDA%\include\nvrtc.h` 和 `%CUDA%\lib\x64\nvrtc.lib`、`cuda.lib` 存在。

**3）编译**

`build.bat` 会自动创建 `build\` 输出目录，无需手动创建。在 `sift_gpu` 目录下执行：

```bat
cd sift_gpu
build.bat
```

看到 `BUILD_OK` 且生成 `build\siftbench.exe` 即编译成功。若已在 “x64 Native Tools Command Prompt for VS 20xx” 中，可删去 `build.bat` 里的 `call ...vcvars64.bat` 一行。

**其他显卡架构**

程序默认在 `src/sift_gpu.cpp` 中把 NVRTC 目标设为 `--gpu-architecture=compute_75`。如果你的显卡不是 Turing/RTX 20 系（例如更老的 Maxwell/Pascal，或更新的 Ampere/Ada），请把 `src/sift_gpu.cpp` 中的 `compute_75` 改成对应版本（如 `compute_61`、`compute_86`、`compute_89`），然后重新编译；较新的 NVRTC 也可使用 `compute_75` 在更新显卡上运行，但以实际驱动/NVRTC 支持为准。

## 运行

程序支持直接读取 `.png` 图像（由 Windows GDI+ 解码，编译时需链接 `gdiplus.lib`），同时兼容原有的 `.bgr` 二进制图像。

若仓库附带了示例图，直接运行：

```bat
build\siftbench.exe --img data\scale_640x480.png --mode gpu --iters 20 --warmup 3
```

输出一行 JSON（示例，具体耗时因机器而异）：

```json
{"mode":"gpu","w":640,"h":480,"layers":3,"upsample":1,"defs":"","count":1946,
 "iters":20,"total":4.7,"gray":0.05,"pyr":1.51,"dog":0.53,"extrema":0.31,
 "orient":0.13,"desc":1.47,"h2d":0.25,"d2h":0.16,"pre_orientation_keypoints":1661,"sync":0.09}
```

其中 `total` 及各阶段耗时为 `iters` 轮的中位数，单位 ms；`count` 为方向分配后的最终关键点数，`pre_orientation_keypoints` 为方向分配前通过极值检测、亚像素精修、对比度与边缘筛选的原始关键点候选数（单个候选点在方向分配阶段可能产生多个方向，因此 `count` 可以大于该值）。

**`.bgr` 兼容格式**：文件头为两个 `int32`（小端，依次是宽 `w`、高 `h`），其后紧跟 `w*h*3` 字节的 BGR24 像素数据（`uint8`）。如需把其他图片转换成 `.bgr`（Python + OpenCV）：

```python
import cv2, struct
im = cv2.imread("input.jpg", cv2.IMREAD_COLOR)   # BGR
h, w = im.shape[:2]
with open("input.bgr", "wb") as f:
    f.write(struct.pack("<2i", w, h))
    f.write(im.tobytes())
```

然后运行：

```bat
build\siftbench.exe --img input.bgr --mode gpu --iters 20 --warmup 3 --dump --out keypoints.bin
```

### 命令行参数

| 参数 | 说明 |
|---|---|
| `--img <path>` | 输入 `.png` 或 `.bgr` 图像文件（必需） |
| `--mode gpu\|cpu\|cpu_omp` | `gpu`（默认）调用 GPU 实现；`cpu`/`cpu_omp` 为 CPU 参考实现（单线程 / OpenMP） |
| `--iters <N>` | 计时迭代次数，默认 20 |
| `--warmup <N>` | 预热次数，默认 3（不计入耗时，用于排除 NVRTC 编译、首次显存分配与 GPU 升频） |
| `--kernel <path>` | 核函数源码路径，默认 `src/sift_kernels.cu` |
| `--defs "A;B"` | 传给 NVRTC 的编译宏，分号分隔，例如 `"--defs \"-DUSE_SMEM;-DFUSE_DOG\""` |
| `--layers <N>` | 每个八度的 DoG 层数，默认 3 |
| `--contrast <f>` | 对比度阈值，默认 0.04 |
| `--no-upsample` | 关闭首层 2× 上采样（默认开启上采样） |
| `--dump --out <path>` | 导出关键点与描述子到二进制文件（见下） |

### 导出文件格式（`--dump --out`）

小端二进制：

```
int32 n                         // 关键点数量
float32 × 6 × n                 // 每个关键点：x, y, sigma, angle(度), resp, octave
float32 × 128 × n               // 每个关键点的 128 维描述子（按关键点顺序排列）
```

## 常见问题

| 现象 | 处理 |
|---|---|
| `'cl' 不是内部或外部命令` | `vcvars64.bat` 路径填错或未安装 C++ 桌面开发组件，按“编译”第 1 步修改第 2 行 |
| 找不到 `nvrtc.h` / `cuda.lib` / `nvrtc.lib` | `set CUDA=...` 路径不对，或未安装 CUDA Toolkit（仅装驱动不够），按第 2 步修改第 3 行 |
| `无法打开 build\siftbench.exe` 或找不到 `build\` | 确认已运行 `build.bat`；脚本会自动创建 `build\` 目录，若仍失败请查看编译错误输出 |
| `nvrtc: invalid source` / `NVRTC compile failed` | 确认 `src/sift_kernels.cu` 存在且未被修改；在 `sift_gpu` 目录下运行程序，或显式传 `--kernel <绝对路径>`；检查 `src/sift_gpu.cpp` 中的 `compute_75` 是否适合当前显卡 |
| `[CUDA ERROR] ...` | 检查 NVIDIA 驱动是否正常、显卡是否可用（`nvidia-smi`），以及 CUDA Toolkit 版本与驱动是否匹配 |
| `no such file ...` / `failed to read PNG ...` / 读到错误尺寸 | 检查图片路径是否存在；`.bgr` 必须是“`int32 w`、`int32 h` + BGR24”格式，按上文示例转换；PNG 请确认文件未损坏且可正常解码 |
| `count` 为 0 | 检查输入图是否正确（尺寸、通道顺序）、图像是否过于平滑，或适当降低 `--contrast`（如 0.02） |

## 旋转20°匹配测试

`test_sift_gpu.py.py` 直接读取 `data\q_ref.png` 与 `data\q_rot20.png`，调用 `build\siftbench.exe --mode gpu` 将关键点与描述子导出到当前目录的 `q_ref.bin`、`q_rot20.bin`，再用 OpenCV 完成 Lowe 比值匹配（默认阈值 0.72）与 RANSAC 单应校验，输出 `figs\match_result.png`。

依赖 Python 3、`numpy` 与 `opencv-python`。在 `sift_gpu` 目录下运行：

```bat
python test_sift_gpu.py.py
```

默认测试结果：`q_ref` 关键点 2350 个，`q_rot20` 关键点 2037 个；比值检验匹配 1070 对，RANSAC 内点 1046 对（内点率 97.76%）。

## 说明与限制

- 程序默认在第 0 个 CUDA 设备上运行（`cuDeviceGet(&dev, 0)`），多卡机器如需指定设备要自行修改 `src/sift_gpu.cpp`。
- `--mode cpu` / `cpu_omp` 是与 GPU 实现逐阶段对齐的参考实现，仅用于验证，性能不代表优化后的 CPU SIFT。
- 本仓库不包含 OpenCV 对比基线；如需对比请自行用 `cv2.SIFT_create()` 等其他代码测量。