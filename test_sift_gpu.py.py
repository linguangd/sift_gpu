# -*- coding: utf-8 -*-
r"""运行方式（在 sift_gpu目录下）：
    python test_sift_gpu.py.py

依赖：
    build\siftbench.exe（需要用 build.bat 重新生成）
    data\q_ref.png、data\q_rot20.png（GPU 程序输入与绘制匹配图）
    Python 3 + numpy + opencv-python

输出：
    当前目录 q_ref.bin、q_rot20.bin（关键点与描述子导出）
    figs\match_result.png
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXE = ROOT / "build" / "siftbench.exe"
FIG = ROOT / "figs"
DEFAULT_OUT = FIG / "match_result.png"
DEFAULT_RATIO = 0.72


def load_dump(path: Path):
    raw = path.read_bytes()
    n = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    kp = np.frombuffer(raw[4:4 + n * 24], dtype=np.float32).copy().reshape(n, 6)
    off = 4 + n * 24
    desc = np.frombuffer(raw[off:off + n * 512], dtype=np.float32).copy().reshape(n, 128)
    return kp, desc


def run_sift(tag: str):
    if not EXE.exists():
        raise FileNotFoundError(
            f"未找到 {EXE}，请先在 D:\\sift_gpu 下运行 build.bat 生成可执行文件。"
        )
    out_bin = ROOT / f"{tag}.bin"
    cmd = [
        str(EXE),
        "--img", str(DATA / f"{tag}.png"),
        "--mode", "gpu",
        "--iters", "1",
        "--dump",
        "--out", str(out_bin),
    ]
    # 以 ROOT 为工作目录，程序默认从 src/sift_kernels.cu 读取核函数源码
    r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"siftbench 运行失败（{tag}），返回码 {r.returncode}\n"
            f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
        )
    return load_dump(out_bin)


def main():
    ap = argparse.ArgumentParser(description="测试关键点检测与匹配效果：旋转20°匹配结果")
    ap.add_argument("--ratio", type=float, default=DEFAULT_RATIO,
                    help="Lowe 比值阈值，默认 0.72（与原图生成脚本一致）")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT),
                    help="输出图片路径，默认 figs\\match_result.png")
    args = ap.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    FIG.mkdir(parents=True, exist_ok=True)

    k1, d1 = run_sift("q_ref")
    k2, d2 = run_sift("q_rot20")

    bf = cv2.BFMatcher(cv2.NORM_L2)
    m = bf.knnMatch(d1, d2, k=2)
    good = [a for a, b in m if a.distance < args.ratio * b.distance]
    if not good:
        raise RuntimeError("没有通过比值判据的匹配对")

    src = k1[:, :2][[g.queryIdx for g in good]].reshape(-1, 1, 2)
    dst = k2[:, :2][[g.trainIdx for g in good]].reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0,
                                  maxIters=5000, confidence=0.995)
    if H is None or mask is None:
        raise RuntimeError("findHomography 计算失败")
    mask = mask.ravel().astype(bool)

    i1 = cv2.imread(str(DATA / "q_ref.png"), cv2.IMREAD_COLOR)
    i2 = cv2.imread(str(DATA / "q_rot20.png"), cv2.IMREAD_COLOR)
    if i1 is None or i2 is None:
        raise FileNotFoundError("读取 data\\q_ref.png 或 data\\q_rot20.png 失败")

    h = 300
    i1 = cv2.resize(i1, (int(i1.shape[1] * h / i1.shape[0]), h))
    i2 = cv2.resize(i2, (int(i2.shape[1] * h / i2.shape[0]), h))
    sx1 = i1.shape[1] / 800.0
    sy1 = i1.shape[0] / 600.0
    sx2 = i2.shape[1] / 800.0
    sy2 = i2.shape[0] / 600.0

    canvas = np.zeros((h, i1.shape[1] + i2.shape[1], 3), np.uint8)
    canvas[:, :i1.shape[1]] = i1
    canvas[:, i1.shape[1]:] = i2

    # 固定随机种子，保证每次抽取的 40 条绿色内点连线一致
    rng = np.random.default_rng(0)
    sel = np.where(mask)[0]
    sel = rng.choice(sel, size=min(40, len(sel)), replace=False)
    for t in sel:
        p1 = (int(src[t, 0, 0] * sx1), int(src[t, 0, 1] * sy1))
        p2 = (int(dst[t, 0, 0] * sx2) + i1.shape[1], int(dst[t, 0, 1] * sy2))
        cv2.line(canvas, p1, p2, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, (0, 0, 255), -1)
        cv2.circle(canvas, p2, 2, (0, 0, 255), -1)

    ok = cv2.imwrite(str(out_path), canvas)
    if not ok:
        raise RuntimeError(f"写入图片失败：{out_path}")

    n_good = len(good)
    n_inliers = int(mask.sum())
    print(f"关键点数量：q_ref={len(k1)}，q_rot20={len(k2)}")
    print(f"Lowe 比值阈值：{args.ratio}")
    print(f"比值检验匹配数：{n_good}")
    print(f"RANSAC 内点数：{n_inliers}")
    print(f"内点率：{n_inliers / n_good * 100:.2f}%")
    print(f"输出图片：{out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())