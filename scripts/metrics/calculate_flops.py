import torch
from thop import profile

# -------------------------------------------------------------------------
# 【关键步骤】修改这里的导入路径
# 假设你的模型文件保存在 basicsr/archs/bsrn_arch.py 中，且类名为 BSRN
# 如果文件名不同，请修改 'basicsr.archs.bsrn_arch'
# -------------------------------------------------------------------------
from basicsr.archs.BSRN_arch import BSRN

def main():
    # 设定学术界标准的输出分辨率 (720p)
    # 这样计算出的 M-Adds (G) 才能与 BSRN/ELAN 等论文对齐
    target_h, target_w = 720, 1280

    # 设定要测试的倍率
    scales = [2, 3, 4]

    print(f"\n{'=' * 60}")
    print(f"{'Scale':<10} | {'Input (LR)':<15} | {'Params (K)':<12} | {'M-Adds (G)':<12}")
    print(f"{'-' * 60}")

    for scale in scales:
        # 1. 计算 LR 输入尺寸
        lr_h = target_h // scale
        lr_w = target_w // scale

        # 2. 实例化模型
        # 请确保这里的参数与你 options/train_xxx.yml 配置文件中的 network_g 参数一致
        model = BSRN(
            num_in_ch=3,
            num_feat=48,  # 根据你的设置调整
            num_block=8,  # 根据你的设置调整
            num_out_ch=3,
            upscale=scale,  # 关键：传入当前倍率
            conv='BSConvU',  # 使用你最终确定的卷积
            upsampler='pixelshuffledirect',
            p=0.25
        )

        # 3. 准备 Dummy Input
        # 注意：BasicSR 通常在 GPU 上训练，但计算 FLOPs 建议在 CPU 上进行以避免显存干扰，
        # 且 thop 在 CPU 上运行通常更稳定。
        device = torch.device('cpu')
        model.to(device)
        model.eval()

        input_tensor = torch.randn(1, 3, lr_h, lr_w).to(device)

        # 4. 使用 thop 计算
        # profile 会自动追踪模型的前向传播
        try:
            macs, params = profile(model, inputs=(input_tensor,), verbose=False)
        except Exception as e:
            print(f"Error at scale {scale}: {e}")
            continue

        # 5. 格式化输出
        # Params: 转换为 K (千)
        # M-Adds (MACs): 转换为 G (十亿)
        params_k = params / 1e3
        macs_g = macs / 1e9

        print(f"x{scale:<9} | {lr_h}x{lr_w:<11} | {params_k:<12.2f} | {macs_g:<12.2f}")

    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()