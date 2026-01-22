import argparse
from os import path as osp
# 假设 basicsr 的依赖是可用的
from basicsr.utils import scandir
from basicsr.utils.lmdb_util import make_lmdb_from_imgs


def prepare_keys_df2k(folder_path):
    """Prepare image path list and keys for DF2K dataset.

    Args:
        folder_path (str): Folder path.

    Returns:
        list[str]: Image path list.
        list[str]: Key list.
    """
    print(f'Reading image path list from {folder_path} ...')
    # 假设 DF2K 的子图为 PNG 格式，且在非递归模式下扫描
    img_path_list = sorted(list(scandir(folder_path, suffix='png', recursive=False)))
    # 键 (keys) 使用文件名 (不包含后缀)
    keys = [osp.basename(img_path).split('.png')[0] for img_path in img_path_list]

    return img_path_list, keys


def create_lmdb_for_df2k():
    """Create lmdb files for the DF2K dataset (HR and LRx4).

    IMPORTANT: 请根据您的实际数据路径（/root/autodl-tmp/DF2K/...）修改下面的 folder_path 和 lmdb_path。
    """
    print('===================================================')
    print('Starting LMDB conversion for DF2K dataset...')
    print('===================================================')

    # --- 1. HR images (GT) ---
    # 原始图片输入路径 (请检查此路径是否正确)
    folder_path_hr = '/root/autodl-tmp/DF2K/DF2K/DF2K_HR_sub'
    # 输出的 LMDB 文件路径
    lmdb_path_hr = './datasets/DF2K_HR_sub.lmdb'
    print('\n--- Processing HR Images (GT) ---')
    print(f'Input Folder: {folder_path_hr}')
    print(f'Output LMDB: {lmdb_path_hr}')

    img_path_list_hr, keys_hr = prepare_keys_df2k(folder_path_hr)
    make_lmdb_from_imgs(folder_path_hr, lmdb_path_hr, img_path_list_hr, keys_hr)
    print(f'HR LMDB created successfully with {len(keys_hr)} items.')

    # --- 2. LRx4 images (LQ) ---
    # 原始图片输入路径 (请检查此路径是否正确)
    folder_path_lq = '/root/autodl-tmp/DF2K/DF2K/DF2K_LR_bicubic/X4_sub'
    # 输出的 LMDB 文件路径
    lmdb_path_lq = './datasets/DF2K_LR_bicubic_X4_sub.lmdb'
    print('\n--- Processing LRx4 Images (LQ) ---')
    print(f'Input Folder: {folder_path_lq}')
    print(f'Output LMDB: {lmdb_path_lq}')

    img_path_list_lq, keys_lq = prepare_keys_df2k(folder_path_lq)
    make_lmdb_from_imgs(folder_path_lq, lmdb_path_lq, img_path_list_lq, keys_lq)
    print(f'LRx4 LMDB created successfully with {len(keys_lq)} items.')

    print('\n===================================================')
    print('DF2K LMDB conversion complete.')
    print('===================================================')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create LMDB for DF2K dataset.')

    # 强制将 dataset 参数设置为 DF2K，以便直接运行
    parser.add_argument(
        '--dataset',
        type=str,
        default='df2k',
        help="The only supported option is 'df2k'.")
    args = parser.parse_args()

    if args.dataset.lower() == 'df2k':
        create_lmdb_for_df2k()
    else:
        # 如果用户输入了其他参数，则抛出错误
        raise ValueError(f"Only DF2K is supported in this script. Received: {args.dataset}")