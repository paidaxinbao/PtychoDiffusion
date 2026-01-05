"""
可视化DDIM采样过程中间结果的脚本

使用方法:
    python scripts/visualize_intermediate_results.py --intermediate_file path/to/intermediate_results.pt --output path/to/output.png
"""

import os
import sys
import argparse
import torch

# 添加源代码路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.viz import visualize_ddim_sampling_process


def main():
    parser = argparse.ArgumentParser(description="Visualize DDIM sampling intermediate results")
    parser.add_argument("--intermediate_file", type=str, required=True, 
                       help="Path to intermediate_results.pt file")
    parser.add_argument("--output", type=str, required=True,
                       help="Output image path")
    parser.add_argument("--title", type=str, default="DDIM Sampling Process",
                       help="Figure title")
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.intermediate_file):
        print(f"Error: Intermediate file not found: {args.intermediate_file}")
        return
    
    # 加载中间结果
    print(f"Loading intermediate results from: {args.intermediate_file}")
    intermediate_results = torch.load(args.intermediate_file)
    
    # 检查数据格式
    if not isinstance(intermediate_results, dict):
        print("Error: Invalid intermediate results format")
        return
    
    if 'after_guidance' not in intermediate_results and 'after_dc' not in intermediate_results:
        print("Error: No valid intermediate results found")
        return
    
    # 打印统计信息
    n_guidance = len(intermediate_results.get('after_guidance', []))
    n_dc = len(intermediate_results.get('after_dc', []))
    print(f"Found {n_guidance} intermediate results after guidance")
    print(f"Found {n_dc} intermediate results after DC")
    
    # 可视化
    print(f"Generating visualization...")
    try:
        fig = visualize_ddim_sampling_process(
            intermediate_results,
            save_path=args.output,
            title=args.title
        )
        print(f"Visualization saved to: {args.output}")
    except Exception as e:
        print(f"Error during visualization: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

