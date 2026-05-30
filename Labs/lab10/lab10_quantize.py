import torch
import matplotlib.pyplot as plt

def affine_quantize(tensor):
    """
    Quantizes a tensor using asymmetric affine quantization to 8 bits.
    Returns the quantized tensor (as torch.uint8), scale, and zero_point.
    """
    ### TODO: Implement asymmetric affine quantization
    # 1. Determine qmin and qmax for 8-bit unsigned integer
    # Hint: qmin is 0, qmax is (2^num_bits - 1)
    # 2. Calculate min and max of the tensor
    # 3. Compute scale
    # 4. Compute zero_point and clamp to [qmin, qmax]
    # 5. Quantize the tensor, round, and clamp
    qmin = 0
    qmax = 255
    t_min = tensor.min().item()
    t_max = tensor.max().item()
    scale = (t_max - t_min) / (qmax - qmin)
    zero_point = qmin - t_min / scale
    zero_point = int(round(zero_point))
    zero_point = max(qmin, min(qmax, zero_point))
    q_tensor = torch.round(tensor / scale + zero_point)
    q_tensor = torch.clamp(q_tensor, qmin, qmax)
    return q_tensor.to(torch.uint8), scale, zero_point

def affine_dequantize(q_tensor, scale, zero_point):
    """
    Dequantizes the quantized tensor back to float32.
    """
    ### TODO: Implement dequantization
    return (q_tensor.float() - zero_point) * scale

def per_channel_quantize(tensor):
    """
    Quantizes a 2D weight matrix per output channel (dim=0) to 8 bits.
    """
    ### TODO: Implement per-channel quantization
    # Hint: Use keepdim=True when calculating min/max along dim=1
    qmin = 0
    qmax = 255
    t_min = tensor.min(dim=1, keepdim=True)[0]
    t_max = tensor.max(dim=1, keepdim=True)[0]
    scale = (t_max - t_min) / (qmax - qmin)
    zero_point = qmin - t_min / scale
    zero_point = torch.round(zero_point).to(torch.int32)
    zero_point = torch.clamp(zero_point, qmin, qmax)
    q_tensor = torch.round(tensor / scale + zero_point)
    q_tensor = torch.clamp(q_tensor, qmin, qmax)
    return q_tensor.to(torch.uint8), scale, zero_point

if __name__ == "__main__":
    print("=" * 60)
    print("Lab 10: Linear Quantization & Granularity Comparison")
    print("=" * 60)

    # Generate a skewed weight distribution (e.g., combining two gaussians)
    torch.manual_seed(42)
    weights = torch.randn((128, 128))
    weights[:, :64] *= 5.0  # Make the first 64 columns have much larger variance
    
    print(f"Original weight shape: {weights.shape}, min: {weights.min():.2f}, max: {weights.max():.2f}")
    
    # Task 1: Affine Quantization
    print("\n--- Task 1: Affine Quantization (Per-Tensor) ---")
    try:
        q_tensor, scale, zero_point = affine_quantize(weights)
        dq_tensor = affine_dequantize(q_tensor, scale, zero_point)
        mse_tensor = torch.nn.functional.mse_loss(weights, dq_tensor).item()
        print(f"Per-tensor Quantization MSE: {mse_tensor:.6f}")
    except Exception as e:
        print(f"Task 1 Not Implemented or Error: {e}")
        mse_tensor = None
    
    # Task 2: Per-Channel Quantization
    print("\n--- Task 2: Per-Channel Quantization ---")
    try:
        q_tensor_c, scale_c, zp_c = per_channel_quantize(weights)
        dq_tensor_c = affine_dequantize(q_tensor_c, scale_c, zp_c)
        mse_channel = torch.nn.functional.mse_loss(weights, dq_tensor_c).item()
        print(f"Per-channel Quantization MSE: {mse_channel:.6f}")
        
        if mse_tensor is not None:
            print(f"Improvement over per-tensor: {((mse_tensor - mse_channel) / mse_tensor * 100):.2f}%")
    except Exception as e:
        print(f"Task 2 Not Implemented or Error: {e}")
