import torch

def group_quantize(tensor: torch.Tensor, group_size: int = 64):
    """
    Problem 2: Group-wise Quantization [30 points]
    
    Args:
        tensor: Weight matrix of shape (out_features, in_features)
        group_size: Number of elements per group (must divide in_features)
        
    Returns:
        q_tensor: Quantized tensor of shape (out_features, in_features // G, G), dtype=uint8
        scales: Scales of shape (out_features, in_features // G, 1)
        zero_points: Zero points of shape (out_features, in_features // G, 1)
    """
    out_features, in_features = tensor.shape
    assert in_features % group_size == 0, "in_features must be divisible by group_size"
    
    qmin = 0
    qmax = 255
    
    ### TODO:
    # Perform asymmetric affine quantization independently for each group of size `group_size`.
    # You must derive the `scale` and `zero_point` along the correct dimension.
    # Ensure numerical stability (e.g. handle division by zero) and properly clamp the values before casting to uint8.
    # --- Your code starts here ---
    num_groups = in_features // group_size
    tensor_reshaped = tensor.view(out_features, num_groups, group_size)

    w_min = tensor_reshaped.min(dim=2, keepdim=True).values
    w_max = tensor_reshaped.max(dim=2, keepdim=True).values

    scales = (w_max - w_min) / (qmax - qmin) # (d_out, num_groups, 1)
    scales = torch.where(scales == 0, torch.ones_like(scales), scales) # Avoid division by zero
    zero_points = torch.clamp(torch.round(qmin - w_min / scales), qmin, qmax) # (d_out, num_groups, 1)

    q_tensor = torch.clamp(torch.round(tensor_reshaped / scales + zero_points), qmin, qmax).to(torch.uint8) # (d_out, num_groups, group_size)
    return q_tensor, scales, zero_points
    # --- Your code ends here ---


def group_dequantize(q_tensor: torch.Tensor, scales: torch.Tensor, zero_points: torch.Tensor) -> torch.Tensor:
    """
    Dequantizes the group-quantized tensor back to float32 and restores original shape.
    """
    ### TODO:
    # Reconstruct the floating-point tensor using the scales and zero points.
    # Ensure the returned tensor shape matches the original unquantized weight matrix.
    
    # --- Your code starts here ---
    in_features = q_tensor.shape[1] * q_tensor.shape[2]
    q_tensor = q_tensor.float()
    scales = scales.float() 
    zero_points = zero_points.float() 
    dq_tensor = scales * (q_tensor - zero_points) 
    return dq_tensor.view(q_tensor.shape[0], in_features)
    # --- Your code ends here ---

if __name__ == "__main__":
    print("=" * 60)
    print("Task 2: Group-wise Quantization")
    print("=" * 60)

    torch.manual_seed(42)
    # 128 out_features, 256 in_features
    weights = torch.randn((128, 256))
    
    # Introduce an extreme outlier in one group
    weights[0, 5] = 100.0 

    try:
        q_tensor, scales, zps = group_quantize(weights, group_size=64)
        dq_tensor = group_dequantize(q_tensor, scales, zps)
        
        mse = torch.nn.functional.mse_loss(weights, dq_tensor).item()
        print(f"Group-wise MSE (G=64): {mse:.6f}")
        
        # Compare with per-tensor to see the benefit
        w_min, w_max = weights.min(), weights.max()
        scale_pt = (w_max - w_min) / 255
        zp_pt = torch.clamp(0 - torch.round(w_min / scale_pt), 0, 255)
        q_pt = torch.clamp(torch.round(weights / scale_pt + zp_pt), 0, 255)
        dq_pt = scale_pt * (q_pt - zp_pt)
        mse_pt = torch.nn.functional.mse_loss(weights, dq_pt).item()
        
        print(f"Per-tensor MSE: {mse_pt:.6f}")
        print(f"Group quantization improved MSE by a factor of {mse_pt / mse:.2f}x")
    except NotImplementedError:
        print("[Skip] Not implemented.")
