    // After grading, before RGBA8 quantization. Scale all channels together.
    // The peak curve joins identity with slope 1 at 0.25. Its derivative
    // stays above 1 - 2 * 0.12 / 0.25, so brighter peaks stay brighter.
    let peak = max(result.x, max(result.y, result.z));
    let weight = max(1.0 - 4.0 * peak, 0.0);
    result *= 1.0 + 0.12 * weight * weight / (peak + 0.004);
