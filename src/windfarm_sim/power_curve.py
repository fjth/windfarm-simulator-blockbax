import math

def theoretical_power_mw(v_ms: float, rated_power_mw: float, cut_in: float, rated_v: float, cut_out: float) -> float:
    v = max(0.0, float(v_ms))
    if v < cut_in:
        return 0.0
    if v < rated_v:
        # Smooth cubic ramp from cut-in to rated
        x = (v - cut_in) / (rated_v - cut_in)
        return rated_power_mw * (x ** 3)
    if v < cut_out:
        return rated_power_mw
    return 0.0

def actual_from_theoretical(p_theoretical_mw: float) -> float:
    # Force actual to be slightly lower than theoretical by applying loss factor and small noise
    # Loss 2–8% and a small negative bias; clamp >=0 and <= theoretical
    if p_theoretical_mw <= 0.0:
        return 0.0
    import random
    loss_factor = 1.0 - random.uniform(0.02, 0.08)
    noise = random.uniform(-0.15, 0.05)  # MW
    value = p_theoretical_mw * loss_factor + noise
    value = min(max(0.0, value), p_theoretical_mw - 1e-6)
    return max(0.0, value)
