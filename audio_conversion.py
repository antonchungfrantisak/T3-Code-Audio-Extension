"""Shared, bit-identical audio conversion for live and sealed recordings."""
import numpy as np

def convert_float32_bytes_to_pcm16_bytes(block: bytes) -> bytes:
    values = np.frombuffer(block,dtype="<f4")
    clipped = np.clip(np.where(np.isfinite(values), values, 0), -1, 1)
    return np.where(clipped <= -1,-32768,np.rint(clipped.astype(np.float64)*32767)).astype("<i2").tobytes()


