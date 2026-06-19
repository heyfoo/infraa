import struct
import time
import numpy as np
import torch
from safetensors import safe_open

# which tensors get ternary quantized
# must be 2D (matrices) and large enough to be worth it
def should_quantize(name, shape):
    if len(shape) != 2:
        return False
    if 'bias' in name:
        return False
    if 'layernorm' in name:
        return False
    if 'norm' in name:
        return False

    return True

def quantize_and_pack(w):
    threshold = w.abs().mean().item()

    ternary = torch.zeros_like(w, dtype=torch.int8)
    ternary[w >  threshold] =  1
    ternary[w < -threshold] = -1

    encoded = (ternary + 1).numpy().flatten().astype(np.uint8)
    encoded = encoded.reshape(-1, 4)

    packed = (encoded[:,0]       |
              encoded[:,1] << 2  |
              encoded[:,2] << 4  |
              encoded[:,3] << 6).astype(np.uint8)

    return packed, threshold

def main():
    src = 'model/model.safetensors'
    dst = 'model.bin'

    f = safe_open(src, framework='pt')
    keys = list(f.keys())

    print(f'tensors found: {len(keys)}')

    total_start = time.time()

    with open(dst, 'wb') as out:

        # write number of tensors
        out.write(struct.pack('I', len(keys)))

        for key in keys:
            t     = f.get_tensor(key).float()
            shape = list(t.shape)
            quant = should_quantize(key, shape)

            # write tensor header
            # format: name_len, name, ndim, shape, is_quantized
            name_bytes = key.encode('utf-8')
            out.write(struct.pack('I', len(name_bytes)))
            out.write(name_bytes)
            out.write(struct.pack('I', len(shape)))
            for s in shape:
                out.write(struct.pack('I', s))
            out.write(struct.pack('?', quant))

            if quant:
                packed, threshold = quantize_and_pack(t)
                out.write(struct.pack('f', threshold))
                out.write(packed.tobytes())
                print(f'Q {key}: {shape} → {len(packed)} bytes  threshold={threshold:.4f}')
            else:
                # store as FP32
                data = t.numpy().flatten().astype(np.float32)
                out.write(data.tobytes())
                print(f'F {key}: {shape} → {len(data)*4} bytes')

    elapsed = time.time() - total_start
    print(f'\ndone in {elapsed:.1f}s → {dst}')

main()