"""Check FP8 scaled packing into a pitched BF16 zN tile on Ascend 950."""

import argparse

import numpy as np

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack, make_fake_tensor


@tla.jit
def pack_fp8_public(ids_ptr, raw_ptr, scale_mem, packed_mem):
    register128 = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    ids = tla.make_tensor(ids_ptr, tla.make_layout(tla.make_shape(32), tla.make_stride(1)))
    payload = tla.make_tensor(raw_ptr, tla.make_layout(
        tla.make_shape(32, 544), tla.make_stride(544, 1)))
    scale_rows = tla.make_tensor(scale_mem, tla.make_layout(
        tla.make_shape(32, 16), tla.make_stride(16, 1)))
    packed = tla.make_layout(tla.make_shape(33 * 512), tla.make_stride(1))

    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        lane = tla.arange(base=0, dtype=tla.Int16)
        scale_row = tla.shift_right(lane, 4)
        offsets = (scale_row * 528 + lane).bitcast(tla.UInt16)
        id_offsets = tla.shift_left(scale_row, 1).bitcast(tla.UInt16)
        id_halfwords = tla.recast_ptr(ids_ptr, dtype=tla.UInt16)
        zero16 = tla.full(0, dtype=tla.UInt16)
        subnormal = tla.full(0x0040, dtype=tla.UInt16)
        quiet_nan = tla.full(0x7FC0, dtype=tla.UInt16)
        for group in tla.range(4):
            scale_bytes = tla.make_tensor(raw_ptr + 512 + group * (8 * 544), register128)
            signs = tla.make_tensor(id_halfwords + 1 + group * 16, register128)
            codes = tla.gather(scale_bytes, offsets, mask=mask)
            valid_scales = tla.cmp(tla.gather(signs, id_offsets, mask=mask).bitcast(tla.Int16), 0, mode="ge")
            bits = tla.shift_left(codes, 7)
            bits = tla.where(tla.cmp(codes, 0, mode="eq"), subnormal, bits)
            bits = tla.where(tla.cmp(codes, 255, mode="eq"), quiet_nan, bits)
            result = tla.where(valid_scales, bits, zero16).bitcast(tla.BFloat16)
            tla.make_tensor(scale_mem + group * 128, register128).store(result, mask=mask)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

        first = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
        third = tla.params.CastParams(reg_slot=tla.params.RegSlot.TWO)
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B8)
        e2b = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_E2B_B16)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        store = tla.params.BlockStoreParams(block_stride=33)
        zero32 = tla.full(0, dtype=tla.UInt32)
        for row in tla.range(32):
            index = tla.tile_view(ids, tla.make_shape(1), tla.make_coord(row)).load(brc)
            valid = tla.cmp(index, 0, mode="ge")
            scales0 = tla.tile_view(scale_rows, tla.make_shape(1, 8), tla.make_coord(row, 0)).load(e2b)
            scales1 = tla.tile_view(scale_rows, tla.make_shape(1, 8), tla.make_coord(row, 1)).load(e2b)
            factor0, factor1 = tla.interleave(scales0, scales0)
            factor2, factor3 = tla.interleave(scales1, scales1)
            factors = (factor0, factor1, factor2, factor3)
            for chunk in tla.range_constexpr(4):
                raw_bytes = tla.tile_view(payload, tla.make_shape(1, 128), tla.make_coord(row, chunk))
                encoded = raw_bytes.load(unpack).bitcast(tla.Float8E4M3FN)
                even = encoded.to(tla.Float32, first).bitcast(tla.UInt32)
                odd = encoded.to(tla.Float32, third).bitcast(tla.UInt32)
                joined = tla.bitwise_or(tla.shift_right(even, 16), odd)
                values = tla.where(valid, joined, zero32).bitcast(tla.BFloat16)
                destination = tla.make_tensor(packed_mem + chunk * 128 * 33 + row * 16, packed)
                destination.store(tla.mul(values, factors[chunk]), params=store, mask=mask)


@tla.kernel
def pack_fp8_kernel(ids: tla.Tensor, raw: tla.Tensor, packed: tla.Tensor) -> None:
    ids_ptr = tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 32)
    raw_ptr = tla.allocate(32 * 544, tla.UInt8, tla.AddressSpace.ub, 32)
    scales = tla.allocate(32 * 16, tla.BFloat16, tla.AddressSpace.ub, 32)
    packed_ptr = tla.allocate(33 * 512, tla.BFloat16, tla.AddressSpace.ub, 32)
    ids_buffer = tla.make_tensor_like(ids_ptr, ids, tla.arch.RowMajor)
    raw_buffer = tla.make_tensor_like(raw_ptr, raw, tla.arch.RowMajor)
    packed_buffer = tla.make_tensor_like(packed_ptr, packed, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    packed_ready = tla.flag("packed_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(ids_buffer, ids)
        tla.copy(raw_buffer, raw)
        tla.copy(packed_buffer, packed)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        pack_fp8_public(ids_ptr, raw_ptr, scales, packed_ptr)
        tla.set_flag(packed_ready)
        tla.wait_flag(packed_ready)
        tla.copy(packed, packed_buffer)
        tla.pipe_barrier(tla.pipes.ALL)


def make_inputs():
    rows = np.arange(32, dtype=np.int32)
    ids = (rows * 7) % 13
    ids[rows % 5 == 0] = -1
    source_rows = np.maximum(ids, 0)[:, None]
    columns = np.arange(512)
    exponents = 4 + (source_rows + columns // 8 + columns // 128) % 7
    fractions = (source_rows * 3 + columns) % 8
    negative = (source_rows + columns // 2) % 2
    payload = (negative << 7) | (exponents << 3) | fractions
    scale_codes = 124 + (source_rows * 3 + np.arange(16)) % 7
    raw = np.full((32, 544), 0xA5, dtype=np.uint8)
    raw[:, :512] = payload
    raw[:, 512:528] = scale_codes

    # Decode E4M3FN normal values and multiply by E8M0 powers of two.
    values = np.ldexp((1 - 2 * negative) * (1 + fractions / 8), exponents - 7)
    values = np.ldexp(values, np.repeat(scale_codes - 127, 32, axis=1))
    values[ids < 0] = 0
    # These inputs produce exact BF16 results.
    bits = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    before = np.full((32, 33, 16), 0x5A5A, dtype=np.uint16)
    expected = before.copy()
    expected[:, :32, :] = bits.reshape(32, 32, 16).transpose(1, 0, 2)
    return ids, raw.reshape(-1), before.reshape(-1), expected.reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    ids, raw, before, expected = make_inputs()
    dtypes = (tla.Int32, tla.UInt8, tla.BFloat16)
    buffers = (ids, raw, before.view(np.int16))
    compiled = pack_fp8_kernel.compile(
        type_args=tuple(
            make_fake_tensor(dtype, buffer.shape, (1,), layout_tag=tla.arch.RowMajor)
            for dtype, buffer in zip(dtypes, buffers)
        ),
        options="--npu-arch 3510",
    )
    if args.compile_only:
        print(f"Compiled FP8 pack to {compiled.kernel_binary_path}")
        return

    import torch
    import torch_npu  # noqa: F401

    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    tensors = [torch.from_numpy(buffer.copy()).to(device) for buffer in buffers]
    tensors[-1] = tensors[-1].view(torch.bfloat16)
    views = [
        from_dlpack(tensor, element_type=dtype, layout_tag=tla.arch.RowMajor)
        for tensor, dtype in zip(tensors, dtypes)
    ]
    compiled(*views, block_num=1)
    torch.npu.synchronize(args.device)
    actual = tensors[-1].view(torch.int16).cpu().numpy().view(np.uint16)
    np.testing.assert_array_equal(actual, expected)
    print("FP8 pack matches the BF16 oracle, including masked rows and padding")


if __name__ == "__main__":
    main()
