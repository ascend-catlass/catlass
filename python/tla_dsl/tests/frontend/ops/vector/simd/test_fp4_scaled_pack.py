import catlass.tla as tla


@tla.kernel
def scaled_pack_registers():
    raw = tla.allocate(4 * 544, tla.UInt8, tla.AddressSpace.ub, 32)
    ids = tla.allocate(8, tla.UInt16, tla.AddressSpace.ub, 32)
    packed = tla.allocate(33 * 512, tla.BFloat16, tla.AddressSpace.ub, 32)
    register = tla.make_layout(tla.make_shape(128), tla.make_stride(1))
    payload_layout = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lanes = tla.arange(base=0, dtype=tla.Int16)
            rows = tla.shift_right(lanes, 5)
            offsets = (tla.shift_left(rows, 9) + lanes).bitcast(tla.UInt16)
            sign_offsets = tla.shift_left(rows, 1).bitcast(tla.UInt16)
            scales = tla.gather(tla.make_tensor(raw + 256, register), offsets)
            signs = tla.gather(tla.make_tensor(ids + 1, register), sign_offsets)
            valid = tla.cmp(signs.bitcast(tla.Int16), 0, mode="ge")
            codes = tla.where(valid, scales, tla.full(0, dtype=tla.Int16).bitcast(tla.UInt16))
            encoded = codes.bitcast(tla.Float8E4M3FN)
            even = encoded.to(tla.Float32, tla.params.CastParams(
                reg_slot=tla.params.RegSlot.ZERO)).bitcast(tla.UInt32)
            odd = encoded.to(tla.Float32, tla.params.CastParams(
                reg_slot=tla.params.RegSlot.TWO)).bitcast(tla.UInt32)
            high_half = tla.bitwise_and(odd, tla.full(-65536, dtype=tla.Int32).bitcast(tla.UInt32))
            weights = tla.bitwise_or(tla.shift_right(even, 16), high_half).bitcast(tla.BFloat16)
            payload = tla.make_tensor(raw, payload_layout).load(tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_UNPACK4_B8))
            values = payload.bitcast(tla.Float4E2M1x2).to(
                tla.BFloat16, tla.params.CastParams(
                    sat_mode=tla.params.SatMode.UNKNOWN,
                    round_mode=tla.params.RoundMode.CAST_NONE))
            tla.make_tensor(packed, register).store(
                tla.mul(values, weights), params=tla.params.BlockStoreParams(block_stride=33))


def test_scaled_fp4_pack_register_routes(compiler_tlair):
    ir = compiler_tlair(scaled_pack_registers)
    gather = [line for line in ir.splitlines() if '"tla.gather"' in line]
    cast = [line for line in ir.splitlines() if '"tla.cast"' in line]
    assert len(gather) == 2
    assert all("!tla.vector<128xui16>" in line for line in gather)
    assert len(cast) == 3
    assert "trait = array<i32: 0," in cast[0]
    assert "trait = array<i32: 2," in cast[1]
    assert "!tla.f4e2m1x2" in cast[2]
    assert "tla.extern" not in ir
