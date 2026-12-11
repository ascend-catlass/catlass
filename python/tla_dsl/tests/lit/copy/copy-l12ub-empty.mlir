// RUN: %tla_compile %s -o - | %filecheck %s
// RUN: sed 's/!tla.shape<0,32>/!tla.shape<1,0>/g' %s | %tla_compile - -o - | %filecheck %s

!empty = !tla.shape<0,32>
!physical = !tla.shape<(16,1),(32,1)>
!pitch = !tla.stride<(32,512),(1,512)>
!layout = !tla.layout<!physical, !pitch, !empty, zN>
!zero = !tla.coord<0,0>
!l1_ptr = !tla.ptr<ui8, l1, 32>
!ub_ptr = !tla.ptr<ui8, ub, 32>
!l1 = !tla.tensor<!layout, !zero, !l1_ptr>
!ub = !tla.tensor<!layout, !zero, !ub_ptr>

module {
  tla.func @empty_l12ub() attributes {tla.core_ratio = array<i64: 1, 2>} {
    %src = tla.alloc_ptr{size_bytes = 32} -> !l1_ptr
    %dst = tla.alloc_ptr{size_bytes = 32} -> !ub_ptr
    %shape = tla.make_shape -> !physical
    %origin = tla.make_shape -> !empty
    %stride = tla.make_stride -> !pitch
    %layout = tla.make_layout %shape, %stride origin %origin {layoutTag = #tla.layout_tag<zN>} : !physical, !pitch origin !empty -> !layout
    %coord = tla.make_coord -> !zero
    %l1 = tla.make_tensor %src, %layout, %coord : !l1_ptr, !layout, !zero -> !l1
    %ub = tla.make_tensor %dst, %layout, %coord : !ub_ptr, !layout, !zero -> !ub
    tla.cube {
      tla.copy %ub, %l1 : !ub, !l1
    }
    "tla.vector"() ({
      tla.pipe_barrier[<all>]
    }) : () -> ()
    tla.return
  }
}

// CHECK-LABEL: func.func @empty_l12ub
// CHECK-NOT: @copy_l1_zN_to_ub_zN_uint8_t
