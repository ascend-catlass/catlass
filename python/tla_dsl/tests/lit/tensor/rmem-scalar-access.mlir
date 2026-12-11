// RUN: %tla_compile %s -o %t --mlir-print-ir-after=tla-lower-rmem 2>&1 | %filecheck %s --check-prefix=RMEM
// RUN: %filecheck %s --check-prefix=FINAL < %t

!table = !tla.tensor<!tla.layout<!tla.shape<(2,3),4>, !tla.stride<(1,4),16>, !tla.shape<(2,3),4>, RowMajor>, !tla.coord<(0,0),0>, !tla.ptr<i32, rmem, 4>>
!flags = !tla.tensor<!tla.layout<!tla.shape<4>, !tla.stride<1>, !tla.shape<4>, ColumnMajor>, !tla.coord<0>, !tla.ptr<i1, rmem, 1>>
!out = !tla.tensor<!tla.layout<!tla.shape<4>, !tla.stride<1>, !tla.shape<4>, RowMajor>, !tla.coord<0>, !tla.ptr<i32, gm, 4>>

module {
  tla.func @private_scalar(%out: !out, %i: index, %j: index, %k: index, %cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %val = arith.constant 42 : i32
    %a = tla.make_rmem_tensor : !table
    %b = tla.make_rmem_tensor : !table
    tla.scalar_store %a[%i, %j, %k], %val : !table, i32
    tla.scalar_store %b[%i, %j, %k], %val : !table, i32
    %selected = scf.if %cond -> (!table) {
      scf.yield %a : !table
    } else {
      scf.yield %b : !table
    }
    %value = tla.scalar_load %selected[%i, %j, %k] : !table -> i32
    scf.for %l = %c0 to %k step %c1 {
      %f = tla.make_rmem_tensor : !flags
      tla.scalar_store %f[%l], %cond : !flags, i1
      %flag = tla.scalar_load %f[%l] : !flags -> i1
      scf.if %flag {
        tla.scalar_store %out[%l], %value : !out, i32
      }
    }
    tla.return
  }
}

// RMEM-LABEL: func.func @private_scalar
// RMEM-DAG: %[[FLAGS:.*]] = memref.alloca() {alignment = 1 : i64} : memref<4xi8>
// RMEM-DAG: %[[A:.*]] = memref.alloca() {alignment = 4 : i64} : memref<58xi32>
// RMEM-DAG: %[[B:.*]] = memref.alloca() {alignment = 4 : i64} : memref<58xi32>
// RMEM: arith.constant 4 : index
// RMEM: arith.muli
// RMEM: arith.constant 16 : index
// RMEM: arith.muli
// RMEM: memref.store {{.*}}, %[[B]][
// RMEM: %[[SELECTED:.*]] = scf.if {{.*}} -> (memref<58xi32>)
// RMEM: memref.load %[[SELECTED]][
// RMEM: scf.for
// RMEM-NOT: memref.alloca
// RMEM: arith.extui {{.*}} : i1 to i8
// RMEM: memref.store {{.*}}, %[[FLAGS]][
// RMEM: memref.load %[[FLAGS]][
// RMEM: arith.trunci {{.*}} : i8 to i1
// FINAL-LABEL: func.func @private_scalar
// FINAL-NOT: tla.make_rmem_tensor
// FINAL-NOT: rmem
// FINAL: memref.store
// FINAL-NOT: tla.scalar_store
