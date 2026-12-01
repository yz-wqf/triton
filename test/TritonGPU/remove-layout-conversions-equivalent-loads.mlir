// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritongpu-remove-layout-conversions -cse | FileCheck %s

// #blocked1 sliced along dim 1 and #blocked2 sliced along dim 0 are equivalent.

#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @merge_equivalent_loads
  // CHECK: [[LOAD:%.*]] = tt.load
  // CHECK-NOT: tt.load
  // CHECK: [[CVT:%.*]] = ttg.convert_layout [[LOAD]]
  // CHECK-NOT: tt.load
  // CHECK: tt.return [[LOAD]], [[CVT]]
  tt.func @merge_equivalent_loads(%ptr: !tt.ptr<i64>) -> (tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>) {
    %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %r1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %s0 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %s1 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %p0 = tt.addptr %s0, %r0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %p1 = tt.addptr %s1, %r1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>, tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %l0 = tt.load %p0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %l1 = tt.load %p1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
    tt.return %l0, %l1 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
  }

  // The mask and the `other` constant of the two loads are duplicated as well,
  // and the constants sit outside the loop.
  // CHECK-LABEL: @merge_masked_loads_in_loop
  // CHECK: scf.for
  // CHECK: [[LOAD:%.*]] = tt.load
  // CHECK-NOT: tt.load
  // CHECK: [[CVT:%.*]] = ttg.convert_layout [[LOAD]]
  // CHECK-NOT: tt.load
  // CHECK: "use"([[LOAD]], [[CVT]])
  tt.func @merge_masked_loads_in_loop(%ptr: !tt.ptr<i64>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %other0 = arith.constant dense<0> : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %other1 = arith.constant dense<0> : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %r0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %r1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %n0 = tt.splat %n : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %n1 = tt.splat %n : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %m0 = arith.cmpi slt, %r0, %n0 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %m1 = arith.cmpi slt, %r1, %n1 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %s0 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %s1 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %p0 = tt.addptr %s0, %r0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %p1 = tt.addptr %s1, %r1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>, tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %l0 = tt.load %p0, %m0, %other0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
      %l1 = tt.load %p1, %m1, %other1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
      "use"(%l0, %l1) : (tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>) -> ()
    }
    tt.return
  }

  // A store between the two loads may change what the second one reads.
  // CHECK-LABEL: @keep_loads_across_store
  // CHECK: [[LOAD0:%.*]] = tt.load
  // CHECK: tt.store
  // CHECK: [[LOAD1:%.*]] = tt.load
  // CHECK: [[CVT:%.*]] = ttg.convert_layout [[LOAD1]]
  // CHECK: tt.return [[LOAD0]], [[CVT]]
  tt.func @keep_loads_across_store(%ptr: !tt.ptr<i64>) -> (tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>) {
    %s0 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %s1 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %l0 = tt.load %s0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    tt.store %s0, %l0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %l1 = tt.load %s1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 1, parent = #blocked1}>>
    tt.return %l0, %l1 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked1}>>
  }

  // The same pointers in a layout that is not equivalent stay two loads.
  // CHECK-LABEL: @keep_loads_in_different_layouts
  // CHECK: tt.load
  // CHECK: tt.load
  // CHECK-NOT: ttg.convert_layout
  tt.func @keep_loads_in_different_layouts(%ptr: !tt.ptr<i64>) -> (tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>) {
    %s0 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %s1 = tt.splat %ptr : !tt.ptr<i64> -> tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %l0 = tt.load %s0 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked2}>>
    %l1 = tt.load %s1 : tensor<32x!tt.ptr<i64>, #ttg.slice<{dim = 0, parent = #blocked1}>>
    tt.return %l0, %l1 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked2}>>, tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked1}>>
  }
}
