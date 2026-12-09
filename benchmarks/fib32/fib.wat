;; Both rWasm and powdr compile this exact module. The recurrence uses i32 only.
;; rWasm calls main(n), publishing its result. The powdr adapter calls bench(),
;; with n and the claimed result in the authenticated BENCH_INPUT frame.
(module
  (memory 1)
  (global (export "BENCH_INPUT") i32 (i32.const 4096))
  (func $fib (export "main") (param $n i32) (result i32)
    (local $a i32) (local $b i32) (local $next i32)
    i32.const 1 local.set $b
    block $done
      loop $loop
        local.get $n i32.eqz br_if $done
        local.get $a local.get $b i32.add local.set $next
        local.get $b local.set $a
        local.get $next local.set $b
        local.get $n i32.const 1 i32.sub local.set $n
        br $loop
      end
    end
    local.get $a)
  (func (export "bench") (result i32)
    i32.const 4104 i32.load call $fib
    i32.const 4108 i32.load i32.ne
    if unreachable end
    i32.const 0))
