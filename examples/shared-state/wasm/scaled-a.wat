(module {{IMPORTS}} {{COMMON}}
(func (export "main") (local $a i32) (local $d i32) (local $i i32)
  call $state i32.const 0 i32.ne if unreachable end
  i32.const 0 i32.const 0 i32.const 72 call $read
  i32.const 305419896 i32.const 64 i32.load call $mix local.set $a
  block $done loop $next
    local.get $i i32.const 68 i32.load i32.ge_u br_if $done
    local.get $i call $key
    local.get $a local.get $i i32.xor call $store
    local.get $i i32.const 1 i32.add local.set $i br $next
  end end
  i32.const 72 local.get $a i32.store
  ;; B receives C's hash, rounds, slots, and A's computed seed.
  i32.const 0 i32.const 32 i32.const 44 i32.const 0 i32.const 1 call $exec
  if unreachable end
  i32.const 80 i32.const 0 i32.const 12 call $read_output
  i32.const 88 i32.load local.set $d
  i32.const 0 local.set $i
  block $checked loop $check
    local.get $i i32.const 68 i32.load i32.ge_u br_if $checked
    local.get $i call $key call $load
    local.get $d local.get $i i32.xor i32.ne if unreachable end
    local.get $i i32.const 1 i32.add local.set $i br $check
  end end
  i32.const 96 local.get $a i32.store
  i32.const 100 i32.const 80 i32.load i32.store
  i32.const 104 i32.const 84 i32.load i32.store
  i32.const 108 local.get $d i32.store
  i32.const 112 i32.const 68 i32.load i32.store
  i32.const 116 i32.const 64 i32.load i32.store
  i32.const 96 i32.const 24 call $output {{ROOT_EXIT}}))
