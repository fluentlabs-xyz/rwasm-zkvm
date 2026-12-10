(module {{IMPORTS}} {{COMMON}}
(func (export "main") (local $b i32) (local $c i32) (local $d i32) (local $i i32)
  call $state i32.const 1 i32.ne if unreachable end
  i32.const 0 i32.const 0 i32.const 44 call $read
  i32.const 40 i32.load i32.const -1640531527 i32.xor
  i32.const 32 i32.load call $mix local.set $b
  block $done loop $next
    local.get $i i32.const 36 i32.load i32.ge_u br_if $done
    local.get $i call $key call $load
    i32.const 40 i32.load local.get $i i32.xor i32.ne if unreachable end
    local.get $b local.get $i i32.xor call $store
    local.get $i i32.const 1 i32.add local.set $i br $next
  end end
  i32.const 64 i32.const 32 i32.load i32.store
  i32.const 68 i32.const 36 i32.load i32.store
  i32.const 72 local.get $b i32.store
  i32.const 0 i32.const 64 i32.const 12 i32.const 0 i32.const 2 call $exec
  i32.const -1 i32.ne if unreachable end
  i32.const 96 i32.const 0 i32.const 4 call $read_output
  i32.const 96 i32.load local.set $c
  local.get $b local.get $c i32.xor local.set $d
  i32.const 0 local.set $i
  block $checked loop $check
    local.get $i i32.const 36 i32.load i32.ge_u br_if $checked
    ;; Every C write must have rolled back to B's value.
    local.get $i call $key call $load
    local.get $b local.get $i i32.xor i32.ne if unreachable end
    local.get $d local.get $i i32.xor call $store
    local.get $i i32.const 1 i32.add local.set $i br $check
  end end
  i32.const 80 local.get $b i32.store
  i32.const 84 local.get $c i32.store
  i32.const 88 local.get $d i32.store
  i32.const 80 i32.const 12 call $output))
