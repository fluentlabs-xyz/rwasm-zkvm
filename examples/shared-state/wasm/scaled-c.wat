(module {{IMPORTS}} {{COMMON}}
(func (export "main") (local $c i32) (local $i i32)
  call $state i32.const 2 i32.ne if unreachable end
  i32.const 0 i32.const 0 i32.const 12 call $read
  i32.const 8 i32.load i32.const -2048144789 i32.xor
  i32.const 0 i32.load call $mix local.set $c
  block $done loop $next
    local.get $i i32.const 4 i32.load i32.ge_u br_if $done
    local.get $i call $key call $load
    i32.const 8 i32.load local.get $i i32.xor i32.ne if unreachable end
    local.get $c local.get $i i32.xor call $store
    local.get $i i32.const 1 i32.add local.set $i br $next
  end end
  i32.const 96 local.get $c i32.store
  i32.const 96 i32.const 4 call $output
  i32.const -1 call $exit))
