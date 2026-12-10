(func $mix (param $x i32) (param $rounds i32) (result i32)
  (local $i i32)
  block $done loop $next
    local.get $i local.get $rounds i32.ge_u br_if $done
    local.get $x i32.const 1664525 i32.mul i32.const 1013904223 i32.add
    local.get $x i32.const 7 i32.rotl i32.xor local.set $x
    local.get $i i32.const 1 i32.add local.set $i
    br $next
  end end
  local.get $x)
(func $key (param $i i32) i32.const 384 local.get $i i32.store)
