(module
  (func (export "main") (param i32 i32 i32) (result i32)
    local.get 0 local.get 1 i32.rotl
    local.get 0 local.get 1 i32.shr_s i32.xor
    local.get 0 i32.popcnt i32.add
    local.get 1 i32.clz i32.xor
    local.get 0 i32.ctz i32.add
    local.get 1 i32.extend8_s i32.xor
    local.get 0 local.get 1 i32.lt_s i32.add
    local.get 1 i32.extend16_s
    local.get 2 select))
