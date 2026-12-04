(module
  (func (export "main") (param i32 i32) (result i32) (local i32)
    local.get 0
    local.get 1
    i32.mul
    local.tee 2
    i32.const 7
    i32.sub
    local.get 2
    i32.xor))
