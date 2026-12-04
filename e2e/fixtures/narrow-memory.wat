(module
  (memory 1)
  (func (export "main") (param i32 i32) (result i32)
    local.get 0 local.get 1 i32.store16
    local.get 0 i32.load16_s))
