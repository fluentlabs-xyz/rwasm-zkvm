(module
  (memory 1)
  (data (i32.const 0) "\01\23\45\67\89\ab\cd\ef")
  (func (export "main") (param i32 i32) (result i32)
    local.get 0 local.get 1 i32.store
    local.get 0 i32.load))
