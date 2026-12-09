(module
  (import "fluentbase_v1preview" "_state" (func $state (result i32)))
  (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
  (memory 1)
  (func (export "main")
    call $state i32.const 2 i32.ne if unreachable end
    i32.const 0 i32.const 0 i32.const 4 call $read
    i32.const 0 i32.const 0 i32.load i32.const 2 i32.mul i32.store
    i32.const 0 i32.const 4 call $write))
