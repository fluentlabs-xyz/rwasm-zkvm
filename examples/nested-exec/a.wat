(module
  (import "fluentbase_v1preview" "_state" (func $state (result i32)))
  (import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
  (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_read_output" (func $read_output (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
  (memory 1)
  (func (export "main")
    call $state i32.const 0 i32.ne if unreachable end
    ;; Input: B hash || C hash || little-endian u32.
    i32.const 0 i32.const 0 i32.const 68 call $read
    i32.const 128 i64.const 100000 i64.store
    i32.const 0 i32.const 32 i32.const 36 i32.const 128 i32.const 1 call $exec
    if unreachable end
    i32.const 96 i32.const 0 i32.const 4 call $read_output
    i32.const 96 i32.const 96 i32.load i32.const 1 i32.add i32.store
    i32.const 96 i32.const 4 call $write))
