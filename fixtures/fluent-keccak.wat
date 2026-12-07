(module
  (import "fluentbase_v1preview" "_input_size" (func $size (result i32)))
  (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_keccak256" (func $hash (param i32 i32 i32)))
  (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
  (import "fluentbase_v1preview" "_exit" (func $exit (param i32)))
  (memory 1)
  (func (export "main")
    i32.const 0 i32.const 0 call $size call $read
    i32.const 0 call $size i32.const 0 call $hash
    i32.const 0 i32.const 32 call $write
    i32.const 0 call $exit))
