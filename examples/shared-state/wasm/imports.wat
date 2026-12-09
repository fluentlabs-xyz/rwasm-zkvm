(import "fluentbase_v1preview" "_state" (func $state (result i32)))
(import "fluentbase_v1preview" "_exec" (func $exec (param i32 i32 i32 i32 i32) (result i32)))
(import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
(import "fluentbase_v1preview" "_read_output" (func $read_output (param i32 i32 i32)))
(import "fluentbase_v1preview" "_write" (func $output (param i32 i32)))
(import "fluentbase_v1preview" "_exit" (func $exit (param i32)))
(memory 1)
(data (i32.const 256) "{{READ_ID}}")
(data (i32.const 288) "{{WRITE_ID}}")
(func $load (result i32)
  i32.const 256 i32.const 384 i32.const 32 i32.const 0 i32.const {{STATE_MAIN}} call $exec
  if unreachable end
  i32.const 448 i32.const 0 i32.const 32 call $read_output
  i32.const 448 i32.load)
(func $store (param $value i32)
  i32.const 416 local.get $value i32.store
  i32.const 288 i32.const 384 i32.const 64 i32.const 0 i32.const {{STATE_MAIN}} call $exec
  if unreachable end)
