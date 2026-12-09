(module {{IMPORTS}}
(func (export "main")
  call $state i32.const 1 i32.ne if unreachable end
  i32.const 0 i32.const 0 i32.const 32 call $read
  call $load i32.const 1 i32.ne if unreachable end
  i32.const 2 call $store
  i32.const 0 i32.const 0 i32.const 0 i32.const 0 i32.const 2 call $exec
  i32.const -1 i32.ne if unreachable end
  ;; C's reverted execution can return bytes, but its storage write must be rolled back.
  i32.const 448 i32.const 0 i32.const 4 call $read_output
  i32.const 448 i32.load i32.const 3 i32.ne if unreachable end
  call $load i32.const 2 i32.ne if unreachable end
  i32.const 4 call $store))
