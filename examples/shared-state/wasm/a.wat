(module {{IMPORTS}}
(func (export "main")
  call $state i32.const 0 i32.ne if unreachable end
  i32.const 0 i32.const 0 i32.const 64 call $read
  i32.const 1 call $store
  ;; B receives C's code hash. Raw module exec inherits this account's storage context.
  i32.const 0 i32.const 32 i32.const 32 i32.const 0 i32.const 1 call $exec
  if unreachable end
  call $load i32.const 4 i32.ne if unreachable end
  i32.const 448 i32.const 4 call $output {{ROOT_EXIT}}))
