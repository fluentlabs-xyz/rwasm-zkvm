(module {{IMPORTS}}
(func (export "main")
  call $state i32.const 2 i32.ne if unreachable end
  call $load i32.const 2 i32.ne if unreachable end
  i32.const 3 call $store
  i32.const 416 i32.const 4 call $output
  i32.const -1 call $exit))
