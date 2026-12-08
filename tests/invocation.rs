//! The lowered program is a function of the module, its entrypoint and the resource policy.
//! Inputs, the fuel limit and the Fluentbase frame live in committed initial memory, so every
//! invocation of a module proves the same program commitment.
use anyhow::Result;
use rwasm_openvm::{CpuProver, FluentContext, FluentProver, ResourceLimits, RwasmProgram};

const STRAIGHT_LINE: &str = r#"(module (func (export "main") (param i32 i32) (result i32)
    local.get 0 local.get 1 i32.add))"#;
const LOOP: &str = r#"(module (func (export "main") (param i32 i32) (result i32) (local i32)
    (loop $l
      local.get 2 local.get 1 i32.add local.set 2
      local.get 0 i32.const 1 i32.sub local.tee 0 br_if $l)
    local.get 2))"#;

#[test]
fn every_invocation_proves_the_same_program_commitment() -> Result<()> {
    let mut prover = CpuProver::new()?;
    let mut commitments = Vec::new();
    for source in [STRAIGHT_LINE, LOOP] {
        let program = RwasmProgram::compile(&wat::parse_str(source)?, "main")?;
        let commitment = prover.program_commitment(&program)?;
        // Different inputs and fuel limits, including a limit that runs out of fuel.
        let mut outcomes = Vec::new();
        for (inputs, fuel) in [
            ([17, 25], 1000),
            ([18, 25], 1000),
            ([17, 25], 1001),
            ([3, 0xffff_ffff], u64::MAX),
            ([5, 7], 2),
        ] {
            let (receipt, _) = prover.prove(&program, &inputs, fuel)?;
            let outcome = prover.verify(&program, &inputs, fuel, &receipt)?;
            assert_eq!(outcome, program.execute_reference(&inputs, fuel)?);
            assert_eq!(
                receipt.program_commitment()?,
                commitment,
                "{source}: inputs={inputs:?} fuel={fuel} proved a different program"
            );
            outcomes.push(outcome);
        }
        // The invocations are really different executions of that one program.
        assert_ne!(outcomes[0].result, outcomes[1].result);
        assert_ne!(outcomes[0].fuel_remaining, outcomes[2].fuel_remaining);
        assert!(outcomes[4].trap.is_some());
        commitments.push(commitment);
    }
    assert_ne!(commitments[0], commitments[1]);

    // The resource policy is part of the code identity, and its budgets are program constants.
    let wasm = wat::parse_str(LOOP)?;
    let smaller = RwasmProgram::compile_with_limits(
        &wasm,
        "main",
        ResourceLimits {
            max_execution_steps: 4096,
            ..Default::default()
        },
    )?;
    assert_ne!(prover.program_commitment(&smaller)?, commitments[1]);
    Ok(())
}

#[test]
fn fluentbase_frames_share_one_program_commitment() -> Result<()> {
    // Reads the frame state, both buffer lengths and the input, then writes the input back.
    let wasm = wat::parse_str(
        r#"(module
          (import "fluentbase_v1preview" "_state" (func $state (result i32)))
          (import "fluentbase_v1preview" "_input_size" (func $input_size (result i32)))
          (import "fluentbase_v1preview" "_output_size" (func $output_size (result i32)))
          (import "fluentbase_v1preview" "_read" (func $read (param i32 i32 i32)))
          (import "fluentbase_v1preview" "_write" (func $write (param i32 i32)))
          (memory 1)
          (func (export "main") (result i32)
            (call $read (i32.const 16) (i32.const 0) (call $input_size))
            (call $write (i32.const 16) (call $input_size))
            (i32.add (i32.mul (call $state) (i32.const 1000))
                     (i32.add (call $input_size) (call $output_size)))))"#,
    )?;
    let frames = [
        FluentContext {
            input: b"abc".to_vec(),
            return_data: Vec::new(),
            state: 0,
            max_output_bytes: 64,
        },
        FluentContext {
            input: b"a considerably longer input buffer".to_vec(),
            return_data: vec![9; 11],
            state: 3,
            max_output_bytes: 4096,
        },
    ];
    let mut prover = FluentProver::new()?;
    let mut commitments = Vec::new();
    let mut outcomes = Vec::new();
    for frame in frames {
        let program = RwasmProgram::compile_fluent(&wasm, "main", frame.clone())?;
        let commitment = prover.program_commitment(&program)?;
        let (receipt, _) = prover.prove(&program, &[], 1_000_000)?;
        let outcome = prover.verify(&program, &[], 1_000_000, &receipt)?;
        assert_eq!(outcome, program.execute_fluent_reference(&[], 1_000_000)?);
        assert_eq!(outcome.output, frame.input);
        assert_eq!(
            outcome.execution.result,
            frame.state * 1000 + frame.input.len() as u32 + frame.return_data.len() as u32
        );
        assert_eq!(receipt.program_commitment()?, commitment);
        commitments.push(commitment);
        outcomes.push(outcome);
    }
    assert_eq!(commitments[0], commitments[1]);
    assert_ne!(outcomes[0], outcomes[1]);
    Ok(())
}
