use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use rwasm::{
    always_failing_syscall_handler, CompilationConfig, ImportLinker, Opcode, RwasmModule, StoreTr,
    StrategyDefinition, Value,
};
use sha2::{Digest, Sha256};
use wasmparser::{DataKind, ExternalKind, Operator, Parser, Payload, ValType};

pub(crate) use crate::limits::MEMORY_PAGE_BYTES;
use crate::{layout::MemoryLayout, CompilerOptions, ExecutionOutcome, ResourceLimits};

pub const MAX_STACK_SLOTS: usize = 256;
pub const MAX_INPUTS: usize = 16;
pub const RUNTIME_REVISION: &str = "70629413bb4c155945d1010194a24e42c78db7c4";

/// A validated, canonical compiler artifact. Raw decoded rWasm is deliberately not accepted.
#[derive(Clone)]
pub struct RwasmProgram {
    pub(crate) module: RwasmModule,
    pub(crate) options: CompilerOptions,
    pub(crate) can_write_output: bool,
    pub(crate) wasm: Vec<u8>,
    pub(crate) entrypoint: String,
    pub(crate) input_count: usize,
    pub(crate) code_hash: [u8; 32],
    pub(crate) memory: Option<Vec<u8>>,
    pub(crate) general: bool,
    pub(crate) limits: ResourceLimits,
    pub(crate) layout: MemoryLayout,
    pub(crate) fluent: Option<crate::FluentContext>,
    pub(crate) exec: Option<Vec<crate::exec::Call>>,
    pub(crate) continuations: bool,
    pub(crate) result_count: usize,
    pub(crate) system_runtime: bool,
    pub(crate) admitted: bool,
    pub(crate) native_crypto_imports: bool,
}

pub(crate) fn compilation_config(entrypoint: &str, limits: ResourceLimits) -> CompilationConfig {
    // The canonical configuration for untrusted code: bulk memory/table operations charge fuel
    // for their length, and locals for their count. The strategy-compatible configuration
    // leaves both unmetered, so a constant charge could cover an arbitrarily long copy and
    // fuel would not bound the proved work.
    CompilationConfig::default()
        .with_entrypoint_name(entrypoint.into())
        .with_consume_fuel(true)
        .with_max_code_len(limits.max_compiled_instructions)
        .with_max_allowed_memory_pages(limits.max_memory_pages)
}

impl RwasmProgram {
    /// Lower an already admitted chain module, authenticated by its canonical bytecode hash.
    ///
    /// The caller must establish chain admission independently. Hash/encoding checks do not
    /// validate arbitrary handwritten rWasm. This uses the contract ABI (no Wasm arguments or
    /// results), preserves the existing initializer and fuel instructions, and enables conditional
    /// `_exec` responses. A composition verifier must authenticate those external responses.
    pub fn from_admitted_rwasm(
        raw: &[u8],
        expected_hash: [u8; 32],
        context: crate::FluentContext,
        limits: ResourceLimits,
        calls: Vec<crate::FrameCall>,
    ) -> Result<Self> {
        limits.validate()?;
        context.validate()?;
        ensure!(
            raw.len() <= fluentbase_types::RWASM_MAX_CODE_SIZE,
            "admitted bytecode exceeds chain limit"
        );
        ensure!(
            crate::syscall::keccak256(raw) == expected_hash,
            "admitted bytecode hash mismatch"
        );
        let (inner, used): (rwasm::RwasmModuleInner, usize) =
            fluentbase_types::bincode::decode_from_slice(
                raw,
                fluentbase_types::bincode::config::legacy().with_limit::<{ 192 * 1024 * 1024 }>(),
            )
            .context("admitted bytecode encoding")?;
        ensure!(used == raw.len(), "trailing admitted bytecode");
        let module: RwasmModule = inner.into();
        ensure!(
            module.code_section.len() <= limits.max_compiled_instructions as usize,
            "admitted code exceeds instruction limit"
        );
        ensure!(
            (module.source_pc as usize) < module.code_section.len(),
            "invalid admitted entrypoint"
        );
        for (pc, opcode) in module.code_section.iter().enumerate() {
            ensure!(
                supported(*opcode)
                    || matches!(opcode, Opcode::Call(id) | Opcode::ReturnCall(id) if crate::syscall::import_linker_for_profile(true, true).resolve_by_func_idx(*id).is_some()),
                "unsupported admitted opcode at {pc}: {opcode:?}"
            );
            ensure!(
                !matches!(
                    opcode,
                    Opcode::Trap(
                        rwasm::TrapCode::InterruptionCalled | rwasm::TrapCode::ExecutionHalted
                    )
                ),
                "raw host trap in admitted bytecode"
            );
        }
        let options = CompilerOptions::default();
        let mut hash = Sha256::new();
        hash.update(b"rwasm-openvm/admitted-contract/v3\0");
        hash.update(expected_hash);
        hash.update(options.identity());
        hash.update(limits.statement_bytes());
        hash.update(RUNTIME_REVISION.as_bytes());
        hash.update(crate::syscall::FLUENTBASE_REVISION.as_bytes());
        let mut layout = MemoryLayout::new(&module, limits)?;
        layout.add_fluent()?;
        layout.add_exec()?;
        Ok(Self {
            module,
            options,
            can_write_output: true,
            wasm: Vec::new(),
            entrypoint: "main".into(),
            input_count: 0,
            code_hash: hash.finalize().into(),
            memory: None,
            general: true,
            limits,
            layout,
            fluent: Some(context),
            exec: Some(calls),
            continuations: false,
            result_count: 0,
            system_runtime: false,
            admitted: true,
            native_crypto_imports: false,
        })
    }

    /// Rebuilds the selected self-metered system runtime from its authenticated Wasm hint.
    /// Address routing and runtime admission belong to the STF, independently of this compiler.
    pub(crate) fn from_system_runtime(
        module: &RwasmModule,
        expected_hash: [u8; 32],
        context: crate::FluentContext,
        limits: ResourceLimits,
    ) -> Result<Self> {
        ensure!(
            crate::syscall::keccak256(&module.serialize()) == expected_hash,
            "system runtime hash mismatch"
        );
        let config = CompilationConfig::default()
            .with_allow_malformed_entrypoint_func_type(true)
            .with_consume_fuel(false)
            .with_builtins_consume_fuel(false)
            .with_consume_fuel_for_bulk_ops(false)
            .with_consume_fuel_for_params_and_locals(false)
            .with_max_allowed_memory_pages(limits.max_memory_pages)
            .with_state_router(rwasm::StateRouterConfig {
                states: Box::new([
                    ("deploy".into(), fluentbase_types::STATE_DEPLOY),
                    ("main".into(), fluentbase_types::STATE_MAIN),
                ]),
                opcode: Some(Opcode::Call(fluentbase_types::SysFuncIdx::STATE as u32)),
            })
            .with_import_linker(fluentbase_types::import_linker_v1_preview());
        let (compiled, _) = RwasmModule::compile(config, &module.hint_section)?;
        let raw = compiled.serialize();
        let hash = crate::syscall::keccak256(&raw);
        let mut program = Self::from_admitted_rwasm(&raw, hash, context, limits, vec![])?;
        let mut identity = Sha256::new();
        identity.update(b"rwasm-openvm/self-metered-system/v3\0");
        identity.update(expected_hash);
        identity.update(program.code_hash);
        program.code_hash = identity.finalize().into();
        program.input_count = 2;
        program.result_count = 1;
        program.system_runtime = true;
        Ok(program)
    }

    /// Lower this validated invocation to an OpenVM executable, without running the guest.
    ///
    /// This supports SDK execution and recursive compression of standalone rWasm programs.
    /// Use an RV32I/M/IO circuit with 32 public bytes for pure programs, or 64 for the SDK
    /// ABI. Verification must rebuild this executable from the approved Wasm, compilation
    /// policy and expected invocation; a prover-supplied executable is not a code identity.
    pub fn executable(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<openvm_instructions::exe::VmExe<openvm_stark_sdk::p3_baby_bear::BabyBear>> {
        Ok(crate::lower::lower(self, inputs, fuel_limit)?.exe)
    }

    /// Build a Fluent ABI executable using OpenVM's constrained Keccak extension.
    /// The caller must enable that extension in its SDK configuration, and the verifier
    /// must reconstruct with this same method and expected invocation. The instruction
    /// commitment binds this lowering choice. The ordinary executable method is unchanged.
    pub fn executable_with_native_keccak(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<openvm_instructions::exe::VmExe<openvm_stark_sdk::p3_baby_bear::BabyBear>> {
        ensure!(
            self.fluent.is_some(),
            "native Keccak requires the Fluent ABI"
        );
        ensure!(inputs.len() == self.input_count, "input count mismatch");
        Ok(crate::lower::general::lower_with_native_keccak(self, inputs, fuel_limit)?.exe)
    }

    /// Build a Fluent ABI executable with constrained Keccak and coordinate-field multiplication.
    /// Programs compiled with `compile_fluent_with_native_crypto` additionally use the explicit
    /// p/n modular ABI and native secp256k1 point operations. That profile requires coordinate
    /// modulus index 0, scalar modulus index 1 and the secp256k1 ECC circuit. Ordinary programs
    /// retain the previous multiplication-only behavior, including general modulus fallback.
    /// Verification must reconstruct the same executable from the approved invocation.
    pub fn executable_with_native_crypto(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<openvm_instructions::exe::VmExe<openvm_stark_sdk::p3_baby_bear::BabyBear>> {
        ensure!(
            self.fluent.is_some(),
            "native crypto requires the Fluent ABI"
        );
        ensure!(inputs.len() == self.input_count, "input count mismatch");
        Ok(crate::lower::general::lower_with_native_crypto(self, inputs, fuel_limit)?.exe)
    }

    /// Metered SDK ABI profile with a committed fresh-frame context. This is not
    /// the unmetered system-runtime profile or a state-transition proof.
    pub fn compile_fluent(
        wasm: &[u8],
        entrypoint: &str,
        context: crate::FluentContext,
    ) -> Result<Self> {
        Self::compile_fluent_with_limits(wasm, entrypoint, context, ResourceLimits::default())
    }

    pub fn compile_fluent_with_limits(
        wasm: &[u8],
        entrypoint: &str,
        context: crate::FluentContext,
        limits: ResourceLimits,
    ) -> Result<Self> {
        Self::compile_fluent_with_options(
            wasm,
            entrypoint,
            context,
            limits,
            CompilerOptions::default(),
        )
    }

    pub fn compile_fluent_with_options(
        wasm: &[u8],
        entrypoint: &str,
        context: crate::FluentContext,
        limits: ResourceLimits,
        options: CompilerOptions,
    ) -> Result<Self> {
        context.validate()?;
        Self::compile_inner(
            wasm,
            entrypoint,
            limits,
            Some(context),
            options,
            None,
            false,
            false,
        )
    }

    /// Compile the explicit proof-target modular ABI in addition to the chain ABI.
    /// Execution must use executable_with_native_crypto; ordinary constructors reject it.
    pub fn compile_fluent_with_native_crypto(
        wasm: &[u8],
        entrypoint: &str,
        context: crate::FluentContext,
        limits: ResourceLimits,
        options: CompilerOptions,
    ) -> Result<Self> {
        context.validate()?;
        Self::compile_inner(
            wasm,
            entrypoint,
            limits,
            Some(context),
            options,
            None,
            false,
            true,
        )
    }

    pub(crate) fn config(&self) -> CompilationConfig {
        Self::config_for(
            &self.entrypoint,
            self.limits,
            self.fluent.is_some(),
            self.options,
            self.exec.is_some(),
            self.continuations,
            self.native_crypto_imports,
        )
    }

    fn config_for(
        entrypoint: &str,
        limits: ResourceLimits,
        fluent: bool,
        options: CompilerOptions,
        exec: bool,
        continuations: bool,
        native_crypto_imports: bool,
    ) -> CompilationConfig {
        if !fluent {
            return compilation_config(entrypoint, limits).with_consume_fuel(options.fuel_metering);
        }
        CompilationConfig::default()
            .with_entrypoint_name(entrypoint.into())
            .with_import_linker(crate::syscall::import_linker_with_crypto(
                exec,
                continuations,
                native_crypto_imports,
            ))
            .with_consume_fuel(options.fuel_metering)
            .with_builtins_consume_fuel(options.fuel_metering)
            .with_max_code_len(limits.max_compiled_instructions)
            .with_max_allowed_memory_pages(limits.max_memory_pages)
    }

    /// Validated pure rWasm with an i32 invocation ABI and a bounded fresh store.
    pub fn compile(wasm: &[u8], entrypoint: &str) -> Result<Self> {
        Self::compile_with_limits(wasm, entrypoint, ResourceLimits::default())
    }

    pub fn compile_with_limits(
        wasm: &[u8],
        entrypoint: &str,
        limits: ResourceLimits,
    ) -> Result<Self> {
        Self::compile_with_options(wasm, entrypoint, limits, CompilerOptions::default())
    }

    pub fn compile_with_options(
        wasm: &[u8],
        entrypoint: &str,
        limits: ResourceLimits,
        options: CompilerOptions,
    ) -> Result<Self> {
        Self::compile_inner(wasm, entrypoint, limits, None, options, None, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_inner(
        wasm: &[u8],
        entrypoint: &str,
        limits: ResourceLimits,
        fluent: Option<crate::FluentContext>,
        options: CompilerOptions,
        exec: Option<Vec<crate::exec::Call>>,
        continuations: bool,
        native_crypto_imports: bool,
    ) -> Result<Self> {
        limits.validate()?;
        ensure!(
            wasm.len() <= limits.max_wasm_bytes as usize,
            "Wasm exceeds configured input limit of {} bytes",
            limits.max_wasm_bytes
        );
        let (module, constructor) = RwasmModule::compile(
            Self::config_for(
                entrypoint,
                limits,
                fluent.is_some(),
                options,
                exec.is_some(),
                continuations,
                native_crypto_imports,
            ),
            wasm,
        )
        .context("canonical rWasm compilation failed")?;
        ensure!(constructor.is_none(), "constructor inputs are unsupported");

        let mut general = fluent.is_some();
        let mut types = Vec::new();
        let mut function_types = Vec::new();
        let mut imported_functions = 0usize;
        let mut can_write_output = false;
        let mut entry_index = None;
        let mut memory = None;
        let mut initialization = rwasm::InstructionSet::new();
        initialization.op_stack_check(5);
        let mut data_offset = 0u32;
        for payload in Parser::new(0).parse_all(wasm) {
            match payload? {
                Payload::TypeSection(section) => {
                    for ty in section.into_iter_err_on_gc_types() {
                        types.push(ty?);
                    }
                }
                Payload::FunctionSection(section) => {
                    for ty in section {
                        function_types.push(ty?);
                    }
                }
                Payload::ExportSection(section) => {
                    for export in section {
                        let export = export?;
                        if export.name == entrypoint && export.kind == ExternalKind::Func {
                            entry_index = Some(export.index as usize);
                        }
                    }
                }
                Payload::ImportSection(section) => {
                    ensure!(
                        fluent.is_some() || section.count() == 0,
                        "imports are unsupported"
                    );
                    for import in section.into_imports() {
                        let import = import?;
                        let wasmparser::TypeRef::Func(ty) = import.ty else {
                            bail!("only allowlisted function imports are supported");
                        };
                        let linker = crate::syscall::import_linker_with_crypto(
                            exec.is_some(),
                            continuations,
                            native_crypto_imports,
                        );
                        ensure!(
                            linker
                                .resolve_by_import_name(&rwasm::ImportName::new(
                                    import.module,
                                    import.name
                                ))
                                .is_some(),
                            "unsupported Fluentbase import: {}::{}",
                            import.module,
                            import.name
                        );
                        use fluentbase_types::SysFuncIdx::{FORWARD_OUTPUT, WRITE_OUTPUT};
                        let entity = linker
                            .resolve_by_import_name(&rwasm::ImportName::new(
                                import.module,
                                import.name,
                            ))
                            .unwrap();
                        can_write_output |= entity.sys_func_idx == WRITE_OUTPUT as u32
                            || entity.sys_func_idx == FORWARD_OUTPUT as u32;
                        function_types.push(ty);
                        imported_functions += 1;
                    }
                }
                Payload::MemorySection(section) => {
                    ensure!(section.count() <= 1, "multiple memories are unsupported");
                    for ty in section {
                        let ty = ty?;
                        ensure!(
                            !ty.memory64 && !ty.shared && ty.page_size_log2.is_none(),
                            "only ordinary unshared memory32 is supported"
                        );
                        ensure!(
                            ty.initial <= u64::from(limits.max_memory_pages),
                            "initial memory exceeds configured {}-page limit",
                            limits.max_memory_pages
                        );
                        memory = Some(vec![0; ty.initial as usize * MEMORY_PAGE_BYTES]);
                        if ty.initial != 0 {
                            initialization.op_i32_const(ty.initial as u32);
                            initialization.op_memory_grow();
                            initialization.op_i32_const(u32::MAX);
                            initialization.op_i32_eq();
                            initialization.op_br_if_eqz(2);
                            initialization.op_trap(rwasm::TrapCode::MemoryOutOfBounds);
                        }
                    }
                }
                Payload::TableSection(section) => {
                    general |= section.count() != 0;
                }
                Payload::GlobalSection(section) => {
                    general |= section.count() != 0;
                }
                Payload::DataSection(section) => {
                    for (segment_index, data) in section.into_iter().enumerate() {
                        let data = data?;
                        let DataKind::Active {
                            memory_index,
                            offset_expr,
                        } = data.kind
                        else {
                            general = true;
                            continue;
                        };
                        ensure!(memory_index == 0, "multiple memories are unsupported");
                        let mut ops = offset_expr.get_operators_reader();
                        let Operator::I32Const { value } = ops.read()? else {
                            bail!("only constant active data offsets are supported");
                        };
                        ensure!(
                            matches!(ops.read()?, Operator::End) && ops.eof(),
                            "extended data offsets are unsupported"
                        );
                        let start = value as u32 as usize;
                        let bytes = memory.as_mut().context("data requires a declared memory")?;
                        let end = start
                            .checked_add(data.data.len())
                            .context("data offset overflow")?;
                        if end > bytes.len() {
                            // Instantiation traps. The general path runs the canonical
                            // initializer inside the proof and reports that trap.
                            general = true;
                            continue;
                        }
                        bytes[start..end].copy_from_slice(data.data);
                        initialization.op_i32_const(start as u32);
                        initialization.op_i32_const(data_offset);
                        initialization.op_i32_const(data.data.len() as u32);
                        initialization.op_memory_init(0);
                        initialization.op_data_drop(segment_index as u32 + 1);
                        data_offset += data.data.len() as u32;
                    }
                }
                Payload::ElementSection(section) => {
                    general |= section.count() != 0;
                }
                Payload::StartSection { .. } => bail!("start functions are unsupported"),
                _ => {}
            }
        }
        general |= function_types.len() != 1;
        let entry_index = entry_index.context("entrypoint export not found")?;
        ensure!(
            entry_index >= imported_functions,
            "an imported function cannot be the entrypoint"
        );
        let type_index = *function_types
            .get(entry_index)
            .context("invalid entrypoint index")? as usize;
        let signature = types.get(type_index).context("invalid entrypoint type")?;
        ensure!(
            signature.params().iter().all(|ty| *ty == ValType::I32),
            "only i32 inputs are supported"
        );
        ensure!(
            signature.params().len() <= MAX_INPUTS,
            "too many input parameters"
        );
        ensure!(
            signature.results() == [ValType::I32]
                || (fluent.is_some() && signature.results().is_empty()),
            "exactly one i32 result is required"
        );

        initialization.op_return();
        let prologue = &module.code_section[..module.source_pc as usize];
        general |= prologue != &initialization[..];

        // This also rejects operations in code that would be unreachable for a particular input.
        // A low fuel limit must never make an unsupported program appear supported.
        for (pc, opcode) in module.code_section.iter().enumerate() {
            if !general && pc < module.source_pc as usize {
                // The complete prologue was matched above, including growth-failure
                // checks and every segment source, destination, length and drop index.
                continue;
            }
            ensure!(
                supported(*opcode)
                    || (fluent.is_some()
                        && matches!(opcode, Opcode::Call(id) | Opcode::ReturnCall(id) if crate::syscall::import_linker_with_crypto(exec.is_some(),continuations,native_crypto_imports).resolve_by_func_idx(*id).is_some())),
                "unsupported rWasm opcode at pc {pc}: {opcode:?}"
            );
            ensure!(
                options.fuel_metering
                    || !matches!(opcode, Opcode::ConsumeFuel(_) | Opcode::ConsumeFuelStack),
                "fuel-dependent imports require fuel metering"
            );
            if !options.fuel_metering && fluent.is_some() {
                if let Opcode::Call(id) | Opcode::ReturnCall(id) = *opcode {
                    use fluentbase_types::SysFuncIdx;
                    ensure!(
                        id != SysFuncIdx::FUEL as u32 && id != SysFuncIdx::CHARGE_FUEL as u32,
                        "fuel-dependent imports require fuel metering"
                    );
                }
            }
            general |= crate::lower::general::requires(*opcode)
                || (matches!(opcode, Opcode::ReturnCallInternal(_))
                    && pc != module.source_pc as usize);
            ensure!(
                !matches!(
                    opcode,
                    Opcode::Trap(
                        rwasm::TrapCode::InterruptionCalled | rwasm::TrapCode::ExecutionHalted
                    )
                ),
                "host interruption and halt statuses are unsupported"
            );
        }
        let mut hash = Sha256::new();
        hash.update(b"rwasm-openvm/code/v4\0");
        hash.update(options.identity());
        if native_crypto_imports {
            hash.update(b"rwasm_openvm_crypto_v1\0");
        }
        if fluent.is_some() {
            hash.update(crate::syscall::ABI);
            if exec.is_some() {
                hash.update(b"stateless-exec/v1\0");
            }
            hash.update(crate::syscall::FLUENTBASE_REVISION.as_bytes());
        }
        hash.update(limits.statement_bytes());
        hash.update(RUNTIME_REVISION.as_bytes());
        hash.update((entrypoint.len() as u64).to_le_bytes());
        hash.update(entrypoint.as_bytes());
        hash.update(module.serialize());
        let mut layout = MemoryLayout::new(&module, limits)?;
        if fluent.is_some() {
            layout.add_fluent()?;
            if exec.is_some() {
                layout.add_exec()?;
            }
        }
        Ok(Self {
            can_write_output,
            options,
            limits,
            layout,
            input_count: signature.params().len(),
            module,
            wasm: wasm.to_vec(),
            entrypoint: entrypoint.into(),
            code_hash: hash.finalize().into(),
            result_count: signature.results().len(),
            system_runtime: false,
            admitted: false,
            native_crypto_imports,
            fluent,
            exec,
            continuations,
            memory,
            general,
        })
    }

    pub(crate) fn compile_stateless(
        wasm: &[u8],
        entrypoint: &str,
        context: crate::FluentContext,
        limits: ResourceLimits,
        calls: Vec<crate::exec::Call>,
        continuations: bool,
    ) -> Result<Self> {
        context.validate()?;
        Self::compile_inner(
            wasm,
            entrypoint,
            limits,
            Some(context),
            CompilerOptions::default(),
            Some(calls),
            continuations,
            false,
        )
    }

    pub fn options(&self) -> CompilerOptions {
        self.options
    }

    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }

    pub fn code_hash(&self) -> [u8; 32] {
        self.code_hash
    }

    /// Canonical artifact for external interpreter baselines. Its identity must be authenticated
    /// by those baselines; decoding these bytes alone does not validate their structure.
    pub fn canonical_module_bytes(&self) -> Vec<u8> {
        self.module.serialize()
    }

    pub fn input_count(&self) -> usize {
        self.input_count
    }

    pub fn initial_memory(&self) -> Option<&[u8]> {
        self.memory.as_deref()
    }

    pub fn opcodes(&self) -> &[Opcode] {
        &self.module.code_section
    }

    /// Independent canonical interpreter baseline; never used to generate or verify a proof.
    pub fn execute_reference(&self, inputs: &[u32], fuel_limit: u64) -> Result<ExecutionOutcome> {
        Ok(self.execute_reference_inner(inputs, fuel_limit, false)?.0)
    }

    /// Diagnostic snapshot from the independent canonical runtime, including post-trap bytes.
    pub fn execute_reference_with_memory(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
    ) -> Result<(ExecutionOutcome, Vec<u8>)> {
        self.execute_reference_inner(inputs, fuel_limit, true)
    }

    fn execute_reference_inner(
        &self,
        inputs: &[u32],
        fuel_limit: u64,
        snapshot: bool,
    ) -> Result<(ExecutionOutcome, Vec<u8>)> {
        ensure!(
            self.fluent.is_none(),
            "use execute_fluent_reference for Fluentbase programs"
        );
        ensure!(inputs.len() == self.input_count, "input count mismatch");
        let strategy = StrategyDefinition::new_as_rwasm(self.config(), &self.wasm)?;
        let Ok(mut executor) = strategy.create_executor(
            Arc::new(ImportLinker::default()),
            (),
            always_failing_syscall_handler,
            self.options.fuel_metering.then_some(fuel_limit),
            Some(self.limits.max_memory_pages),
        ) else {
            return self.reference_initialization_trap(fuel_limit, snapshot);
        };
        let params: Vec<_> = inputs.iter().map(|&x| Value::I32(x as i32)).collect();
        let mut result = [Value::I32(0)];
        let trap = executor
            .execute(&self.entrypoint, &params, &mut result)
            .err();
        let remaining = executor.remaining_fuel().unwrap_or(0);
        let outcome = ExecutionOutcome {
            result: if trap.is_none() {
                result[0].i32().context("expected i32")? as u32
            } else {
                0
            },
            trap: trap.map(|trap| trap as u8),
            fuel_consumed: if self.options.fuel_metering {
                fuel_limit - remaining
            } else {
                0
            },
            fuel_remaining: remaining,
            during_initialization: false,
        };
        let memory = if snapshot {
            let rwasm::StrategyExecutor::Rwasm { store, .. } = &executor;
            executor.memory_read_into_vec(0, store.memory_size_bytes())?
        } else {
            Vec::new()
        };
        Ok((outcome, memory))
    }
}

impl RwasmProgram {
    /// The canonical instance API rejects a module whose initializer traps and rolls the store
    /// back. Observe that trap, its fuel and the memory it left through the raw engine, so the
    /// outcome can be compared with the proved initializer.
    fn reference_initialization_trap(
        &self,
        fuel_limit: u64,
        snapshot: bool,
    ) -> Result<(ExecutionOutcome, Vec<u8>)> {
        let mut store = rwasm::RwasmStore::new(
            Arc::new(ImportLinker::default()),
            (),
            always_failing_syscall_handler,
            self.options.fuel_metering.then_some(fuel_limit),
            Some(self.limits.max_memory_pages),
        );
        let trap = rwasm::ExecutionEngine::new()
            .entrypoint(&mut store, &self.module)
            .err()
            .context("canonical instantiation failed without an initializer trap")?;
        let remaining = store.remaining_fuel().unwrap_or(0);
        let outcome = ExecutionOutcome {
            result: 0,
            trap: Some(trap as u8),
            fuel_consumed: if self.options.fuel_metering {
                fuel_limit - remaining
            } else {
                0
            },
            fuel_remaining: remaining,
            during_initialization: true,
        };
        let memory = if snapshot {
            store.memory_read_into_vec(0, store.memory_size_bytes())?
        } else {
            Vec::new()
        };
        Ok((outcome, memory))
    }
}

fn supported(opcode: Opcode) -> bool {
    crate::lower::general::supported(opcode)
        || crate::lower::integer::supported(opcode)
        || crate::lower::memory::supported(opcode)
        || matches!(
            opcode,
            Opcode::I32Const(_)
                | Opcode::LocalGet(_)
                | Opcode::LocalSet(_)
                | Opcode::LocalTee(_)
                | Opcode::Drop
                | Opcode::BulkConst(_)
                | Opcode::BulkDrop(_)
                | Opcode::StackCheck(_)
                | Opcode::SignatureCheck(_)
                | Opcode::ConsumeFuel(_)
                | Opcode::Return
                | Opcode::ReturnCallInternal(_)
                | Opcode::Unreachable
                | Opcode::Trap(_)
        )
}

#[cfg(test)]
mod opcode_inventory {
    use super::*;
    #[test]
    fn every_pinned_pure_opcode_is_supported_and_host_calls_are_rejected() {
        let opcodes = [
            Opcode::Unreachable,
            Opcode::Trap(rwasm::TrapCode::UnreachableCodeReached),
            Opcode::LocalGet(0),
            Opcode::LocalSet(0),
            Opcode::LocalTee(0),
            Opcode::Br(0i32.into()),
            Opcode::BrIfEqz(0i32.into()),
            Opcode::BrIfNez(0i32.into()),
            Opcode::BrTable(0),
            Opcode::ConsumeFuel(0),
            Opcode::ConsumeFuelStack,
            Opcode::Return,
            Opcode::ReturnCallInternal(0),
            Opcode::ReturnCall(0),
            Opcode::ReturnCallIndirect(0),
            Opcode::CallInternal(0),
            Opcode::Call(0),
            Opcode::CallIndirect(0),
            Opcode::SignatureCheck(0),
            Opcode::StackCheck(0),
            Opcode::RefFunc(0),
            Opcode::I32Const(0u32.into()),
            Opcode::Drop,
            Opcode::Select,
            Opcode::GlobalGet(0),
            Opcode::GlobalSet(0),
            Opcode::I32Load(0),
            Opcode::I32Load8S(0),
            Opcode::I32Load8U(0),
            Opcode::I32Load16S(0),
            Opcode::I32Load16U(0),
            Opcode::I32Store(0),
            Opcode::I32Store8(0),
            Opcode::I32Store16(0),
            Opcode::MemorySize,
            Opcode::MemoryGrow,
            Opcode::MemoryFill,
            Opcode::MemoryCopy,
            Opcode::MemoryInit(0),
            Opcode::DataDrop(0),
            Opcode::TableSize(0),
            Opcode::TableGrow(0),
            Opcode::TableFill(0),
            Opcode::TableGet(0),
            Opcode::TableSet(0),
            Opcode::TableCopy(0, 0),
            Opcode::TableInit(0),
            Opcode::ElemDrop(0),
            Opcode::I32Eqz,
            Opcode::I32Eq,
            Opcode::I32Ne,
            Opcode::I32LtS,
            Opcode::I32LtU,
            Opcode::I32GtS,
            Opcode::I32GtU,
            Opcode::I32LeS,
            Opcode::I32LeU,
            Opcode::I32GeS,
            Opcode::I32GeU,
            Opcode::I32Clz,
            Opcode::I32Ctz,
            Opcode::I32Popcnt,
            Opcode::I32Add,
            Opcode::I32Sub,
            Opcode::I32Mul,
            Opcode::I32DivS,
            Opcode::I32DivU,
            Opcode::I32RemS,
            Opcode::I32RemU,
            Opcode::I32And,
            Opcode::I32Or,
            Opcode::I32Xor,
            Opcode::I32Shl,
            Opcode::I32ShrS,
            Opcode::I32ShrU,
            Opcode::I32Rotl,
            Opcode::I32Rotr,
            Opcode::I32WrapI64,
            Opcode::I32Extend8S,
            Opcode::I32Extend16S,
            Opcode::I32Mul64,
            Opcode::I32Add64,
            Opcode::BulkConst(0),
            Opcode::BulkDrop(0),
            Opcode::I32And64,
            Opcode::I32Or64,
            Opcode::I32Xor64,
            Opcode::I32Sub64,
            Opcode::I64Const32S(0u32.into()),
            Opcode::I64Const32U(0u32.into()),
            Opcode::I64Add128,
            Opcode::I64Sub128,
            Opcode::I64MulWideS,
            Opcode::I64MulWideU,
        ];
        assert_eq!(opcodes.len(), 94);
        for (code, opcode) in opcodes.into_iter().enumerate() {
            assert_eq!(opcode.code(), code as u32);
            assert_eq!(
                supported(opcode),
                !matches!(opcode, Opcode::Call(_) | Opcode::ReturnCall(_)),
                "{opcode:?}"
            );
        }
    }
}
