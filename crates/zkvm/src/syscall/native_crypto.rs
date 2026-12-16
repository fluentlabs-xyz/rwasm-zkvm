use super::*;
use num_bigint::BigUint;
use num_traits::Zero;
use rwasm_openvm_crypto_abi::{ModularOp, COORDINATE_MODULUS, SCALAR_MODULUS};
pub(super) fn reference(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    params: &[Value],
    result: &mut [Value],
) -> std::result::Result<(), TrapCode> {
    let arg = |i: usize| params[i].i32().unwrap() as u32;
    let op = ModularOp::from_u32(arg(1)).ok_or(TrapCode::IllegalOpcode)?;
    let modulus = match arg(0) {
        0 => COORDINATE_MODULUS,
        1 => SCALAR_MODULUS,
        _ => return Err(TrapCode::IllegalOpcode),
    };
    let p = BigUint::from_bytes_le(&modulus);
    let a = BigUint::from_bytes_le(&caller.memory_read_into_vec(arg(3) as usize, 32)?);
    let b = BigUint::from_bytes_le(&caller.memory_read_into_vec(arg(4) as usize, 32)?);
    if a >= p || b >= p {
        return Err(TrapCode::IllegalOpcode);
    }
    if op == ModularOp::Equal {
        result[0] = Value::I32((a == b) as i32);
        return Ok(());
    }
    let value = match op {
        ModularOp::Add => (a + b) % &p,
        ModularOp::Sub => (a + &p - b) % &p,
        ModularOp::Mul => (a * b) % &p,
        ModularOp::Div => {
            if b.is_zero() {
                return Err(TrapCode::IllegalOpcode);
            }
            a * b.modinv(&p).ok_or(TrapCode::IllegalOpcode)? % &p
        }
        ModularOp::Equal => unreachable!(),
    };
    let mut bytes = value.to_bytes_le();
    bytes.resize(32, 0);
    caller.memory_write(arg(2) as usize, &bytes)?;
    result[0] = Value::I32(0);
    Ok(())
}
