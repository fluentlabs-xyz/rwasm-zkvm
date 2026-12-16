use super::*;
use num_bigint::BigUint;
use num_traits::{One, Zero};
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
    if op == ModularOp::Sqrt {
        if a >= p {
            return Err(TrapCode::IllegalOpcode);
        }
        let root = sqrt(&a, &p);
        let mut bytes = root.as_ref().map_or_else(Vec::new, BigUint::to_bytes_le);
        bytes.resize(32, 0);
        caller.memory_write(arg(2) as usize, &bytes)?;
        result[0] = Value::I32(root.is_some() as i32);
        return Ok(());
    }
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
        ModularOp::Equal | ModularOp::Sqrt => unreachable!(),
    };
    let mut bytes = value.to_bytes_le();
    bytes.resize(32, 0);
    caller.memory_write(arg(2) as usize, &bytes)?;
    result[0] = Value::I32(0);
    Ok(())
}

// Independent deterministic oracle: Tonelli-Shanks, with a unique even encoding.
fn sqrt(value: &BigUint, p: &BigUint) -> Option<BigUint> {
    if value.is_zero() {
        return Some(BigUint::ZERO);
    }
    let one = BigUint::one();
    let half = (p - &one) >> 1usize;
    if value.modpow(&half, p) != one {
        return None;
    }
    let mut q = p - &one;
    let mut s = 0u32;
    while (&q & &one).is_zero() {
        q >>= 1usize;
        s += 1;
    }
    let mut z = BigUint::from(2u32);
    while z.modpow(&half, p) == one {
        z += &one;
    }
    let mut c = z.modpow(&q, p);
    let mut r = value.modpow(&((&q + &one) >> 1usize), p);
    let mut t = value.modpow(&q, p);
    let mut m = s;
    while t != one {
        let mut i = 1u32;
        let mut square = &t * &t % p;
        while square != one {
            square = &square * &square % p;
            i += 1;
        }
        let b = c.modpow(&(one.clone() << (m - i - 1)), p);
        r = r * &b % p;
        c = &b * &b % p;
        t = t * &c % p;
        m = i;
    }
    Some(if (&r & &one).is_zero() { r } else { p - r })
}
