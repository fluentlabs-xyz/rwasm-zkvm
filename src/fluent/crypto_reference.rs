//! Independent host oracle. Never invoked by native lowering, proving or verification.
use super::{
    crypto_params::{Prime, SHA_K},
    ReferenceContext,
};
use num_bigint::BigUint;
use num_traits::{One, Zero};
use rwasm::{StoreTr, TrapCode, TypedCaller, Value};
pub(crate) fn arithmetic_handler(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    id: u32,
    params: &[Value],
) -> Result<(), TrapCode> {
    let p = |i: usize| params[i].i32().unwrap() as u32 as usize;
    let malformed = |caller: &mut TypedCaller<'_, ReferenceContext>| {
        caller.data_mut().halted = true;
        caller.data_mut().exit_code = -1003;
        TrapCode::ExecutionHalted
    };
    let read = |caller: &mut TypedCaller<'_, ReferenceContext>, ptr, size| {
        caller
            .memory_read_into_vec(ptr, size)
            .map(|v| BigUint::from_bytes_le(&v))
    };
    match id {
        0x301..=0x30c => {
            let fp2 = id >= 0x307;
            let index = if fp2 { id - 0x307 } else { id - 0x301 };
            let prime = if index < 3 {
                Prime::Bn254
            } else {
                Prime::Bls12381
            };
            let width = prime.bytes();
            let m = prime.modulus();
            let a0 = read(caller, p(0), width)?;
            let a1 = if fp2 {
                read(caller, p(1), width)?
            } else {
                BigUint::zero()
            };
            let b0 = read(caller, p(if fp2 { 2 } else { 1 }), width)?;
            let b1 = if fp2 {
                read(caller, p(3), width)?
            } else {
                BigUint::zero()
            };
            let (x, y) = match index % 3 {
                0 => ((&a0 + &b0) % &m, (&a1 + &b1) % &m),
                1 => {
                    if &a0 + &m < b0 || &a1 + &m < b1 {
                        return Err(malformed(caller));
                    }
                    ((&a0 + &m - &b0) % &m, (&a1 + &m - &b1) % &m)
                }
                _ => {
                    if fp2 {
                        let ac = (&a0 * &b0) % &m;
                        let bd = (&a1 * &b1) % &m;
                        ((ac + &m - bd) % &m, (&a0 * &b1 + &a1 * &b0) % &m)
                    } else {
                        ((&a0 * &b0) % &m, BigUint::zero())
                    }
                }
            };
            caller.memory_write(p(0), &fixed(&x, width))?;
            if fp2 {
                caller.memory_write(p(1), &fixed(&y, width))?;
            }
        }
        0x801 => {
            let a = read(caller, p(0), 32)?;
            let b = read(caller, p(1), 32)?;
            let m = read(caller, p(2), 32)?;
            let m = if m.is_zero() {
                BigUint::one() << 256
            } else {
                m
            };
            caller.memory_write(p(0), &fixed(&((a * b) % m), 32))?;
        }
        0x802 => {
            let a = read(caller, p(0), 32)?;
            let b = read(caller, p(1), 256)?;
            let product = a * b;
            let mask = (BigUint::one() << 2048) - 1u32;
            caller.memory_write(p(2), &fixed(&(&product & mask), 256))?;
            caller.memory_write(p(3), &fixed(&(product >> 2048), 32))?;
        }
        _ => return curve_handler(caller, id, params),
    }
    Ok(())
}
pub(crate) fn fixed(value: &BigUint, size: usize) -> Vec<u8> {
    let mut bytes = value.to_bytes_le();
    bytes.resize(size, 0);
    bytes
}
fn curve_handler(
    caller: &mut TypedCaller<'_, ReferenceContext>,
    id: u32,
    params: &[Value],
) -> Result<(), TrapCode> {
    use k256::elliptic_curve::{point::DecompressPoint, sec1::ToEncodedPoint, subtle::Choice};
    let prime = match id & 0xf00 {
        0x200 => Prime::Ed25519,
        0x400 => Prime::Secp256k1,
        0x500 => Prime::Secp256r1,
        0x600 => Prime::Bls12381,
        0x700 => Prime::Bn254,
        _ => return Err(TrapCode::UnknownExternalFunction),
    };
    let width = prime.bytes();
    let p = prime.modulus();
    let pointer = params[0].i32().unwrap() as u32 as usize;
    let malformed = |caller: &mut TypedCaller<'_, ReferenceContext>| {
        caller.data_mut().halted = true;
        caller.data_mut().exit_code = -1003;
        TrapCode::ExecutionHalted
    };
    if matches!(id, 0x201 | 0x402 | 0x502 | 0x602) {
        // Freeze the 64-bit release host's signed-pointer addition, including wraparound.
        let source = (params[0].i32().unwrap() as i64 as u64).wrapping_add(width as u64);
        let bytes = caller.memory_read_into_vec(
            usize::try_from(source).map_err(|_| TrapCode::MemoryOutOfBounds)?,
            width,
        )?;
        let sign = params[1].i32().unwrap() as u32;
        if sign > 1 {
            return Err(malformed(caller));
        }
        let recovered = match prime {
            Prime::Secp256k1 => {
                let mut be = [0; 32];
                be.copy_from_slice(&bytes);
                be.reverse();
                let field: k256::FieldBytes = be.into();
                let point = Option::<k256::AffinePoint>::from(k256::AffinePoint::decompress(
                    &field,
                    Choice::from(sign as u8),
                ))
                .ok_or_else(|| malformed(caller))?;
                BigUint::from_bytes_be(point.to_encoded_point(false).y().unwrap())
            }
            Prime::Secp256r1 => {
                let mut be = [0; 32];
                be.copy_from_slice(&bytes);
                be.reverse();
                let field: p256::FieldBytes = be.into();
                let point = Option::<p256::AffinePoint>::from(p256::AffinePoint::decompress(
                    &field,
                    Choice::from(sign as u8),
                ))
                .ok_or_else(|| malformed(caller))?;
                BigUint::from_bytes_be(point.to_encoded_point(false).y().unwrap())
            }
            Prime::Bls12381 => {
                let mut be = bytes.clone();
                be.reverse();
                be[0] |= 0x80 | if sign == 1 { 0x20 } else { 0 };
                let point = amcl::bls381::bls381::utils::deserialize_g1(&be)
                    .map_err(|_| malformed(caller))?;
                BigUint::parse_bytes(point.gety().to_string().as_bytes(), 16).unwrap()
            }
            Prime::Ed25519 => {
                let mut masked = bytes.clone();
                masked[31] &= 127;
                let y = BigUint::from_bytes_le(&masked);
                let yy = &y * &y % &p;
                let u = (&yy + &p - 1u32) % &p;
                let v = (&yy * prime.b() + 1u32) % &p;
                let a = u * v.modpow(&(&p - 2u32), &p) % &p;
                let mut x = a.modpow(&((&p + 3u32) >> 3), &p);
                if &x * &x % &p == (&p - &a) % &p {
                    let i=BigUint::parse_bytes(b"19681161376707505956807079304988542015446066515923890162744021073123829784752",10).unwrap();
                    x = x * i % &p;
                }
                if &x * &x % &p != a {
                    return Err(malformed(caller));
                }
                let parity = (&x % 2u32) == BigUint::one();
                if parity != (sign == 1) {
                    x = (&p - x) % &p;
                }
                x
            }
            _ => unreachable!(),
        };
        let mut output = fixed(&recovered, width);
        output.extend_from_slice(&bytes);
        caller.memory_write(pointer, &output)?;
        return Ok(());
    }
    let first = caller.memory_read_into_vec(pointer, width * 2)?;
    let double = matches!(id, 0x403 | 0x503 | 0x603 | 0x702);
    let second = if double {
        first.clone()
    } else {
        caller.memory_read_into_vec(params[1].i32().unwrap() as u32 as usize, width * 2)?
    };
    let x = BigUint::from_bytes_le(&first[..width]);
    let y = BigUint::from_bytes_le(&first[width..]);
    let u = BigUint::from_bytes_le(&second[..width]);
    let v = BigUint::from_bytes_le(&second[width..]);
    let (rx, ry) = if matches!(prime, Prime::Ed25519) {
        let dxy = prime.b() * &x * &y * &u * &v % &p;
        let dx = (&dxy + 1u32) % &p;
        let dy = (&p + 1u32 - &dxy) % &p;
        (
            (&x * &v + &y * &u) * dx.modpow(&(&p - 2u32), &p) % &p,
            (&y * &v + &x * &u) * dy.modpow(&(&p - 2u32), &p) % &p,
        )
    } else {
        if (!double && x == u && y == v) || x >= p || y >= p || u >= p || v >= p {
            return Err(malformed(caller));
        }
        let (num, den) = if double {
            ((prime.a() + &x * &x * 3u32) % &p, (&y * 2u32) % &p)
        } else {
            ((&p + &v - &y) % &p, (&p + &u - &x) % &p)
        };
        let slope = num * den.modpow(&(&p - 2u32), &p) % &p;
        let rx = (&slope * &slope + &p + &p - &x - &u) % &p;
        let ry = (&slope * (&p + &x - &rx) + &p - &y) % &p;
        (rx, ry)
    };
    let mut output = fixed(&rx, width);
    output.extend(fixed(&ry, width));
    caller.memory_write(pointer, &output)
}
pub(crate) fn sha_extend(w: &mut [u32; 64]) {
    for i in 16..64 {
        let x = w[i - 15];
        let y = w[i - 2];
        w[i] = w[i - 16]
            .wrapping_add(x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3))
            .wrapping_add(w[i - 7])
            .wrapping_add(y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10));
    }
}
pub(crate) fn sha_compress(h: &mut [u32; 8], w: &[u32; 64]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut z] = *h;
    for i in 0..64 {
        let t1 = z
            .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
            .wrapping_add((e & f) ^ (!e & g))
            .wrapping_add(SHA_K[i])
            .wrapping_add(w[i]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
            .wrapping_add((a & b) ^ (a & c) ^ (b & c));
        z = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, z]) {
        *x = x.wrapping_add(y);
    }
}
