use super::*;
use crate::fluent::crypto_params::Prime;

impl General {
    pub(super) fn field_call(&mut self, index: u32) -> Result<()> {
        let c = self.layout.fluent.as_ref().unwrap().crypto.base;
        let fp2 = index >= 0x307;
        let operation = if fp2 { index - 0x307 } else { index - 0x301 };
        let prime = if operation < 3 {
            Prime::Bn254
        } else {
            Prime::Bls12381
        };
        let bytes = prime.bytes() as u32;
        for i in (0..if fp2 { 4 } else { 2 }).rev() {
            let ptr = self.pop()?;
            self.put(c + 700 + i * 4, ptr)?;
        }
        let n = self.math_init(prime)?;
        let slots: Vec<u32> = (8..if fp2 { 12 } else { 10 })
            .map(|i| self.slot(i))
            .collect();
        for (i, &dst) in slots.iter().enumerate() {
            self.limb_read(c + 700 + i as u32 * 4, 0, bytes, dst)?;
        }
        if operation % 3 == 1 {
            for (a, b) in if fp2 {
                vec![(slots[0], slots[2]), (slots[1], slots[3])]
            } else {
                vec![(slots[0], slots[1])]
            } {
                self.limb_add(a, self.slot(2), self.slot(35), n)?;
                let invalid = self.limb_less(self.slot(35), b, n + 1)?;
                self.fluent_halt_if(invalid, -1003)?;
            }
        }
        for &slot in &slots {
            self.math_encode(n, slot)?;
        }
        let out0 = self.slot(12);
        let out1 = self.slot(13);
        if operation % 3 == 2 {
            if fp2 {
                self.math_mul(n, slots[0], slots[2], self.slot(14))?;
                self.math_mul(n, slots[1], slots[3], self.slot(15))?;
                self.math_add(n, self.slot(14), self.slot(15), out0, true)?;
                self.math_mul(n, slots[0], slots[3], self.slot(14))?;
                self.math_mul(n, slots[1], slots[2], self.slot(15))?;
                self.math_add(n, self.slot(14), self.slot(15), out1, false)?;
            } else {
                self.math_mul(n, slots[0], slots[1], out0)?;
            }
        } else {
            self.math_add(
                n,
                slots[0],
                slots[if fp2 { 2 } else { 1 }],
                out0,
                operation % 3 == 1,
            )?;
            if fp2 {
                self.math_add(n, slots[1], slots[3], out1, operation % 3 == 1)?;
            }
        }
        self.math_decode(n, out0)?;
        if fp2 {
            self.math_decode(n, out1)?;
        }
        self.limbs_to_bytes(out0, c + 11000, n)?;
        self.crypto_write(c + 700, bytes, c + 11000)?;
        if fp2 {
            self.limbs_to_bytes(out1, c + 11000, n)?;
            self.crypto_write(c + 704, bytes, c + 11000)?;
        }
        Ok(())
    }
}
