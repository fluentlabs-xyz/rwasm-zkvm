//! Root-only native runtime bridge. Application Wasm cannot invoke this interface.
#![no_std]
extern crate alloc;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

pub const APP_ARENA_BYTES: usize = 192 * 1024 * 1024;
pub const ROOT_STATE_BYTES: usize = 256;
pub const REPLY_CAPACITY: usize = 2 * 1024 * 1024;
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Call {
    Execute {
        hash: [u8; 32],
        address: [u8; 20],
        #[serde(deserialize_with = "bytes")]
        input: Vec<u8>,
        fuel: u64,
        state: u32,
        depth: u32,
    },
    Resume {
        id: u32,
        #[serde(deserialize_with = "bytes")]
        output: Vec<u8>,
        pointer: u32,
        fuel: u64,
        refunded: i64,
        status: i32,
    },
    Read {
        id: u32,
        offset: u32,
        length: u32,
    },
    Forget {
        id: u32,
    },
    Reset,
    Warmup {
        hash: [u8; 32],
        address: [u8; 20],
    },
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reply {
    pub status: i32,
    pub consumed: u64,
    pub refunded: i64,
    #[serde(deserialize_with = "bytes")]
    pub output: Vec<u8>,
    #[serde(deserialize_with = "bytes")]
    pub return_data: Vec<u8>,
    pub memory_error: bool,
}
/// Fixed RV32 layout consumed by the constrained native switch stub.
#[repr(C)]
pub struct Exchange {
    pub request_digest: [u8; 32],
    pub reply_pointer: u32,
    pub reply_capacity: u32,
    pub reply_length: u32,
}

/// Check sequence bounds before allocating, including hostile encoded size hints.
pub fn decode_vec<'de, D, T, const MAX: usize>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Bounded<T, const MAX: usize>(core::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const MAX: usize> serde::de::Visitor<'de> for Bounded<T, MAX> {
        type Value = Vec<T>;
        fn expecting(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
            write!(formatter, "a sequence with at most {MAX} elements")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut sequence: A,
        ) -> Result<Vec<T>, A::Error> {
            use serde::de::Error;
            if sequence.size_hint().is_some_and(|size| size > MAX) {
                return Err(A::Error::custom("native bridge sequence capacity exceeded"));
            }
            let mut values = Vec::with_capacity(sequence.size_hint().unwrap_or(0).min(MAX));
            while let Some(value) = sequence.next_element()? {
                if values.len() == MAX {
                    return Err(A::Error::custom("native bridge sequence capacity exceeded"));
                }
                values.push(value);
            }
            Ok(values)
        }
    }
    deserializer.deserialize_seq(Bounded::<T, MAX>(core::marker::PhantomData))
}
fn bytes<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
    decode_vec::<D, u8, REPLY_CAPACITY>(deserializer)
}
