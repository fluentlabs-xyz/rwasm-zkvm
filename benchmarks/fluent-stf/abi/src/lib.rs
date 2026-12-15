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
/// Fixed RV32 words: scalars are little-endian pairs, with no native u64 padding.
pub const REQUEST_WORDS: usize = 20;
pub const REPLY_WORDS: usize = 10;
pub const DATA_POINTER_WORD: usize = 14;
pub const DATA_LENGTH_WORD: usize = 15;
pub const REPLY_OFFSET: u32 = REQUEST_WORDS as u32 * 4;
#[repr(C)]
pub struct Exchange {
    pub request: [u32; REQUEST_WORDS],
    pub reply: [u32; REPLY_WORDS],
}
const _: () = assert!(core::mem::size_of::<Exchange>() == 120);

/// Borrowed root request. Only the data pointer is dynamic; every scalar and data byte is
/// checked by the constrained bridge against the verifier-reconstructed invocation.
pub struct Request<'a> {
    pub words: [u32; REQUEST_WORDS],
    pub data: &'a [u8],
}
fn pair(words: &mut [u32], at: usize, value: u64) {
    words[at] = value as u32;
    words[at + 1] = (value >> 32) as u32;
}
impl<'a> Request<'a> {
    fn new(tag: u32, data: &'a [u8]) -> Self {
        assert!(data.len() <= REPLY_CAPACITY);
        let mut words = [0; REQUEST_WORDS];
        words[0] = tag;
        words[DATA_LENGTH_WORD] = data.len() as u32;
        Self { words, data }
    }
    fn code(tag: u32, hash: &[u8; 32], address: &[u8; 20], data: &'a [u8]) -> Self {
        let mut request = Self::new(tag, data);
        for (i, bytes) in hash
            .chunks_exact(4)
            .chain(address.chunks_exact(4))
            .enumerate()
        {
            request.words[i + 1] = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        request
    }
    pub fn execute(
        hash: &[u8; 32],
        address: &[u8; 20],
        input: &'a [u8],
        fuel: u64,
        state: u32,
        depth: u32,
    ) -> Self {
        let mut request = Self::code(0, hash, address, input);
        pair(&mut request.words, 16, fuel);
        request.words[18] = state;
        request.words[19] = depth;
        request
    }
    pub fn resume(
        id: u32,
        output: &'a [u8],
        pointer: u32,
        fuel: u64,
        refunded: i64,
        status: i32,
    ) -> Self {
        let mut request = Self::new(1, output);
        request.words[1] = id;
        request.words[2] = pointer;
        request.words[3] = status as u32;
        pair(&mut request.words, 4, fuel);
        pair(&mut request.words, 6, refunded as u64);
        request
    }
    pub fn read(id: u32, offset: u32, length: u32) -> Self {
        let mut request = Self::new(2, &[]);
        request.words[1..4].copy_from_slice(&[id, offset, length]);
        request
    }
    pub fn forget(id: u32) -> Self {
        let mut request = Self::new(3, &[]);
        request.words[1] = id;
        request
    }
    pub fn reset() -> Self {
        Self::new(4, &[])
    }
    pub fn warmup(hash: &[u8; 32], address: &[u8; 20]) -> Self {
        Self::code(5, hash, address, &[])
    }
    pub fn exchange(&self) -> Exchange {
        let mut words = self.words;
        if !self.data.is_empty() {
            words[DATA_POINTER_WORD] = self.data.as_ptr() as usize as u32;
        }
        Exchange {
            request: words,
            reply: [0; REPLY_WORDS],
        }
    }
}
impl Call {
    pub fn request(&self) -> Request<'_> {
        match self {
            Self::Execute {
                hash,
                address,
                input,
                fuel,
                state,
                depth,
            } => Request::execute(hash, address, input, *fuel, *state, *depth),
            Self::Resume {
                id,
                output,
                pointer,
                fuel,
                refunded,
                status,
            } => Request::resume(*id, output, *pointer, *fuel, *refunded, *status),
            Self::Read { id, offset, length } => Request::read(*id, *offset, *length),
            Self::Forget { id } => Request::forget(*id),
            Self::Reset => Request::reset(),
            Self::Warmup { hash, address } => Request::warmup(hash, address),
        }
    }
}
impl Reply {
    pub fn words(&self, output: u32, returns: u32) -> [u32; REPLY_WORDS] {
        assert!(self.output.len() + self.return_data.len() <= REPLY_CAPACITY);
        let mut words = [0; REPLY_WORDS];
        words[0] = self.status as u32;
        pair(&mut words, 1, self.consumed);
        pair(&mut words, 3, self.refunded as u64);
        words[5] = if self.output.is_empty() { 0 } else { output };
        words[6] = self.output.len() as u32;
        words[7] = if self.return_data.is_empty() {
            0
        } else {
            returns
        };
        words[8] = self.return_data.len() as u32;
        words[9] = u32::from(self.memory_error);
        words
    }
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
