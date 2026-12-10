//! Domain-separated commitments. All backends preserve SHA-256(domain || postcard(value)).
use crate::Hash;
#[cfg(feature = "native-sha256")]
use openvm_sha2::Sha256;
use serde::Serialize;
use sha2::Digest;
#[cfg(not(feature = "native-sha256"))]
use sha2::Sha256;

pub fn hash<T: Serialize>(domain: &[u8], value: &T) -> Hash {
    #[cfg(feature = "streaming-hash")]
    {
        streamed(domain, value)
    }
    #[cfg(not(feature = "streaming-hash"))]
    {
        let mut digest = Sha256::new();
        Digest::update(&mut digest, domain);
        Digest::update(
            &mut digest,
            postcard::to_allocvec(value).expect("serializable transition data"),
        );
        Digest::finalize(digest).into()
    }
}

#[cfg(any(feature = "streaming-hash", test))]
fn streamed<T: Serialize>(domain: &[u8], value: &T) -> Hash {
    let mut digest = Sha256::new();
    Digest::update(&mut digest, domain);
    postcard::serialize_with_flavor(
        value,
        HashWriter {
            digest,
            buffer: [0; 512],
            used: 0,
        },
    )
    .expect("serializable transition data")
}

/// Buffer small serde writes so hashing never needs an allocated serialized copy and
/// never invokes the SHA updater separately for every integer/byte.
#[cfg(any(feature = "streaming-hash", test))]
struct HashWriter {
    digest: Sha256,
    buffer: [u8; 512],
    used: usize,
}
#[cfg(any(feature = "streaming-hash", test))]
impl HashWriter {
    fn flush(&mut self) {
        if self.used != 0 {
            Digest::update(&mut self.digest, &self.buffer[..self.used]);
            self.used = 0;
        }
    }
}
#[cfg(any(feature = "streaming-hash", test))]
impl postcard::ser_flavors::Flavor for HashWriter {
    type Output = Hash;
    fn try_push(&mut self, byte: u8) -> postcard::Result<()> {
        self.buffer[self.used] = byte;
        self.used += 1;
        if self.used == self.buffer.len() {
            self.flush();
        }
        Ok(())
    }
    fn try_extend(&mut self, mut data: &[u8]) -> postcard::Result<()> {
        if self.used != 0 {
            let count = data.len().min(self.buffer.len() - self.used);
            self.buffer[self.used..self.used + count].copy_from_slice(&data[..count]);
            self.used += count;
            data = &data[count..];
            if self.used == self.buffer.len() {
                self.flush();
            }
        }
        if data.len() >= self.buffer.len() {
            Digest::update(&mut self.digest, data);
        } else if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.used = data.len();
        }
        Ok(())
    }
    fn finalize(mut self) -> postcard::Result<Hash> {
        self.flush();
        Ok(Digest::finalize(self.digest).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Serialize)]
    struct Record {
        number: u64,
        signed: i64,
        bytes: alloc::vec::Vec<u8>,
        text: alloc::string::String,
        optional: Option<u32>,
    }
    #[test]
    fn streamed_commitments_match_reference_encoding_at_padding_and_buffer_boundaries() {
        for len in (0..=140).chain([255, 256, 257, 510, 511, 512, 513, 1023, 1024, 4096, 8193]) {
            let value = Record {
                number: if len % 2 == 0 { u64::MAX } else { 127 },
                signed: -(len as i64),
                bytes: (0..len).map(|i| (i * 37) as u8).collect(),
                text: alloc::string::String::from("rwasm 🔒"),
                optional: if len % 3 == 0 { None } else { Some(u32::MAX) },
            };
            for domain in [b"".as_slice(), b"d", b"rwasm/stf/test/v1\0"] {
                let mut reference = sha2::Sha256::new();
                Digest::update(&mut reference, domain);
                Digest::update(&mut reference, postcard::to_allocvec(&value).unwrap());
                let expected: Hash = Digest::finalize(reference).into();
                assert_eq!(streamed(domain, &value), expected, "len {len}");
                assert_eq!(hash(domain, &value), expected, "selected backend len {len}");
            }
        }
    }
}
