use sha2::{Digest, Sha256};
fn main() {
    let mut source = String::from("const HASH_VECTORS: &[(usize, &[u8], [u8;32])] = &[\n");
    for len in (0usize..=130).chain([255, 256, 257, 511, 512, 513, 1023, 1024, 4096, 8193]) {
        let bytes: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37).wrapping_add(len)) as u8)
            .collect();
        for domain in [b"".as_slice(), b"d", b"rwasm/stf/test/v1\0"] {
            let mut hash = Sha256::new();
            hash.update(domain);
            hash.update(postcard::to_allocvec(&bytes).unwrap());
            let expected: [u8; 32] = hash.finalize().into();
            source.push_str(&format!("({len}, &{:?}, {:?}),\n", domain, expected));
        }
    }
    source.push_str("];\n");
    std::fs::write(
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("hash_vectors.rs"),
        source,
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
