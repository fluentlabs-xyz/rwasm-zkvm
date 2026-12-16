//! Same cases and expected keys are hashed into the public statement by the host oracle.
pub fn check(bytes: &[u8]) -> [u8; 32] {
    // Compatibility methods used by the existing runtime's recovery hint handler.
    use k256::elliptic_curve::ff::PrimeField;
    let mut four = [0u8; 32];
    four[31] = 4;
    let field = k256::FieldElement::from_bytes((&four).into()).unwrap();
    assert!(!bool::from(field.is_zero()));
    let root = field.sqrt().unwrap().normalize();
    assert_eq!((root * root).normalize().to_bytes().as_slice(), &four);
    let negative = root.negate(1).normalize();
    assert_ne!(bool::from(root.is_odd()), bool::from(negative.is_odd()));
    let zero = k256::Scalar::from_repr([0u8; 32].into()).unwrap();
    assert!(bool::from(zero.invert().is_none()));
    // Both coordinate and scalar square-root backends are part of the Wasm port.
    use k256::elliptic_curve::ff::Field;
    let scalar = k256::Scalar::from_repr(four.into()).unwrap();
    let root = Field::sqrt(&scalar).unwrap();
    assert_eq!(root * root, scalar);
    assert_eq!(Field::sqrt(&zero).unwrap(), zero);
    let non_qr = k256::Scalar::from(5u64);
    assert!(bool::from(Field::sqrt(&non_qr).is_none()));
    type Case = ([u8; 32], Vec<u8>, u8, Option<Vec<u8>>);
    let cases: Vec<Case> = bincode::deserialize(bytes).unwrap();
    assert!(cases.len() <= 128);
    for (digest, signature, id, expected) in cases {
        let actual = k256::ecdsa::RecoveryId::from_byte(id).and_then(|id| {
            k256::ecdsa::Signature::from_slice(&signature)
                .ok()
                .and_then(|signature| {
                    k256::ecdsa::VerifyingKey::recover_from_prehash(&digest, &signature, id)
                        .ok()
                        .map(|key| key.to_encoded_point(false).as_bytes().to_vec())
                })
        });
        assert_eq!(actual, expected);
    }
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}
