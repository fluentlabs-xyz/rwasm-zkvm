#![no_main]
sp1_zkvm::entrypoint!(main);

fn main() {
    let frame = sp1_zkvm::io::read::<Vec<u8>>();
    let header = sp1_zkvm::io::read::<u32>() as usize;
    assert!(frame.len() <= 4096 && header <= frame.len());
    chess_app::validate(&frame[header..]).expect("chess validation failed");
    // Authenticate the exact public frame and successful empty application output.
    sp1_zkvm::io::commit(&frame);
    sp1_zkvm::io::commit(&(header as u32));
    sp1_zkvm::io::commit(&0i32);
    sp1_zkvm::io::commit(&Vec::<u8>::new());
}
