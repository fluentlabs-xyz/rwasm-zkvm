#![no_std]
extern crate alloc;

use alloc::string::String;
use codec::SolidityABI;
use shakmaty::{fen::Fen, san::San, CastlingMode, Chess, FromSetup, Position, Setup};

pub fn is_checkmate(board: String, mv: String) -> bool {
    // parse the FEN string to a Fen object
    let Ok(fen) = Fen::from_ascii(board.as_bytes()) else {
        return false;
    };
    // convert the Fen object to a Setup object
    let setup = Setup::from(fen);
    // convert the Setup object to a Chess object
    let Ok(pos) = Chess::from_setup(setup, CastlingMode::Standard) else {
        return false;
    };
    // parse the move string to a San object
    let Ok(san) = mv.parse::<San>() else {
        return false;
    };
    // convert the San object to a Move object
    let Ok(mv) = san.to_move(&pos) else {
        return false;
    };
    // try to play the move on the chess board and get a new position
    let Ok(new_pos) = pos.play(mv) else {
        return false;
    };
    // check if the new position is a checkmate
    new_pos.is_checkmate()
}

/// Validate the application's Solidity ABI payload, returning its original error messages.
pub fn validate(input: &[u8]) -> Result<(), &'static str> {
    let (board, mv) =
        SolidityABI::<(String, String)>::decode(&input, 0).map_err(|_| "malformed input")?;
    if !is_checkmate(board, mv) {
        return Err("not a checkmate");
    }
    Ok(())
}
