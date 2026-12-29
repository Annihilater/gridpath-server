#![forbid(unsafe_code)]

//! Cross-platform A* grid pathfinding engine, compatible HTTP server,
//! raw request capture, differential verifier, and desktop visual debugger.

pub mod astar;
pub mod capture;
pub mod config;
pub mod diff;
pub mod map;
pub mod protocol;
pub mod server;
pub mod ui;
