use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::astar::HeuristicMode;
use crate::map::Point;

/// Hard cap on legacy POST request body bytes (protects against oversized payloads).
pub const MAX_LEGACY_BODY_BYTES: usize = 64 * 1024;

/// Hard cap on number of candidate targets in a single query.
pub const MAX_CANDIDATE_TARGETS: usize = 512;

/// Parsed legacy `AA-<layer>-<start_x>-<start_y>-<x1,y1>|<x2,y2>...` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyQuery {
    pub layer: u32,
    pub start: Point,
    pub targets: Vec<(String, Point)>,
}

/// Errors while parsing a legacy `AA-...` request body.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolError {
    #[error("request body exceeds {MAX_LEGACY_BODY_BYTES} bytes")]
    PayloadTooLarge,
    #[error("expected at least 5 '-' separated fields, got {0}")]
    TooFewFields(usize),
    #[error("unsupported command '{0}', expected 'AA'")]
    UnsupportedCommand(String),
    #[error("invalid layer '{0}'")]
    InvalidLayer(String),
    #[error("invalid start coordinate ({0}, {1})")]
    InvalidStart(String, String),
    #[error("no valid candidate targets in '{0}'")]
    NoValidTargets(String),
    #[error("too many candidate targets (max {MAX_CANDIDATE_TARGETS})")]
    TooManyTargets,
}

/// Parse the legacy text POST body format:
/// `AA-<layer>-<start_x>-<start_y>-<t1x>,<t1y>|<t2x>,<t2y>|...`
///
/// Extra trailing `-` segments are tolerated (`parts.len() >= 5`), and malformed individual
/// target tokens are skipped unless none remain.
pub fn parse_legacy_body(raw: &[u8]) -> Result<LegacyQuery, ProtocolError> {
    if raw.len() > MAX_LEGACY_BODY_BYTES {
        return Err(ProtocolError::PayloadTooLarge);
    }
    let text = String::from_utf8_lossy(raw);
    let trimmed = text.trim();
    let parts: Vec<&str> = trimmed.split('-').collect();
    if parts.len() < 5 {
        return Err(ProtocolError::TooFewFields(parts.len()));
    }
    if parts[0].trim() != "AA" {
        return Err(ProtocolError::UnsupportedCommand(parts[0].to_string()));
    }

    let layer_str = parts[1].trim();
    let layer: u32 = layer_str
        .parse()
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(|| ProtocolError::InvalidLayer(layer_str.to_string()))?;

    let sx_str = parts[2].trim();
    let sy_str = parts[3].trim();
    let sx: i32 = sx_str
        .parse()
        .map_err(|_| ProtocolError::InvalidStart(sx_str.to_string(), sy_str.to_string()))?;
    let sy: i32 = sy_str
        .parse()
        .map_err(|_| ProtocolError::InvalidStart(sx_str.to_string(), sy_str.to_string()))?;

    let target_field = parts[4].trim();
    let mut targets = Vec::new();
    for token in target_field.split('|') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if targets.len() >= MAX_CANDIDATE_TARGETS {
            return Err(ProtocolError::TooManyTargets);
        }
        if let Some((xs, ys)) = token.split_once(',')
            && let (Ok(tx), Ok(ty)) = (xs.trim().parse::<i32>(), ys.trim().parse::<i32>())
        {
            targets.push((token.to_string(), Point::new(tx, ty)));
        }
    }

    if targets.is_empty() {
        return Err(ProtocolError::NoValidTargets(target_field.to_string()));
    }

    Ok(LegacyQuery {
        layer,
        start: Point::new(sx, sy),
        targets,
    })
}

/// Format a `LegacyQuery` back into the canonical wire string.
pub fn format_legacy_query(layer: u32, start: Point, targets: &[Point]) -> String {
    let target_list = targets
        .iter()
        .map(|p| format!("{},{}", p.x, p.y))
        .collect::<Vec<_>>()
        .join("|");
    format!("AA-{}-{}-{}-{}", layer, start.x, start.y, target_list)
}

/// JSON request payload for `POST /api/path`.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonPathRequest {
    pub layer: u32,
    pub start: [i32; 2],
    pub end: [i32; 2],
    pub heuristic: Option<HeuristicMode>,
}

/// JSON response payload for `POST /api/path`.
#[derive(Debug, Clone, Serialize)]
pub struct JsonPathResponse {
    pub found: bool,
    pub layer: u32,
    pub steps: usize,
    pub total_cost: u32,
    pub expanded_nodes: usize,
    pub elapsed_us: u64,
    pub path: Vec<[i32; 2]>,
}

/// JSON request payload for `POST /api/nearest`.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonNearestRequest {
    pub layer: u32,
    pub start: [i32; 2],
    pub targets: Vec<[i32; 2]>,
    pub heuristic: Option<HeuristicMode>,
    pub early_stop_steps: Option<usize>,
    #[serde(default)]
    pub include_path: bool,
}

/// JSON health check response for `GET /health`.
#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub loaded_layers: Vec<u32>,
    pub map_dir: String,
    pub heuristic: HeuristicMode,
    pub early_stop_steps: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_legacy_payload() {
        let q =
            parse_legacy_body(b"AA-2-700-540-900,500|1100,540|800,600\r\n").expect("valid payload");
        assert_eq!(q.layer, 2);
        assert_eq!(q.start, Point::new(700, 540));
        assert_eq!(q.targets.len(), 3);
        assert_eq!(q.targets[0], ("900,500".to_string(), Point::new(900, 500)));
        assert_eq!(q.targets[2], ("800,600".to_string(), Point::new(800, 600)));
    }

    #[test]
    fn rejects_wrong_command_or_short_payload() {
        assert!(matches!(
            parse_legacy_body(b"BB-1-10-10-20,20"),
            Err(ProtocolError::UnsupportedCommand(_))
        ));
        assert!(matches!(
            parse_legacy_body(b"AA-1-10-10"),
            Err(ProtocolError::TooFewFields(4))
        ));
    }

    #[test]
    fn tolerates_trailing_pipe_and_extra_dash_segments() {
        let q = parse_legacy_body(b"AA-1-100-200-300,400|-extra").expect("tolerated");
        assert_eq!(q.targets.len(), 1);
        assert_eq!(q.targets[0].1, Point::new(300, 400));
    }
}
