//! Minimal ONNX protobuf reader to extract InSwapper's 512x512 `emap` projection matrix.

use half::f16;
use std::fs;
use std::path::Path;

fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let b = buf[*pos];
        *pos += 1;
        result |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn skip_field(buf: &[u8], pos: &mut usize, wire: u64) -> Option<()> {
    match wire {
        0 => {
            read_varint(buf, pos)?;
        }
        1 => {
            *pos = pos.checked_add(8)?;
        }
        2 => {
            let len = read_varint(buf, pos)? as usize;
            *pos = pos.checked_add(len)?;
        }
        5 => {
            *pos = pos.checked_add(4)?;
        }
        _ => return None,
    }
    if *pos <= buf.len() { Some(()) } else { None }
}

fn parse_tensor_f32_if_emap(buf: &[u8]) -> Option<Vec<f32>> {
    let mut pos = 0usize;
    let mut dims: Vec<i64> = Vec::new();
    let mut data_type: i64 = 0;
    let mut float_data: Vec<f32> = Vec::new();
    let mut raw_data: Option<&[u8]> = None;
    let mut is_emap = false;

    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 0) => dims.push(read_varint(buf, &mut pos)? as i64), // dims
            (1, 2) => {
                let len = read_varint(buf, &mut pos)? as usize;
                let end = pos.checked_add(len)?;
                while pos < end {
                    dims.push(read_varint(buf, &mut pos)? as i64);
                }
            }
            (2, 0) => data_type = read_varint(buf, &mut pos)? as i64, // data_type (1=f32, 10=f16)
            (4, 2) => {
                let len = read_varint(buf, &mut pos)? as usize;
                let end = pos.checked_add(len)?;
                if end > buf.len() {
                    return None;
                }
                for chunk in buf[pos..end].chunks_exact(4) {
                    float_data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                pos = end;
            }
            (4, 5) => {
                let end = pos.checked_add(4)?;
                if end > buf.len() {
                    return None;
                }
                let c = &buf[pos..end];
                float_data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                pos = end;
            }
            (8, 2) => {
                let len = read_varint(buf, &mut pos)? as usize;
                let end = pos.checked_add(len)?;
                if end > buf.len() {
                    return None;
                }
                let name = std::str::from_utf8(&buf[pos..end]).unwrap_or("");
                if name.eq_ignore_ascii_case("emap") || name.to_ascii_lowercase().contains("emap") {
                    is_emap = true;
                }
                pos = end;
            }
            (9, 2) => {
                let len = read_varint(buf, &mut pos)? as usize;
                let end = pos.checked_add(len)?;
                if end > buf.len() {
                    return None;
                }
                raw_data = Some(&buf[pos..end]);
                pos = end;
            }
            _ => skip_field(buf, &mut pos, wire)?,
        }
    }

    if dims != [512, 512] && !is_emap {
        return None;
    }
    if dims != [512, 512] {
        return None;
    }

    if float_data.len() == 512 * 512 {
        return Some(float_data);
    }
    if let Some(raw) = raw_data {
        if data_type == 1 && raw.len() == 512 * 512 * 4 {
            let mut out = Vec::with_capacity(512 * 512);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            return Some(out);
        }
        if data_type == 10 && raw.len() == 512 * 512 * 2 {
            let mut out = Vec::with_capacity(512 * 512);
            for c in raw.chunks_exact(2) {
                out.push(f16::from_le_bytes([c[0], c[1]]).to_f32());
            }
            return Some(out);
        }
    }
    None
}

/// Extracts the `[512, 512]` row-major `emap` matrix from an InSwapper ONNX file if present.
pub fn extract_emap_from_file(path: &Path) -> Option<Vec<f32>> {
    let bytes = fs::read(path).ok()?;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = read_varint(&bytes, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        if field == 7 && wire == 2 {
            // ModelProto.graph (GraphProto)
            let len = read_varint(&bytes, &mut pos)? as usize;
            let end = pos.checked_add(len)?;
            if end > bytes.len() {
                return None;
            }
            let graph = &bytes[pos..end];
            let mut gpos = 0usize;
            while gpos < graph.len() {
                let gtag = read_varint(graph, &mut gpos)?;
                let gfield = gtag >> 3;
                let gwire = gtag & 7;
                if gfield == 5 && gwire == 2 {
                    // GraphProto.initializer (TensorProto)
                    let tlen = read_varint(graph, &mut gpos)? as usize;
                    let tend = gpos.checked_add(tlen)?;
                    if tend > graph.len() {
                        return None;
                    }
                    if let Some(m) = parse_tensor_f32_if_emap(&graph[gpos..tend]) {
                        return Some(m);
                    }
                    gpos = tend;
                } else {
                    skip_field(graph, &mut gpos, gwire)?;
                }
            }
            pos = end;
        } else {
            skip_field(&bytes, &mut pos, wire)?;
        }
    }
    None
}
