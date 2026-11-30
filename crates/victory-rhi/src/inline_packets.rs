//! Offline decoder for the fixed inline command formats documented in `docs/rhi-map.md`, section 8.1.
//!
//! The caller must already know the supplied words contain only these packet kinds. Raw pipeline copies and
//! root argument headers need their own context and can resemble a fixed header; this is not a general stream
//! recognizer. Nothing here opens the put pointer, dispatches a command, or invents missing view lengths.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawHeader {
    Full,
    Light,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexFormat {
    U16,
    U32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vertex {
    pub address: u64,
    pub stride: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Packet {
    Draw {
        header: DrawHeader,
        instances: u32,
        vertices: u32,
        first_vertex: u32,
    },
    DrawIndexed {
        header: DrawHeader,
        instances: u32,
        first_index: u32,
        indices: u32,
        base_vertex: i32,
    },
    Topology(u8),
    Stencil(u32),
    Index {
        format: IndexFormat,
        address: u64,
    },
    Vertices(Vec<Vertex>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    UnknownHeader,
    Truncated,
    InvalidPayload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// Offset of the offending header, in dwords, from the beginning of the input.
    pub word: usize,
    pub kind: ErrorKind,
}

fn qword(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

/// Decode a bounded sequence of the documented fixed packets, already known not to include raw pipeline or
/// root-argument words. On any error, return the header's offset and no partial result.
pub fn decode(words: &[u32]) -> Result<Vec<Packet>, DecodeError> {
    let mut result = Vec::new();
    let mut at = 0;
    while let Some(&h) = words.get(at) {
        let err = |kind| DecodeError { word: at, kind };
        let count = ((h >> 16) & 0x3fff) as usize + 1;
        let vertex = h & 0xC000_FFFF == 0x4000_C600;
        // The existing graphics binding state holds 32 vertex slots. Never accept an unrepresentable count.
        let known = matches!(
            h,
            0x4003_C300
                | 0x4003_E600
                | 0x4004_C200
                | 0x4004_E700
                | 0xC000_B600
                | 0xC000_B800
                | 0x4001_B72A
                | 0x4001_B739
        ) || (vertex && count.is_multiple_of(2) && count <= 64);
        if !known {
            return Err(err(ErrorKind::UnknownHeader));
        }
        let payload = words
            .get(at + 1..)
            .and_then(|tail| tail.get(..count))
            .ok_or_else(|| err(ErrorKind::Truncated))?;
        let packet = match h {
            0x4003_C300 | 0x4003_E600 => {
                if payload[3] != 0 {
                    return Err(err(ErrorKind::InvalidPayload));
                }
                Packet::Draw {
                    header: if h == 0x4003_C300 {
                        DrawHeader::Full
                    } else {
                        DrawHeader::Light
                    },
                    instances: payload[0],
                    vertices: payload[1],
                    first_vertex: payload[2],
                }
            }
            0x4004_C200 | 0x4004_E700 => {
                if payload[4] != 0 {
                    return Err(err(ErrorKind::InvalidPayload));
                }
                Packet::DrawIndexed {
                    header: if h == 0x4004_C200 {
                        DrawHeader::Full
                    } else {
                        DrawHeader::Light
                    },
                    instances: payload[0],
                    first_index: payload[1],
                    indices: payload[2],
                    base_vertex: payload[3] as i32,
                }
            }
            0xC000_B600 => Packet::Topology(
                u8::try_from(payload[0]).map_err(|_| err(ErrorKind::InvalidPayload))?,
            ),
            0xC000_B800 => Packet::Stencil(payload[0]),
            0x4001_B72A | 0x4001_B739 => Packet::Index {
                format: if h == 0x4001_B72A {
                    IndexFormat::U32
                } else {
                    IndexFormat::U16
                },
                address: qword(payload[0], payload[1]),
            },
            _ => Packet::Vertices(
                payload
                    .chunks_exact(2)
                    .map(|pair| {
                        let word = qword(pair[0], pair[1]);
                        Vertex {
                            address: word & 0x0000_FFFF_FFFF_FFFF,
                            stride: (word >> 48) as u16,
                        }
                    })
                    .collect(),
            ),
        };
        result.push(packet);
        at += 1 + count;
    }
    Ok(result)
}

/// Exact fallback arguments supplied by the caller for each decoded packet.
/// A packet alone cannot establish view sizes or the console topology.
pub mod replay;

#[cfg(test)]
mod replay_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_packets_decode_in_recording_order() {
        let words = [
            0xC000_B600,
            4,
            0xC000_B800,
            0x1234,
            0x4001_B72A,
            0x1234_5678,
            0x9,
            0x4003_C600,
            0x10,
            0x0020_0001,
            0x20,
            0x0040_0002,
            0x4003_C300,
            2,
            9,
            7,
            0,
            0x4004_E700,
            3,
            6,
            18,
            (-4i32) as u32,
            0,
        ];
        assert_eq!(
            decode(&words).unwrap(),
            vec![
                Packet::Topology(4),
                Packet::Stencil(0x1234),
                Packet::Index {
                    format: IndexFormat::U32,
                    address: 0x9_1234_5678
                },
                Packet::Vertices(vec![
                    Vertex {
                        address: 0x1_0000_0010,
                        stride: 32
                    },
                    Vertex {
                        address: 0x2_0000_0020,
                        stride: 64
                    }
                ]),
                Packet::Draw {
                    header: DrawHeader::Full,
                    instances: 2,
                    vertices: 9,
                    first_vertex: 7
                },
                Packet::DrawIndexed {
                    header: DrawHeader::Light,
                    instances: 3,
                    first_index: 6,
                    indices: 18,
                    base_vertex: -4
                },
            ]
        );
    }

    #[test]
    fn other_draw_and_index_forms_are_preserved() {
        assert_eq!(
            decode(&[
                0x4001_B739,
                0x1000,
                0,
                0x4003_E600,
                1,
                3,
                0,
                0,
                0x4004_C200,
                1,
                5,
                8,
                7,
                0
            ])
            .unwrap(),
            vec![
                Packet::Index {
                    format: IndexFormat::U16,
                    address: 0x1000
                },
                Packet::Draw {
                    header: DrawHeader::Light,
                    instances: 1,
                    vertices: 3,
                    first_vertex: 0
                },
                Packet::DrawIndexed {
                    header: DrawHeader::Full,
                    instances: 1,
                    first_index: 5,
                    indices: 8,
                    base_vertex: 7
                },
            ]
        );
    }

    #[test]
    fn all_vertex_counts_up_to_the_host_slot_limit_decode() {
        for n in 1..=32u32 {
            let mut words = vec![0x3FFF_C600 + (n << 17)];
            for i in 0..n {
                words.extend([i * 256, 0x0010_0000]);
            }
            let decoded = decode(&words).unwrap();
            let Packet::Vertices(vertices) = &decoded[0] else {
                panic!("not vertices")
            };
            assert_eq!(vertices.len(), n as usize);
            assert_eq!(
                vertices[n as usize - 1],
                Vertex {
                    address: u64::from((n - 1) * 256),
                    stride: 16
                }
            );
        }
        assert!(decode(&[]).unwrap().is_empty());
    }

    #[test]
    fn malformed_headers_and_partial_packets_are_not_accepted() {
        let bad =
            |words: &[u32], word, kind| assert_eq!(decode(words), Err(DecodeError { word, kind }));
        bad(&[0x4003_C300, 1, 2, 3], 0, ErrorKind::Truncated);
        bad(&[0xC000_B600, 4, 0x4001_B72A, 1], 2, ErrorKind::Truncated);
        bad(&[0xC000_B600, 4, 0xDEAD_BEEF], 2, ErrorKind::UnknownHeader);
        bad(&[0x4002_C300, 1, 2, 3], 0, ErrorKind::UnknownHeader);
        bad(&[0x4000_C600, 0], 0, ErrorKind::UnknownHeader);
        bad(&[0x4041_C600], 0, ErrorKind::UnknownHeader); // 33 slots
        bad(&[0x4001_B72B, 0, 0], 0, ErrorKind::UnknownHeader);
    }

    #[test]
    fn undocumented_payloads_fail_closed() {
        for words in [
            &[0xC000_B600, 256][..],
            &[0x4003_C300, 1, 2, 3, 1],
            &[0x4004_C200, 1, 2, 3, 4, 1],
        ] {
            assert_eq!(
                decode(words),
                Err(DecodeError {
                    word: 0,
                    kind: ErrorKind::InvalidPayload
                })
            );
        }
    }
}
