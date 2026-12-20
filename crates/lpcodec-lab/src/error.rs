use core::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LpcodecError {
    TruncatedInput,
    /// Returned by `parse_chunk_directory_prefix` when the caller's initial HTTP `Range` prefix
    /// window is shorter than `header + subchunk_directory`; `needed_bytes` is the exact prefix length required.
    DirectoryPrefixTooShort { needed_bytes: usize },
    InvalidHeader(&'static str),
    InvalidConfig(&'static str),
    ShapeMismatch { expected: usize, actual: usize },
    ElementLimitExceeded { requested: usize, limit: usize },
    UnsupportedDtype,
    /// Stream requires a newer monotonic `LPCodec` reader revision than this software supports.
    UnsupportedRevision { required: u32, supported: u32 },
    /// Stream contains an unknown `must_understand` critical chunk extension block.
    UnsupportedExtension { tag: u8 },
    /// Stream uses a reserved/future wire codepoint not supported by this reader revision.
    UnsupportedFeature(&'static str),
}

impl fmt::Display for LpcodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedInput => write!(f, "truncated bitstream"),
            Self::DirectoryPrefixTooShort { needed_bytes } => write!(
                f,
                "directory prefix too short: need at least {needed_bytes} bytes"
            ),
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape element count mismatch: expected {expected}, got {actual}")
            }
            Self::ElementLimitExceeded { requested, limit } => {
                write!(f, "decoded element count {requested} exceeds limit {limit}")
            }
            Self::UnsupportedDtype => write!(f, "unsupported dtype"),
            Self::UnsupportedRevision {
                required,
                supported,
            } => write!(
                f,
                "unsupported LPCodec format revision {required} (this reader supports up to revision {supported}; upgrade lpcodec)"
            ),
            Self::UnsupportedExtension { tag } => write!(
                f,
                "unsupported critical LPCodec extension block 0x{tag:02x} (upgrade lpcodec)"
            ),
            Self::UnsupportedFeature(msg) => {
                write!(f, "unsupported LPCodec feature ({msg}; upgrade lpcodec)")
            }
        }
    }
}

impl std::error::Error for LpcodecError {}
