//! The torch-to-faer index bridge: signed torch indices, unsigned faer indices.
#![forbid(unsafe_code)]

use crate::error::NativeError;

mod sealed {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// A torch CSR index width and its same-width unsigned faer index.
pub trait TorchIndex: sealed::Sealed + bytemuck::Pod {
    /// The faer index of the same width.
    type Unsigned: faer::Index + bytemuck::Pod;
    /// Whether the entry is below zero.
    fn is_negative(self) -> bool;
}

impl TorchIndex for i32 {
    type Unsigned = u32;
    fn is_negative(self) -> bool {
        self < 0
    }
}

impl TorchIndex for i64 {
    type Unsigned = u64;
    fn is_negative(self) -> bool {
        self < 0
    }
}

/// Zero-copy reinterpretation once every entry is proven non-negative.
///
/// # Errors
/// [`NativeError::NegativeIndex`] at the first negative entry.
pub fn unsigned<'a, I: TorchIndex>(
    what: &'static str,
    s: &'a [I],
) -> Result<&'a [I::Unsigned], NativeError> {
    match s.iter().position(|v| v.is_negative()) {
        Some(position) => Err(NativeError::NegativeIndex { what, position }),
        None => Ok(bytemuck::cast_slice(s)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_negative_entries() {
        assert_eq!(
            unsigned("col", &[0_i32, -1]),
            Err(NativeError::NegativeIndex {
                what: "col",
                position: 1
            })
        );
    }

    #[test]
    fn reinterprets_non_negative_entries() {
        assert_eq!(unsigned("col", &[0_i64, 7]).unwrap(), &[0_u64, 7]);
    }
}
