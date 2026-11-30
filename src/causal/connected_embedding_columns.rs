//! Every embedding column `E[:, byte]` gathered once per frozen shared revision, so per-byte
//! loops index a table instead of re-gathering; see CONNECTED.md §Speed notes.

use super::geometry::VOCAB;
use super::shared::{Prefix, Shared};
use anyhow::Result;

/// `table[byte] == shared.embedding_column(byte)` for all 256 bytes (it is that value).
pub(super) fn table(shared: &Shared) -> Result<Vec<Vec<f32>>> {
    (0..VOCAB)
        .map(|byte| shared.embedding_column(byte))
        .collect()
}

impl Shared {
    /// The prefix's E (and conv) gradient; builds the column table only when the conv reads it.
    pub fn add_prefix_gradient_with_conv(
        &self,
        prefix: &Prefix,
        prefix_adjoint: &[f32],
        gradient: &mut [f32],
    ) -> Result<Option<Vec<f32>>> {
        let columns = match prefix.conv_weights {
            Some(_) => table(self)?,
            None => Vec::new(),
        };
        self.add_prefix_gradient_with_table(prefix, prefix_adjoint, gradient, &columns)
    }
}
