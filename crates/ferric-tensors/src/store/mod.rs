//! Streaming and file-backed tensors shared by every correlated method.
//!
//! See `docs/design/tensor-store.md`. In short: a method declares its large
//! tensors as [`StoreWant`]s in its memory plan, [`decide_all`] keeps them in
//! memory when the plan fits and moves them to scratch disk in the method's order
//! when it does not, and the method reads and updates them in panels through
//! [`PanelStore`], identically on either tier.
//!
//! This module is the only place in the workspace that does file IO for tensor
//! data. ferric-integrals' 3-index spill is a client of [`SlabFile`].

// A test aid: which stores a run put off memory.
pub mod trace;

pub mod history;
pub mod os;
pub mod panel;
pub mod panels;
pub mod ragged;
pub mod residency;
pub mod scratch;
pub mod slab_file;
pub mod sparse;
pub mod stream;
pub mod tile_map;

pub use history::{LaneDot, VecHistory};
pub use panel::{PanelStore, Rows};
pub use panels::{Panels, Producer};
pub use ragged::{row_panels, RaggedStore, RowProducer};
pub use residency::{
    decide_all, decide_all_with, decide_tier_dependent, memory_only_notice, move_notice,
    named_settings, placed, set_storage_policy, storage_policy, Residency, StoragePolicy,
    StoreWant, Tier,
};
pub use scratch::{scratch_dir, set_scratch_dir};
pub use slab_file::{Chunk, SlabFile};
pub use sparse::{ColumnRun, PanelRuns, PanelRunsMut, SparsePanels, TileRows};
pub use stream::{stream_panels, Lane};
pub use tile_map::{ColRun, RowExtents, TileMap, Tiling};
