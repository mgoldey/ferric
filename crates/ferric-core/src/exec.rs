//! How ferric uses the cores. There are two forms and no third:
//!
//! * [`Exec::wide`]: one BLAS call at a time, on every core;
//! * [`Exec::tiles`] (and [`Exec::tiles_into`] for jobs that own their piece of
//!   the output): a list of jobs fixed by the shapes, one BLAS thread each,
//!   results consumed in index order.
//!
//! # What the core count may decide
//!
//! How many tiles run at once, and nothing else. The list of tiles, the order
//! of a sum and a memory refusal are the caller's, from the shapes and the
//! budget ([`WorkerWidth`]). So `tiles` gives the same bits on any number of
//! cores. `wide` does not promise that: OpenBLAS cuts a call among its threads
//! (see "What is reproducible" in [`blas_threads`](crate::blas_threads)).
//!
//! # Regions do not nest
//!
//! A thread is either the *driver* (outside every parallel region) or inside
//! one. Which [`Exec`] a caller takes says what it knows:
//!
//! * [`Exec::driver`]: the caller is the driver. Inside a rayon worker this is
//!   a bug, and a debug assertion says so. A release build then runs the work
//!   on the calling thread.
//! * [`Exec::kernel`]: a kernel that is called from drivers and from tiles.
//!   Inside a region it opens none: the work runs on the calling thread.
//! * [`Exec::until_migrated`]: temporary, see there.
//!
//! Rayon cannot tell the closure given to `ThreadPool::install` from a job of a
//! parallel loop: both run on a worker. Code that moves a whole calculation
//! onto a pool therefore enters it through [`in_pool`], which marks the closure
//! as the driver of that pool.
//!
//! `tiles` inside `wide` is fine: the tiles run at one BLAS thread and the
//! raised count comes back after them.
//!
//! # Several callers at once
//!
//! Any number of threads (Python threads, say) may be drivers at the same time.
//! No lock is held while work runs, so they cannot block each other. They share
//! the rayon pool and OpenBLAS's thread count, which is one per process: a tile
//! can run at the count another caller's `wide` has raised, and the reverse.
//! That costs speed and can move last bits, unless the serial-section count is
//! 1. The count is back at the baseline when the last caller is done.
//!
//! # Windows
//!
//! ferric keeps OpenBLAS at one thread there. `wide` asks
//! [`opt_in_blas_threads`] like everything else, so it then runs its call on
//! one core. Work that must scale there has to be tiles.
//!
//! # Panics
//!
//! A panic in a tile reaches the caller after the running tiles have finished.
//! The BLAS count and the driver mark are restored on the way.

pub mod width;

use crate::blas_threads::{opt_in_blas_threads, with_blas_threads};
use std::cell::Cell;
use std::convert::Infallible;
pub use width::WorkerWidth;

/// What this module has recorded about the current thread.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    /// Nothing: rayon's own thread index decides.
    None,
    /// Runs the closure of [`in_pool`].
    Driver,
    /// Runs a tile.
    Tile,
}

thread_local! {
    static MARK: Cell<Mark> = const { Cell::new(Mark::None) };
}

/// Sets this thread's mark until dropped (a panic included).
struct Marked(Mark);

impl Marked {
    fn set(mark: Mark) -> Self {
        Self(MARK.with(|m| m.replace(mark)))
    }
}

impl Drop for Marked {
    fn drop(&mut self) {
        MARK.with(|m| m.set(self.0));
    }
}

/// Where the current thread is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Outside every parallel region.
    Driver,
    /// In a tile of this module.
    Tile,
    /// On a rayon worker this module did not send there: a job of a plain rayon
    /// loop, or a closure given to `ThreadPool::install`.
    Worker,
}

fn place() -> Place {
    match MARK.with(Cell::get) {
        Mark::Tile => Place::Tile,
        Mark::Driver => Place::Driver,
        Mark::None if rayon::current_thread_index().is_some() => Place::Worker,
        Mark::None => Place::Driver,
    }
}

/// Whether the current thread is outside every parallel region: where a region
/// may be opened.
///
/// Also true in the jobs of a plain rayon loop (`par_iter`) that the driver of an
/// [`in_pool`] pool runs itself: rayon does not say that it took one. The same
/// loop's jobs on the other workers get false. So this may decide where work
/// runs, never what is computed; for a device use [`may_use_device`].
pub fn on_driver() -> bool {
    place() == Place::Driver
}

/// Whether work may go to a device from here: on a driver outside every rayon
/// pool.
///
/// A device rounds differently from the CPU, so this must not follow which
/// worker picked up a job. Inside a pool, [`in_pool`] included, it is always
/// false (see [`on_driver`]).
pub fn may_use_device() -> bool {
    rayon::current_thread_index().is_none() && on_driver()
}

/// Run `f` on `pool` as its driver: `f` may open regions, which run on `pool`.
/// Use this instead of `pool.install` to move a whole calculation onto a pool.
///
/// [`Exec::wide`] stays at one BLAS thread in here: OpenBLAS's threads are not
/// the pool's, so a raised count would add cores the pool was sized to leave
/// alone. Devices are not used in here either ([`may_use_device`]).
pub fn in_pool<R: Send>(pool: &rayon::ThreadPool, f: impl FnOnce() -> R + Send) -> R {
    pool.install(|| {
        let _mark = Marked::set(Mark::Driver);
        f()
    })
}

/// What an [`Exec`] does when it is used inside a rayon worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inside {
    /// A bug: debug assertion.
    Refuse,
    /// Run on the calling thread.
    Inline,
    /// Inline in a tile; fan out on any other worker.
    InlineInTiles,
}

/// The one way to use more than one core (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exec {
    inside: Inside,
}

impl Exec {
    /// For code that runs outside every parallel region.
    pub const fn driver() -> Self {
        Self {
            inside: Inside::Refuse,
        }
    }

    /// For a kernel that is also called from inside tiles, where it runs on the
    /// calling thread.
    pub const fn kernel() -> Self {
        Self {
            inside: Inside::Inline,
        }
    }

    /// TEMPORARY. For a kernel that other crates still call from their own
    /// rayon loops and rely on to fan out there. As [`Exec::kernel`], except
    /// that on a rayon worker outside a tile it opens a nested region, as these
    /// kernels did before this module. Becomes [`Exec::kernel`] when no plain
    /// rayon loop calls the kernel any more.
    pub const fn until_migrated() -> Self {
        Self {
            inside: Inside::InlineInTiles,
        }
    }

    /// Whether this may open a region here.
    fn may_open(self) -> bool {
        match place() {
            Place::Driver => true,
            Place::Tile => false,
            Place::Worker => self.inside == Inside::InlineInTiles,
        }
    }

    /// [`Exec::may_open`], asserting that `form` is not a driver's nested region.
    fn open(self, form: &str) -> bool {
        debug_assert!(
            self.inside != Inside::Refuse || on_driver(),
            "Exec::driver().{form} inside a rayon worker: parallel regions do not nest. Call it \
             outside the region; enter a pool with exec::in_pool, not install; a kernel that also \
             runs inside tiles takes Exec::kernel()"
        );
        self.may_open()
    }

    /// Whether tiles opened here would run more than one at a time. For a
    /// kernel with a cheaper serial route of the same bits. It may choose
    /// between those two, never a width.
    pub fn fans_out(self) -> bool {
        self.may_open() && rayon::current_num_threads() >= 2
    }

    /// Of `n` equal jobs whose own kernels can use every core too, how many to
    /// run as tiles, from the front: whole rounds of the pool, or none when
    /// `width` holds fewer jobs than the pool has threads. Run the rest one at
    /// a time on the driver, each with its own tiles. No core then waits for a
    /// last short round, and nothing nests. Both routes must give a job the
    /// same bits.
    pub fn full_rounds(self, n: usize, width: &WorkerWidth) -> usize {
        let pool = rayon::current_num_threads().max(1);
        if width.width < pool {
            0
        } else {
            n - n % pool
        }
    }

    /// Run `f`, which makes one BLAS or LAPACK call after another, with every
    /// core for each ([`opt_in_blas_threads`]). Inside a tile `f` runs at the
    /// tile's one thread.
    pub fn wide<R>(self, f: impl FnOnce() -> R) -> R {
        self.open("wide");
        if place() == Place::Tile {
            // The count is the process's: a tile must not touch it.
            return f();
        }
        // 1 on any other rayon worker.
        with_blas_threads(opt_in_blas_threads(), f)
    }

    /// Run `task(i)` for `i` in `0..n` as tiles and hand the results to
    /// `consume(i, result)` in ascending `i`, on the calling thread.
    ///
    /// `width` bounds the memory: at most `width.width` results are running or
    /// waiting at once, so its `per_worker_bytes` must count a tile's scratch
    /// and its result. [`WorkerWidth::UNBOUNDED`] is for results that are small
    /// even `n` at a time. `what` names the loop when the budget leaves room
    /// for one tile only.
    pub fn tiles<T: Send>(
        self,
        what: &'static str,
        n: usize,
        width: WorkerWidth,
        task: impl Fn(usize) -> T + Sync + Send,
        consume: impl FnMut(usize, T),
    ) {
        let done: Result<(), Infallible> =
            self.try_tiles(what, n, width, || (), |_, i| Ok(task(i)), consume);
        match done {
            Ok(()) => (),
            Err(never) => match never {},
        }
    }

    /// [`Exec::tiles`] for tasks that can fail and that reuse scratch from
    /// `init`, which must not influence a result. A failure ends the run;
    /// `consume` has then seen a prefix of the results.
    pub fn try_tiles<S, T: Send, E: Send>(
        self,
        what: &'static str,
        n: usize,
        width: WorkerWidth,
        init: impl Fn() -> S + Sync + Send,
        task: impl Fn(&mut S, usize) -> Result<T, E> + Sync + Send,
        mut consume: impl FnMut(usize, T),
    ) -> Result<(), E> {
        if !self.open("tiles") {
            let mut scratch = init();
            for i in 0..n {
                consume(i, task(&mut scratch, i)?);
            }
            return Ok(());
        }
        let wave = width.held_wave(what, n);
        with_blas_threads(1, || {
            width::try_ordered_waves(
                n,
                wave,
                init,
                |scratch: &mut S, i: usize| {
                    let _mark = Marked::set(Mark::Tile);
                    task(scratch, i)
                },
                consume,
            )
        })
    }

    /// Run `f` over `jobs` as tiles. Each job owns its piece of the output, so
    /// there is nothing to consume and no order to keep.
    pub fn tiles_into<I: Send>(self, jobs: Vec<I>, f: impl Fn(I) + Sync + Send) {
        let done: Result<(), Infallible> = self.try_tiles_into(jobs, |job| {
            f(job);
            Ok(())
        });
        match done {
            Ok(()) => (),
            Err(never) => match never {},
        }
    }

    /// [`Exec::tiles_into`] for jobs that can fail.
    pub fn try_tiles_into<I: Send, E: Send>(
        self,
        jobs: Vec<I>,
        f: impl Fn(I) -> Result<(), E> + Sync + Send,
    ) -> Result<(), E> {
        if !self.open("tiles") {
            return jobs.into_iter().try_for_each(f);
        }
        with_blas_threads(1, || {
            width::tile_waves(
                jobs,
                usize::MAX,
                || (),
                |_: &mut (), job: I| {
                    let _mark = Marked::set(Mark::Tile);
                    f(job)
                },
            )
        })
    }
}
