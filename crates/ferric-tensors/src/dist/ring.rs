//! Visiting every rank's panels without holding them all.

use super::{DistPanels, Driver, Layout, Section, MAX_MESSAGE_ELEMS};
use ferric_core::FerricError;
use ndarray::ArrayView2;

/// One message of a rank's ring turn: elements `[lo, hi)` of panel `panel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Message {
    panel: usize,
    lo: usize,
    hi: usize,
}

/// Panel `k` of `rank`'s section.
fn panel_section(layout: &Layout, rank: usize, k: usize) -> Section {
    let (all, step) = (layout.sections[rank], layout.local_panel_rows(rank));
    let r0 = all.rows.0 + k * step;
    Section::new((r0, (r0 + step).min(all.rows.1)), all.cols)
}

/// The messages that carry `rank`'s section: one per panel, or several where
/// a panel has more than `max_elems` elements.
fn messages(layout: &Layout, rank: usize, max_elems: usize) -> Vec<Message> {
    let rows = layout.sections[rank].nrows();
    let mut out = Vec::new();
    for panel in 0..rows.div_ceil(layout.local_panel_rows(rank)) {
        let len = panel_section(layout, rank, panel).len();
        let mut lo = 0;
        loop {
            let hi = (lo + max_elems.max(1)).min(len);
            out.push(Message { panel, lo, hi });
            if hi == len {
                break;
            }
            lo = hi;
        }
    }
    out
}

/// Send message `m` of this rank's panels to `to` (`None`: nothing to send) and
/// return what arrives. The outer error is the exchange's own, on every rank;
/// a panel this rank could not read is returned beside the received values,
/// after taking part with an empty message.
fn turn(
    driver: &Driver<'_>,
    panels: &mut DistPanels<'_>,
    m: Option<&Message>,
    to: usize,
    buf: &mut Vec<f64>,
) -> Result<(Vec<f64>, Option<FerricError>), FerricError> {
    let Some(m) = m else {
        return Ok((driver.shift(&[], None)?, None));
    };
    let sent = panels.local.with_panel(m.panel, buf, |_, v| {
        // Panels are row-major runs of whole rows: always one slice.
        v.as_slice()
            .and_then(|x| x.get(m.lo..m.hi))
            .map(|x| driver.shift(x, Some(to)))
    });
    let failed = match sent {
        Ok(Some(got)) => return Ok((got?, None)),
        Ok(None) => FerricError::General(format!("ring panel {} has the wrong shape", m.panel)),
        Err(e) => e,
    };
    Ok((driver.shift(&[], None)?, Some(failed)))
}

/// The whole panel of `len` elements once its last message is in, else `None`
/// with `got` kept in `parts`. A panel of one message is not copied.
fn assemble(parts: &mut Vec<f64>, got: Vec<f64>, m: Message, len: usize) -> Option<Vec<f64>> {
    if m.lo == 0 {
        if m.hi == len {
            return Some(got);
        }
        *parts = Vec::with_capacity(len);
    }
    parts.extend_from_slice(&got);
    (m.hi == len).then(|| std::mem::take(parts))
}

/// Call `visit(owner, section, panel)` on this rank's own panels and then on
/// those of ranks `rank + 1`, `rank + 2`, ... (wrapping around), each rank's
/// panels in order. Empty sections are not visited. Collective.
///
/// `sends(owner, visitor)` says whether `visitor` needs `owner`'s panels; it
/// must be the same function on every rank. Beside its own section a rank
/// holds one panel of another rank at a time, or, for a panel over
/// [`MAX_MESSAGE_ELEMS`], that panel and one message.
///
/// The steps are in lockstep: each waits for the slowest visitor of the one
/// before. An error from `visit`, or a panel that cannot be read, is an error
/// on every rank after the last step, by one vote named `what`.
pub fn ring(
    driver: &Driver<'_>,
    what: &str,
    panels: &mut DistPanels<'_>,
    sends: impl Fn(usize, usize) -> bool,
    visit: impl FnMut(usize, Section, ArrayView2<'_, f64>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    ring_capped(driver, what, panels, MAX_MESSAGE_ELEMS, (sends, visit))
}

/// [`ring`] with messages of at most `max_elems` elements.
pub(super) fn ring_capped<S, V>(
    driver: &Driver<'_>,
    what: &str,
    panels: &mut DistPanels<'_>,
    max_elems: usize,
    (sends, mut visit): (S, V),
) -> Result<(), FerricError>
where
    S: Fn(usize, usize) -> bool,
    V: FnMut(usize, Section, ArrayView2<'_, f64>) -> Result<(), FerricError>,
{
    let (me, size) = (driver.rank(), driver.size());
    let layout = panels.layout.clone();
    if layout.sections.len() != size {
        return Err(FerricError::General(format!(
            "{what}: a layout for {} ranks on {size}",
            layout.sections.len()
        )));
    }
    // The first local failure: recorded, because the other ranks are still in
    // the ring.
    let here = panels.section();
    let mut bad = None;
    if !here.is_empty() {
        bad = panels
            .local
            .for_each_panel(|r0, v| {
                let rows = (here.rows.0 + r0, here.rows.0 + r0 + v.nrows());
                visit(me, Section::new(rows, here.cols), v)
            })
            .err();
    }
    let msgs: Vec<Vec<Message>> = (0..size).map(|r| messages(&layout, r, max_elems)).collect();
    let mut buf = Vec::new();
    for k in 1..size {
        let (to, from) = ((me + size - k) % size, (me + k) % size);
        let turns = (0..size)
            .filter(|&s| sends(s, (s + size - k) % size))
            .map(|s| msgs[s].len())
            .max()
            .unwrap_or(0)
            .max(1);
        let mine: &[Message] = if sends(me, to) { &msgs[me] } else { &[] };
        let theirs: &[Message] = if sends(from, me) { &msgs[from] } else { &[] };
        // The panel being assembled when it comes in several messages.
        let mut parts: Vec<f64> = Vec::new();
        for t in 0..turns {
            let (got, failed) = turn(driver, panels, mine.get(t), to, &mut buf)?;
            bad = bad.or(failed);
            let Some(m) = theirs.get(t) else { continue };
            if got.len() != m.hi - m.lo {
                bad.get_or_insert_with(|| {
                    FerricError::General(format!(
                        "{what}: rank {from} sent {} values, expected {}",
                        got.len(),
                        m.hi - m.lo
                    ))
                });
            }
            let sec = panel_section(&layout, from, m.panel);
            if bad.is_some() || sec.is_empty() {
                continue;
            }
            let Some(whole) = assemble(&mut parts, got, *m, sec.len()) else {
                continue;
            };
            bad = ArrayView2::from_shape((sec.nrows(), sec.ncols()), &whole)
                .map_err(|e| FerricError::General(format!("{what}: {e}")))
                .and_then(|v| visit(from, sec, v))
                .err();
        }
    }
    driver.agree(bad.map_or(Ok(()), Err), what)
}
