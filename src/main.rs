//! Pure-Rust MP4 shuffler (no FFmpeg, no re-encoding, no external crates).
//!
//! The file is cut at keyframes into chunks of about the requested length, the
//! chunks are shuffled so that none stays in its original position, and a new
//! MP4 is written: the original compressed samples are copied byte-for-byte
//! into a new `mdat`, and the sample tables in `moov` are rebuilt to match.
//!
//! Supported input: ordinary (non-fragmented) MP4/MOV files with one video
//! track and optional audio tracks (H.264/HEVC + AAC and similar), and
//! Matroska files (MKV/WebM) holding H.264, H.265, AV1 or VP9 video with AAC,
//! MP3, AC-3, Opus or FLAC audio. An MKV is not re-encoded either: its frames
//! are copied as they are.
//!
//! A Matroska input is written back as Matroska (`1.mkv`): every audio track is
//! kept, whatever its codec (E-AC-3, DTS, TrueHD, Vorbis ... included). Giving
//! an output name that ends in `.mp4` converts it to MP4 instead; an MP4 can
//! only hold the codecs listed above, and only the first audio track is kept,
//! so a movie with several languages stays in the language listed as track 1.
//!
//! A whole folder can be given instead of a single video. Every video in it
//! and in all the folders inside it, however deep (.mp4 .m4v .mov .mkv .webm, in
//! natural name order), is first joined end to end into one long video, again
//! without re-encoding, and that combined video is then cut, shuffled and
//! written as one file. The videos should share their codec settings; see
//! `shuffle_folder` for what happens when they do not.
//!
//! Folders that Windows marks as Hidden (and folders whose name starts with a
//! dot) are not searched. Before anything is shuffled every video is checked;
//! if some cannot be read, nothing is shuffled and a text file listing all of
//! them is written to the output folder, so they can be fixed in one go instead
//! of one at a time. The same kind of list (`<folder name>_files_to_fix.txt`) is
//! written when a later step fails because of particular videos: FFmpeg cannot
//! convert them, some have sound and some do not, or a file turns out to be
//! damaged while the videos are joined and shuffled.
//!
//! Videos in a folder that are smaller than 1920x1080 are first placed, at their
//! own size and without any upscaling, in the middle of a 1920x1080 black frame
//! (the one place where a video is re-encoded: it needs FFmpeg), so the picture
//! size never changes inside the result and a player does not start the picture
//! over at a join. Videos a player has to turn (filmed upright on a phone) are
//! placed upright in that frame as well, unless all videos are turned alike.
//!
//! "Smooth joins" re-encodes every video first (with FFmpeg), all to exactly the
//! same format and with new keyframes at sharp pictures. It takes longer, but a
//! player notices nothing at the joins and no chunk starts with a blurry picture.
//!
//! Chunks are cut only at keyframes, so their real length follows the video's
//! keyframe spacing; the cut closest to the asked length is used, and the real
//! lengths are reported. For H.264 and H.265 only keyframes a decoder can start
//! from are used, and the sound of every chunk is laid down without gaps or
//! overlaps, so playback does not stutter at the joins.
//!
//! On Windows this builds a small window application: pick the video (or a
//! whole folder of videos), type the chunk length in seconds, pick the output
//! folder and press Shuffle. On other platforms it stays the command-line tool.

// No console window for the Windows application.
#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::collections::HashSet;
use std::env;
use std::error::Error;
#[cfg(not(windows))]
use std::ffi::OsString;
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type BoxError = Box<dyn Error>;
type AppResult<T> = std::result::Result<T, BoxError>;
type FourCC = [u8; 4];

thread_local! {
    /// Things worth telling the person after a run (for example how long the
    /// chunks really turned out). The window shows them when it is done; the
    /// command-line version prints them as they happen.
    static REPORT: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn report(note: String) {
    REPORT.with(|list| {
        let mut list = list.borrow_mut();
        if !list.contains(&note) {
            list.push(note);
        }
    });
}

fn take_report() -> Vec<String> {
    REPORT.with(|list| std::mem::take(&mut *list.borrow_mut()))
}

/// The link between a run and whoever started it: what the run is doing right
/// now, and the wish to stop it. The window keeps one end, the thread that does
/// the work the other.
#[derive(Default)]
struct Job {
    cancel: AtomicBool,
    progress: Mutex<String>,
}

impl Job {
    #[allow(dead_code)] // only the Windows window can cancel a run
    fn cancel(&self) {
        self.cancel.store(true, AtomicOrdering::Relaxed);
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.load(AtomicOrdering::Relaxed)
    }

    #[allow(dead_code)] // only shown by the Windows window
    fn progress(&self) -> String {
        self.progress.lock().map(|text| text.clone()).unwrap_or_default()
    }
}

thread_local! {
    /// The job this thread is working on.
    static JOB: std::cell::RefCell<Arc<Job>> = std::cell::RefCell::new(Arc::default());
}

#[allow(dead_code)] // the command-line version keeps the default job
fn set_job(job: Arc<Job>) {
    JOB.with(|current| *current.borrow_mut() = job);
}

fn set_progress(text: String) {
    JOB.with(|job| {
        if let Ok(mut progress) = job.borrow().progress.lock() {
            *progress = text;
        }
    });
}

fn is_cancelled() -> bool {
    JOB.with(|job| job.borrow().is_cancelled())
}

/// Called in every long loop: stops the run with `Cancelled` once asked to.
fn check_cancelled() -> AppResult<()> {
    if is_cancelled() {
        Err(BoxError::from(Cancelled))
    } else {
        Ok(())
    }
}

/// The error of a run that was stopped on purpose.
#[derive(Debug)]
struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Cancelled.")
    }
}

impl Error for Cancelled {}

const CORRUPT: &str = "This file is damaged or uses an MP4 layout this tool does not support.";
const MAX_SAMPLES: usize = 50_000_000;
const MAX_MOOV_BYTES: u64 = 1 << 31;
const MAX_BOX_DEPTH: usize = 16;

#[cfg(not(windows))]
const USAGE: &str = "\
Pure-Rust MP4 shuffler (no FFmpeg, no re-encoding)

Cuts an MP4 or MKV video at keyframes into chunks of about the requested
length, shuffles the chunks so that no chunk stays in its original position,
and writes a new file: MP4 stays MP4, MKV/WebM stays MKV/WebM (all audio tracks
are kept).

Give a FOLDER instead of a video and every video inside it and inside all the
folders below it (.mp4 .m4v .mov .mkv .webm) is first joined end to end into
one long video, in natural name order (2 before 10), and that combined video
is then shuffled. Videos smaller than 1920x1080 are first placed, at their own
size (no upscaling), in the middle of a 1920x1080 black frame (this re-encodes
them and needs FFmpeg: ffmpeg.exe next to this program, or on the PATH),
because a player starts the picture over every time the picture size changes.
Videos filmed upright are placed upright in that frame too, unless all of them
are turned the same way and equally big. Use --keep-sizes to skip that.

Folders marked Hidden in Windows (and folders whose name starts with a dot) are
not searched. Before anything is shuffled every video is checked: if some cannot
be read, nothing is shuffled and a text file listing all of them
(<folder name>_files_to_fix.txt) is written to the output folder. The same list is
written if a later step fails because of particular videos (FFmpeg cannot convert
them, some have sound and some do not, a file is damaged while joining).

USAGE:
    pureshuffler [OPTIONS] [INPUT]

ARGS:
    INPUT    Video to shuffle (MP4/MOV or MKV/WebM), or a folder of videos
             to combine and shuffle (default: 0.mp4 or 0.mkv in the current
             folder, or next to this program)

OPTIONS:
    -c, --chunk <SECONDS>   Wanted chunk length in seconds (default: 3).
                            Cuts can only land on keyframes, so real chunk
                            lengths follow the video's keyframe spacing (the
                            keyframe closest to the wanted length is used,
                            and the real lengths are printed).
    -o, --output <FILE>     Output file (default: 1.mp4 or 1.mkv next to the
                            input). An MKV/WebM input can also be written as
                            .mp4, but then only audio that fits into an MP4
                            (AAC, MP3, AC-3, Opus, FLAC) is kept.
                            For a folder input this can also be a folder to
                            save into; the default is the folder that holds
                            the input folder, and the file is named
                            <folder name>_shuffled.mp4 (or .mkv).
    -s, --seed <NUMBER>     Fixed random seed, for a repeatable shuffle
        --keep-sizes        Folder input only: do not put videos smaller than
                            1080p into a 1920x1080 black frame (see above)
        --smooth            Smooth joins: re-encode everything to one format and
                            cut where the picture is sharp (slower, needs FFmpeg)
        --no-pause          Do not wait for Enter before exiting (Windows only)
    -h, --help              Show this help";

// ---------------------------------------------------------------------------
// Random numbers (std only)
// ---------------------------------------------------------------------------

/// SplitMix64: tiny, fast and statistically solid for shuffling.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n` (`n` must be > 0), without modulo bias.
    fn below(&mut self, n: u64) -> u64 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return value % n;
            }
        }
    }
}

/// Seed from the OS-randomised hasher keys mixed with the clock and process id.
fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(nanos);
    hasher.write_u32(process::id());
    hasher.finish()
}

/// Shuffle with no item left in its original position (Sattolo's algorithm:
/// a single random cycle, so every element moves).
fn shuffle_segments<T>(mut items: Vec<T>, seed: Option<u64>) -> AppResult<Vec<T>> {
    if items.len() < 2 {
        return Err("Need at least two chunks to shuffle.".into());
    }
    let mut rng = SplitMix64::new(seed.unwrap_or_else(random_seed));
    for index in (1..items.len()).rev() {
        let other = rng.below(index as u64) as usize;
        items.swap(index, other);
    }
    Ok(items)
}

// ---------------------------------------------------------------------------
// Path helpers
// ---------------------------------------------------------------------------

/// Make a path absolute and lexically clean without touching the file system
/// (and without producing Windows `\\?\` verbatim paths).
fn absolutize(path: &Path) -> io::Result<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let mut cleaned = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    Ok(cleaned)
}

/// True if both paths point at the same file (also through symlinks / case).
fn same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

#[cfg(not(windows))]
fn exe_dir() -> Option<PathBuf> {
    env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

/// `0.mp4` or `0.mkv` in the current folder, else next to the program, else
/// `0.mp4` (so the "Video not found" message names a sensible path).
#[cfg(not(windows))]
fn default_input() -> PathBuf {
    const NAMES: [&str; 2] = ["0.mp4", "0.mkv"];
    for name in NAMES {
        let in_cwd = PathBuf::from(name);
        if in_cwd.is_file() {
            return in_cwd;
        }
    }
    if let Some(dir) = exe_dir() {
        for name in NAMES {
            let beside_exe = dir.join(name);
            if beside_exe.is_file() {
                return beside_exe;
            }
        }
    }
    PathBuf::from(NAMES[0])
}

// ---------------------------------------------------------------------------
// Byte helpers
// ---------------------------------------------------------------------------

fn slice_at(data: &[u8], pos: usize, len: usize) -> AppResult<&[u8]> {
    let end = pos.checked_add(len).ok_or(CORRUPT)?;
    Ok(data.get(pos..end).ok_or(CORRUPT)?)
}

fn u32_at(data: &[u8], pos: usize) -> AppResult<u32> {
    let b = slice_at(data, pos, 4)?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(data: &[u8], pos: usize) -> AppResult<u64> {
    let b = slice_at(data, pos, 8)?;
    Ok(u64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

// ---------------------------------------------------------------------------
// MP4 box tree (only the containers we need to look into are parsed)
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Body {
    Leaf(Vec<u8>),
    Container(Vec<Mp4Box>),
}

#[derive(Clone)]
struct Mp4Box {
    typ: FourCC,
    body: Body,
}

impl Mp4Box {
    fn leaf(typ: &FourCC, body: Vec<u8>) -> Self {
        Mp4Box {
            typ: *typ,
            body: Body::Leaf(body),
        }
    }
}

fn is_container(typ: &FourCC) -> bool {
    matches!(typ, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl")
}

/// Parse a run of sibling boxes. Containers are parsed recursively, every other
/// box is kept as an opaque byte blob (so it can be copied back unchanged).
fn parse_boxes(data: &[u8], depth: usize) -> AppResult<Vec<Mp4Box>> {
    if depth > MAX_BOX_DEPTH {
        return Err(CORRUPT.into());
    }
    let mut boxes = Vec::new();
    let mut pos = 0usize;
    while data.len() - pos >= 8 {
        let size32 = u32_at(data, pos)? as u64;
        let typ: FourCC = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let remaining = (data.len() - pos) as u64;
        let (header_len, size) = match size32 {
            1 => (16u64, u64_at(data, pos + 8)?),
            0 => (8u64, remaining),
            n => (8u64, n),
        };
        if size < header_len || size > remaining {
            return Err(CORRUPT.into());
        }
        let body_bytes = &data[pos + header_len as usize..pos + size as usize];
        let body = if is_container(&typ) {
            Body::Container(parse_boxes(body_bytes, depth + 1)?)
        } else {
            Body::Leaf(body_bytes.to_vec())
        };
        boxes.push(Mp4Box { typ, body });
        pos += size as usize;
    }
    Ok(boxes)
}

fn write_box(out: &mut Vec<u8>, b: &Mp4Box) -> AppResult<()> {
    let start = out.len();
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&b.typ);
    match &b.body {
        Body::Leaf(bytes) => out.extend_from_slice(bytes),
        Body::Container(children) => {
            for child in children {
                write_box(out, child)?;
            }
        }
    }
    let size = u32::try_from(out.len() - start)
        .map_err(|_| BoxError::from("An MP4 header box became too large to write."))?;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
    Ok(())
}

fn find_box<'a>(boxes: &'a [Mp4Box], typ: &FourCC) -> Option<&'a Mp4Box> {
    boxes.iter().find(|b| &b.typ == typ)
}

fn find_leaf<'a>(boxes: &'a [Mp4Box], typ: &FourCC) -> Option<&'a [u8]> {
    match find_box(boxes, typ) {
        Some(Mp4Box {
            body: Body::Leaf(bytes),
            ..
        }) => Some(bytes.as_slice()),
        _ => None,
    }
}

fn find_children<'a>(boxes: &'a [Mp4Box], typ: &FourCC) -> Option<&'a [Mp4Box]> {
    match find_box(boxes, typ) {
        Some(Mp4Box {
            body: Body::Container(kids),
            ..
        }) => Some(kids.as_slice()),
        _ => None,
    }
}

/// Replace the children of the first `stbl` found (searching containers).
fn replace_stbl(boxes: &mut [Mp4Box], replacement: &mut Option<Vec<Mp4Box>>) -> bool {
    for b in boxes.iter_mut() {
        if &b.typ == b"stbl" {
            return match replacement.take() {
                Some(children) => {
                    b.body = Body::Container(children);
                    true
                }
                None => false,
            };
        }
        if let Body::Container(children) = &mut b.body {
            if replace_stbl(children, replacement) {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Tracks and sample tables
// ---------------------------------------------------------------------------

struct Sample {
    offset: u64,
    size: u32,
    dur: u32,
    cts: u32,
    sync: bool,
    desc: u32,
}

struct Track {
    /// Position of this `trak` among the children of `moov`.
    index: usize,
    timescale: u32,
    stsd: Vec<u8>,
    has_ctts: bool,
    ctts_header: [u8; 4],
    has_stss: bool,
    samples: Vec<Sample>,
    /// Decode time of every sample, in track timescale units.
    dts: Vec<u64>,
}

fn handler_of(trak: &[Mp4Box]) -> Option<FourCC> {
    let mdia = find_children(trak, b"mdia")?;
    let hdlr = find_leaf(mdia, b"hdlr")?;
    let bytes = hdlr.get(8..12)?;
    Some([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn parse_track(trak: &[Mp4Box], index: usize) -> AppResult<Track> {
    let mdia = find_children(trak, b"mdia").ok_or(CORRUPT)?;
    let mdhd = find_leaf(mdia, b"mdhd").ok_or(CORRUPT)?;
    let mdhd_version = *mdhd.first().ok_or(CORRUPT)?;
    let timescale = u32_at(mdhd, if mdhd_version == 1 { 20 } else { 12 })?;
    if timescale == 0 {
        return Err(CORRUPT.into());
    }
    let minf = find_children(mdia, b"minf").ok_or(CORRUPT)?;
    let stbl = find_children(minf, b"stbl").ok_or(CORRUPT)?;
    let stsd = find_leaf(stbl, b"stsd").ok_or(CORRUPT)?.to_vec();

    // Sample sizes.
    let stsz = find_leaf(stbl, b"stsz")
        .ok_or("This file has no standard sample size table (stz2 is not supported).")?;
    let fixed_size = u32_at(stsz, 4)?;
    let count = u32_at(stsz, 8)? as usize;
    if count > MAX_SAMPLES {
        return Err(CORRUPT.into());
    }
    let mut sizes: Vec<u32> = Vec::new();
    for i in 0..count {
        sizes.push(if fixed_size != 0 {
            fixed_size
        } else {
            u32_at(stsz, 12 + 4 * i)?
        });
    }

    // Sample durations.
    let stts = find_leaf(stbl, b"stts").ok_or(CORRUPT)?;
    let stts_entries = u32_at(stts, 4)? as usize;
    let mut durations: Vec<u32> = Vec::new();
    for i in 0..stts_entries {
        let run = u32_at(stts, 8 + 8 * i)? as usize;
        let delta = u32_at(stts, 12 + 8 * i)?;
        if durations.len() + run > count {
            return Err(CORRUPT.into());
        }
        durations.extend(std::iter::repeat(delta).take(run));
    }
    if durations.len() != count {
        return Err(CORRUPT.into());
    }

    // Composition offsets (optional; kept as raw 32-bit values so both signed
    // and unsigned versions of the box are preserved exactly).
    let mut ctts_values: Vec<u32> = Vec::new();
    let mut ctts_header = [0u8; 4];
    let has_ctts = match find_leaf(stbl, b"ctts") {
        Some(ctts) => {
            let header = slice_at(ctts, 0, 4)?;
            ctts_header = [header[0], header[1], header[2], header[3]];
            let entries = u32_at(ctts, 4)? as usize;
            for i in 0..entries {
                let run = u32_at(ctts, 8 + 8 * i)? as usize;
                let offset = u32_at(ctts, 12 + 8 * i)?;
                if ctts_values.len() + run > count {
                    return Err(CORRUPT.into());
                }
                ctts_values.extend(std::iter::repeat(offset).take(run));
            }
            if ctts_values.len() != count {
                return Err(CORRUPT.into());
            }
            true
        }
        None => false,
    };

    // Sync samples (keyframes). No stss box means every sample is a sync sample.
    let mut sync = vec![true; count];
    let has_stss = match find_leaf(stbl, b"stss") {
        Some(stss) => {
            sync = vec![false; count];
            let entries = u32_at(stss, 4)? as usize;
            for i in 0..entries {
                let number = u32_at(stss, 8 + 4 * i)? as usize;
                if number >= 1 && number <= count {
                    sync[number - 1] = true;
                }
            }
            true
        }
        None => false,
    };

    // Sample-to-chunk map and chunk offsets.
    let stsc = find_leaf(stbl, b"stsc").ok_or(CORRUPT)?;
    let stsc_entries = u32_at(stsc, 4)? as usize;
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    for i in 0..stsc_entries {
        runs.push((
            u32_at(stsc, 8 + 12 * i)?,
            u32_at(stsc, 12 + 12 * i)?,
            u32_at(stsc, 16 + 12 * i)?,
        ));
    }

    let chunk_offsets: Vec<u64> = if let Some(stco) = find_leaf(stbl, b"stco") {
        let n = u32_at(stco, 4)? as usize;
        let mut offsets = Vec::new();
        for i in 0..n {
            offsets.push(u32_at(stco, 8 + 4 * i)? as u64);
        }
        offsets
    } else if let Some(co64) = find_leaf(stbl, b"co64") {
        let n = u32_at(co64, 4)? as usize;
        let mut offsets = Vec::new();
        for i in 0..n {
            offsets.push(u64_at(co64, 8 + 8 * i)?);
        }
        offsets
    } else {
        return Err(CORRUPT.into());
    };

    // Absolute file offset of every sample.
    let mut samples: Vec<Sample> = Vec::new();
    let mut run_index = 0usize;
    'chunks: for (chunk_index, &chunk_offset) in chunk_offsets.iter().enumerate() {
        let chunk_number = chunk_index as u64 + 1;
        while run_index + 1 < runs.len() && (runs[run_index + 1].0 as u64) <= chunk_number {
            run_index += 1;
        }
        let (_, per_chunk, desc) = *runs.get(run_index).ok_or(CORRUPT)?;
        let mut offset = chunk_offset;
        for _ in 0..per_chunk {
            let k = samples.len();
            if k >= count {
                break 'chunks;
            }
            samples.push(Sample {
                offset,
                size: sizes[k],
                dur: durations[k],
                cts: if has_ctts { ctts_values[k] } else { 0 },
                sync: sync[k],
                desc,
            });
            offset += sizes[k] as u64;
        }
    }
    if samples.len() != count {
        return Err(CORRUPT.into());
    }

    let mut dts = Vec::with_capacity(count);
    let mut clock = 0u64;
    for sample in &samples {
        dts.push(clock);
        clock += sample.dur as u64;
    }

    Ok(Track {
        index,
        timescale,
        stsd,
        has_ctts,
        ctts_header,
        has_stss,
        samples,
        dts,
    })
}

// ---------------------------------------------------------------------------
// Cutting into chunks
// ---------------------------------------------------------------------------

/// Sample indices (in the video track) where chunks 1, 2, ... begin.
///
/// A cut can only land on a keyframe. Starting from the previous cut, the next
/// one is the allowed keyframe whose time is closest to "previous cut + chunk
/// length" (when two are equally close, the later one). Measuring from the
/// previous cut instead of from a fixed grid keeps the chunks the same length
/// whenever the keyframes are evenly spaced, and it no longer always rounds up.
/// `allowed` (one flag per video sample) can rule out keyframes a decoder
/// cannot cleanly start from.
fn video_bounds(video: &Track, chunk: f64, allowed: Option<&[bool]>) -> Vec<usize> {
    let count = video.samples.len();
    if count < 2 {
        return Vec::new();
    }
    let timescale = video.timescale as f64;
    let at = |i: usize| video.dts[i] as f64 / timescale;
    let end = at(count - 1) + video.samples[count - 1].dur as f64 / timescale;
    let cuts: Vec<usize> = (1..count)
        .filter(|&i| {
            video.samples[i].sync && allowed.map_or(true, |mask| mask.get(i).copied().unwrap_or(true))
        })
        .collect();

    let mut bounds = Vec::new();
    let mut from = at(0);
    let mut next = 0usize;
    loop {
        while next < cuts.len() && at(cuts[next]) <= from {
            next += 1;
        }
        if next >= cuts.len() {
            break;
        }
        let target = from + chunk;
        let mut after = next;
        while after < cuts.len() && at(cuts[after]) < target {
            after += 1;
        }
        let pick = if after == next {
            next
        } else if after == cuts.len() {
            after - 1
        } else if target - at(cuts[after - 1]) < at(cuts[after]) - target {
            after - 1
        } else {
            after
        };
        let time = at(cuts[pick]);
        // Do not leave a sliver at the very end: it would be a chunk far
        // shorter than asked, so the last chunk simply runs a little longer.
        if end - time < chunk / 2.0 {
            break;
        }
        bounds.push(cuts[pick]);
        from = time;
        next = pick + 1;
    }
    bounds
}

/// Index of the sample of `track` closest in time to a video cut point.
fn cut_index(track: &Track, video_timescale: u32, video_dts: u64) -> usize {
    let vts = video_timescale as u128;
    let target = (video_dts as u128) * (track.timescale as u128);
    let idx = track.dts.partition_point(|&d| (d as u128) * vts < target);
    if idx == 0 || idx >= track.dts.len() {
        return idx;
    }
    let below = target - (track.dts[idx - 1] as u128) * vts;
    let above = (track.dts[idx] as u128) * vts - target;
    if below < above {
        idx - 1
    } else {
        idx
    }
}

struct Plan {
    /// `ranges[track][segment]` = half-open range of sample indices.
    ranges: Vec<Vec<(usize, usize)>>,
    /// How many pictures right after the keyframe a segment starts with are
    /// shown before that keyframe. They need pictures from the segment before,
    /// so they cannot be decoded after a shuffle and are left out.
    leading: Vec<usize>,
    segments: usize,
}

impl Plan {
    /// The samples of a segment that go into an MP4: all of its range except
    /// the leading pictures.
    fn samples(&self, track: usize, segment: usize) -> impl Iterator<Item = usize> {
        let (s, e) = self.ranges[track][segment];
        let skip = if track == 0 { self.leading[segment] } else { 0 };
        (s..e.min(s + 1)).chain((s + 1 + skip).min(e)..e)
    }

    /// How long the left out leading pictures of a segment are (video ticks).
    fn leading_ticks(&self, video: &Track, segment: usize) -> u64 {
        let first = self.ranges[0][segment].0 + 1;
        video.samples[first..first + self.leading[segment]]
            .iter()
            .map(|x| x.dur as u64)
            .sum()
    }
}

/// How many samples directly after the keyframe `start` are shown before it.
fn leading_pictures(video: &Track, start: usize, end: usize) -> usize {
    // Files exist that store negative offsets in the unsigned version of the
    // box, so the values are always read as signed.
    let shown = |k: usize| video.dts[k] as i64 + video.samples[k].cts as i32 as i64;
    (start + 1..end)
        .take_while(|&k| shown(k) < shown(start))
        .count()
}

/// `tracks[0]` must be the video track. `allowed` can limit which video samples
/// may start a chunk (see `video_bounds`).
fn plan_segments(tracks: &[Track], chunk: f64, allowed: Option<&[bool]>) -> Plan {
    let video = &tracks[0];
    let mut starts = vec![0usize];
    starts.extend(video_bounds(video, chunk, allowed));
    let segments = starts.len();
    let end_of = |seg: usize| starts.get(seg + 1).copied().unwrap_or(video.samples.len());

    let mut plan = Plan {
        ranges: vec![(0..segments).map(|seg| (starts[seg], end_of(seg))).collect()],
        leading: (0..segments)
            .map(|seg| leading_pictures(video, starts[seg], end_of(seg)))
            .collect(),
        segments,
    };
    let video_end = video.dts.last().map_or(0, |&t| t)
        + video.samples.last().map_or(0, |s| s.dur as u64);
    for track in &tracks[1..] {
        // The sound that belongs to the pictures that are shown. Sound that
        // runs on after the last picture is left out: the last chunk ends up
        // somewhere in the middle, where nothing could be shown with it.
        let ranges = (0..segments)
            .map(|seg| {
                let from = video.dts[starts[seg]] + plan.leading_ticks(video, seg);
                let to = video.dts.get(end_of(seg)).copied().unwrap_or(video_end);
                let start = cut_index(track, video.timescale, from);
                (start, cut_index(track, video.timescale, to).max(start))
            })
            .collect();
        plan.ranges.push(ranges);
    }
    plan
}

/// Say how long the chunks really are, next to the length that was asked for.
/// Cuts can only land on keyframes, so a video whose keyframes are far apart
/// cannot be cut into short chunks without re-encoding it.
fn report_chunk_lengths(video: &Track, plan: &Plan, chunk: f64) {
    let timescale = video.timescale as f64;
    let lengths: Vec<f64> = plan.ranges[0]
        .iter()
        .map(|&(s, e)| {
            video.samples[s..e].iter().map(|x| x.dur as f64).sum::<f64>() / timescale
        })
        .collect();
    if lengths.is_empty() {
        return;
    }
    let shortest = lengths.iter().cloned().fold(f64::INFINITY, f64::min);
    let longest = lengths.iter().cloned().fold(0.0, f64::max);
    let average = lengths.iter().sum::<f64>() / lengths.len() as f64;

    let mut gaps: Vec<f64> = Vec::new();
    let mut previous: Option<f64> = None;
    for (i, sample) in video.samples.iter().enumerate() {
        if sample.sync {
            let time = video.dts[i] as f64 / timescale;
            if let Some(before) = previous {
                gaps.push(time - before);
            }
            previous = Some(time);
        }
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let spacing = gaps.get(gaps.len() / 2).copied();

    let mut text = if longest - shortest <= 0.05 * average {
        format!("{} chunks of {average:.1} s each", lengths.len())
    } else {
        format!(
            "{} chunks, {shortest:.1} to {longest:.1} s long (average {average:.1} s)",
            lengths.len()
        )
    };
    text.push_str(&format!(" (asked for {chunk} s)."));
    if (average - chunk).abs() > chunk * 0.2 {
        if let Some(spacing) = spacing {
            text.push_str(&format!(
                " Cuts can only land on keyframes, and this video has one about every \
                 {spacing:.1} s, so the chunks cannot follow the asked length any closer \
                 without re-encoding the video."
            ));
        }
    }
    println!("Chunks:   {text}");
    report(text);
}

/// Where a chunk may start in an H.264 / H.265 video, and what has to be done to
/// the keyframe there.
struct CutPoints {
    /// One flag per video sample: may a chunk start here?
    allowed: Vec<bool>,
    /// One flag per video sample: an H.265 CRA picture, which is turned into a
    /// BLA picture (a two-bit change in its NAL header) when a chunk starts with
    /// it. A BLA picture is meant for splicing: the decoder starts a fresh
    /// picture numbering there, so shuffled chunks do not collide.
    to_bla: Vec<bool>,
    /// For each sample description how its NAL units are stored.
    layouts: Vec<Option<NalLayout>>,
}

/// How the NAL units of an H.264 / H.265 track are stored.
struct NalLayout {
    /// Bytes of the length in front of every NAL unit.
    length_size: usize,
    hevc: bool,
    /// How to read picture numbers (H.265 only).
    numbers: Option<PictureNumbers>,
}

impl NalLayout {
    /// From the codec setup: the payload of an `avcC` / `hvcC` box, which is
    /// also what an MKV keeps.
    fn new(config: &[u8], hevc: bool) -> Option<Self> {
        let byte = *config.get(if hevc { 21 } else { 4 })?;
        Some(NalLayout {
            length_size: (byte & 3) as usize + 1,
            hevc,
            numbers: if hevc { PictureNumbers::new(config) } else { None },
        })
    }
}

fn layout_of<'a>(layouts: &'a [Option<NalLayout>], sample: &Sample) -> Option<&'a NalLayout> {
    layouts.get((sample.desc as usize).wrapping_sub(1))?.as_ref()
}

/// Reads the bits of a NAL unit, without the emulation prevention bytes.
struct NalBits {
    data: Vec<u8>,
    bit: usize,
}

impl NalBits {
    /// `nal` starts with the two byte H.265 NAL header, which is skipped. The
    /// interesting fields all sit near the start, so 512 bytes will do.
    fn new(nal: &[u8]) -> Self {
        let mut data: Vec<u8> = Vec::new();
        let mut zeros = 0;
        for &byte in nal.iter().skip(2).take(512) {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            data.push(byte);
        }
        NalBits { data, bit: 0 }
    }

    fn take(&mut self, count: u32) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self.data.get(self.bit / 8)?;
            value = (value << 1) | ((byte >> (7 - self.bit % 8)) & 1) as u32;
            self.bit += 1;
        }
        Some(value)
    }

    /// An Exp-Golomb coded number, `ue(v)`.
    fn golomb(&mut self) -> Option<u32> {
        let mut zeros = 0u32;
        while self.take(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1u32 << zeros) - 1 + self.take(zeros)?)
    }
}

/// What has to be known from the parameter sets of an H.265 video to read the
/// number of a picture (its "picture order count") from the picture itself.
struct PictureNumbers {
    /// How many bits of the number are stored.
    bits: u32,
    separate_planes: bool,
    /// For every PPS: its id, whether an output flag is stored, and how many
    /// extra bits the slice header has.
    pps: Vec<(u32, bool, u32)>,
}

impl PictureNumbers {
    fn new(hvcc: &[u8]) -> Option<Self> {
        let mut sps: Option<(u32, bool)> = None;
        let mut pps = Vec::new();
        let u16_at = |pos: usize| Some((*hvcc.get(pos)? as usize) << 8 | *hvcc.get(pos + 1)? as usize);
        let mut pos = 23usize;
        for _ in 0..*hvcc.get(22)? {
            let kind = hvcc.get(pos)? & 0x3F;
            let count = u16_at(pos + 1)?;
            pos += 3;
            for _ in 0..count {
                let len = u16_at(pos)?;
                let mut bits = NalBits::new(hvcc.get(pos + 2..pos + 2 + len)?);
                match kind {
                    33 if sps.is_none() => sps = Some(Self::read_sps(&mut bits)?),
                    34 => {
                        let id = bits.golomb()?;
                        bits.golomb()?; // SPS id
                        bits.take(1)?; // dependent slices
                        pps.push((id, bits.take(1)? == 1, bits.take(3)?));
                    }
                    _ => {}
                }
                pos += 2 + len;
            }
        }
        let (bits, separate_planes) = sps?;
        Some(PictureNumbers {
            bits,
            separate_planes,
            pps,
        })
    }

    /// The number of stored bits, and whether colour planes are separate.
    fn read_sps(bits: &mut NalBits) -> Option<(u32, bool)> {
        bits.take(4)?; // VPS id
        let sub_layers = bits.take(3)? as usize;
        bits.take(1)?;
        bits.bit += 96; // profile and level
        if sub_layers > 0 {
            let mut skip = 0;
            for _ in 0..sub_layers {
                skip += if bits.take(1)? == 1 { 88 } else { 0 };
                skip += if bits.take(1)? == 1 { 8 } else { 0 };
            }
            bits.bit += 2 * (8 - sub_layers) + skip;
        }
        bits.golomb()?; // SPS id
        let separate = bits.golomb()? == 3 && bits.take(1)? == 1;
        bits.golomb()?; // width
        bits.golomb()?; // height
        if bits.take(1)? == 1 {
            for _ in 0..4 {
                bits.golomb()?; // cropping
            }
        }
        bits.golomb()?; // bit depths
        bits.golomb()?;
        let count = bits.golomb()? + 4;
        (count <= 16).then_some((count, separate))
    }

    /// The stored number of a picture. `frame` is the start of its data.
    fn read(&self, frame: &[u8], length_size: usize) -> Option<u32> {
        let mut pos = 0usize;
        loop {
            let prefix = frame.get(pos..pos + length_size)?;
            let length = prefix.iter().fold(0usize, |v, &b| (v << 8) | b as usize);
            let start = pos + length_size;
            let kind = (frame.get(start)? >> 1) & 0x3F;
            if kind > 31 {
                pos = start + length;
                continue;
            }
            if kind == 19 || kind == 20 {
                return Some(0); // IDR pictures always have number 0
            }
            let mut bits = NalBits::new(&frame[start..frame.len().min(start + length)]);
            bits.take(1)?; // first slice of the picture
            if (16..=23).contains(&kind) {
                bits.take(1)?;
            }
            let id = bits.golomb()?;
            let &(_, output_flag, extra) = self.pps.iter().find(|pps| pps.0 == id)?;
            bits.take(extra)?;
            bits.golomb()?; // slice type
            bits.take(output_flag as u32)?;
            bits.take(if self.separate_planes { 2 } else { 0 })?;
            return bits.take(self.bits);
        }
    }
}

/// How many of the last pictures of a chunk a decoder may still hold on to.
const DECODER_MEMORY: usize = 16;

/// A chunk that starts with an H.265 CRA picture starts at some picture number,
/// not at 0. FFmpeg (so VLC and mpv as well) then still remembers the last
/// pictures of the chunk before, and if one of them has the same number it
/// throws the new picture away and the whole chunk is broken. Such chunks are
/// not put next to each other: one of them trades places with another chunk.
fn separate_clashing_chunks<R: Read + Seek>(
    source: &mut R,
    video: &Track,
    plan: &Plan,
    cuts: Option<&CutPoints>,
    order: &mut [usize],
) -> AppResult<()> {
    let cuts = match cuts {
        Some(cuts) if plan.ranges[0].iter().any(|&(s, _)| cuts.to_bla[s]) => cuts,
        _ => return Ok(()),
    };
    let mut buffer = vec![0u8; 4096];
    let mut number = |k: usize| -> AppResult<Option<u32>> {
        let sample = &video.samples[k];
        let layout = layout_of(&cuts.layouts, sample);
        let numbers = layout.and_then(|l| l.numbers.as_ref().map(|n| (n, l.length_size)));
        let (numbers, length_size) = match numbers {
            Some(found) => found,
            None => return Ok(None),
        };
        let want = (sample.size as usize).min(buffer.len());
        source.seek(SeekFrom::Start(sample.offset))?;
        source.read_exact(&mut buffer[..want])?;
        Ok(numbers.read(&buffer[..want], length_size))
    };
    let mut first: Vec<Option<u32>> = Vec::with_capacity(plan.segments);
    let mut last: Vec<Vec<u32>> = Vec::with_capacity(plan.segments);
    for &(s, e) in &plan.ranges[0] {
        check_cancelled()?;
        first.push(if cuts.to_bla[s] { number(s)? } else { None });
        let mut numbers = Vec::new();
        for k in e.saturating_sub(DECODER_MEMORY).max(s)..e {
            numbers.extend(number(k)?);
        }
        last.push(numbers);
    }
    trade_places(order, |before, after| {
        first[after].map_or(false, |number| last[before].contains(&number))
    });
    Ok(())
}

/// Swap items of `order` until no two neighbours clash (as far as possible),
/// still without leaving any item in its original position.
fn trade_places(order: &mut [usize], clash: impl Fn(usize, usize) -> bool) {
    let count = order.len();
    for i in 1..count {
        if !clash(order[i - 1], order[i]) {
            continue;
        }
        for j in (i + 1..count).chain(0..i) {
            order.swap(i, j);
            let fine = order[i] != i
                && order[j] != j
                && [i, i + 1, j, j + 1]
                    .iter()
                    .all(|&k| k == 0 || k >= count || !clash(order[k - 1], order[k]));
            if fine {
                break;
            }
            order.swap(i, j);
        }
    }
}

impl CutPoints {
    /// Relabel the frame of a keyframe a chunk starts with, if it needs it.
    fn relabel(&self, sample: &Sample, frame: &mut [u8]) {
        if let Some(layout) = layout_of(&self.layouts, sample) {
            cra_to_bla(frame, layout.length_size);
        }
    }
}

/// The NAL layout of an MKV track; `None` for other codecs, and for frames that
/// are compressed inside the MKV (their bytes cannot be looked at).
fn mkv_nal_layout(m: &MkvTrack) -> Option<NalLayout> {
    if m.encoding.is_some() {
        return None;
    }
    NalLayout::new(&m.private, in_band_codec(&m.codec)?)
}

/// The NAL layout of one MP4 video sample entry, from its `avcC` / `hvcC` box.
fn entry_nal_layout(entry: &[u8]) -> Option<NalLayout> {
    let (config, hevc) = entry_config(entry)?;
    NalLayout::new(config, hevc)
}

/// The codec setup in a video sample entry, and whether it is H.265.
fn entry_config(entry: &[u8]) -> Option<(&[u8], bool)> {
    match entry_child(entry, b"avcC") {
        Some(config) => Some((config, false)),
        None => entry_child(entry, b"hvcC").map(|config| (config, true)),
    }
}

/// The payload of a box inside a video sample entry.
fn entry_child<'a>(entry: &'a [u8], typ: &FourCC) -> Option<&'a [u8]> {
    let mut pos = 86usize;
    loop {
        let size = u32_at(entry, pos).ok()? as usize;
        let body = entry.get(pos.checked_add(8)?..pos.checked_add(size)?)?;
        if &entry[pos + 4..pos + 8] == typ {
            return Some(body);
        }
        pos += size;
    }
}

/// How a keyframe begins.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Start {
    /// An IDR (or H.265 BLA) picture: a decoder can start right here.
    Clean,
    /// An H.265 CRA picture: fine once it is relabelled as a BLA picture.
    Cra,
    /// Anything else (the non-IDR keyframe of an open GOP in H.264).
    Open,
}

/// Which video samples a chunk may start with. `None` for codecs without the
/// problem (VP9, AV1 ...), where every keyframe will do.
///
/// For H.264 that is an IDR picture; the non-IDR keyframes of an open GOP are
/// followed by pictures that refer back to frames from before the keyframe, and
/// numbered in a way that clashes once the chunks are shuffled. For H.265 it is
/// an IDR or BLA picture, or a CRA picture, which gets relabelled as BLA.
fn clean_cut_points<R: Read + Seek>(
    source: &mut R,
    layouts: Vec<Option<NalLayout>>,
    track: &Track,
) -> AppResult<Option<CutPoints>> {
    if layouts.iter().all(Option::is_none) {
        return Ok(None);
    }
    let mut allowed = vec![true; track.samples.len()];
    let mut to_bla = vec![false; track.samples.len()];
    let mut buffer = vec![0u8; 4096];
    // The very first keyframe is looked at too: its chunk always moves.
    for (i, sample) in track.samples.iter().enumerate() {
        let layout = match layout_of(&layouts, sample) {
            Some(layout) if sample.sync => layout,
            _ => continue,
        };
        check_cancelled()?;
        let want = (sample.size as usize).min(buffer.len());
        source.seek(SeekFrom::Start(sample.offset))?;
        source.read_exact(&mut buffer[..want]).map_err(|err| {
            BoxError::from(format!(
                "Could not read the video data (is the file damaged?): {err}"
            ))
        })?;
        match starts_cleanly(&buffer[..want], layout.length_size, layout.hevc) {
            Start::Clean => {}
            Start::Cra => to_bla[i] = true,
            Start::Open => allowed[i] = false,
        }
    }
    Ok(Some(CutPoints {
        allowed,
        to_bla,
        layouts,
    }))
}

/// Which keyframes to cut at: only the clean ones, unless there are none. Says
/// so when that rules out some of the video's keyframes.
fn usable_keyframes<'a>(cuts: Option<&'a CutPoints>, video: &Track) -> Option<&'a [bool]> {
    let cuts = cuts?;
    let keyframes = || (1..video.samples.len()).filter(|&i| video.samples[i].sync);
    let all = keyframes().count();
    let clean = keyframes().filter(|&i| cuts.allowed[i]).count();
    if clean < all {
        let note = if clean == 0 {
            format!(
                "None of this video's {all} keyframes is a clean starting point (it \
                 is H.264 with open GOPs), so cuts land on them anyway. A few broken pictures \
                 or short stutters at the joins are possible."
            )
        } else {
            format!(
                "Only {clean} of this video's {all} keyframes are clean \
                 starting points (the rest belong to open GOPs), so cuts only land on those."
            )
        };
        println!("Note:     {note}");
        report(note);
    }
    if clean > 0 {
        Some(&cuts.allowed)
    } else {
        None
    }
}

/// Mention pictures that had to be left out at the cuts.
fn report_left_out(pictures: usize) {
    if pictures > 0 {
        let note = format!(
            "{pictures} picture(s) that were shown just before a cut keyframe were left \
             out, because they cannot be decoded once the chunks are shuffled."
        );
        println!("Note:     {note}");
        report(note);
    }
}

/// Looks at the first picture NAL unit of an H.264 / H.265 access unit (units
/// are stored with a length prefix of `length_size` bytes) and says how the
/// picture begins.
fn starts_cleanly(data: &[u8], length_size: usize, hevc: bool) -> Start {
    let mut pos = 0usize;
    while pos + length_size < data.len() {
        let mut length = 0usize;
        for &byte in &data[pos..pos + length_size] {
            length = (length << 8) | byte as usize;
        }
        let header = data[pos + length_size];
        if hevc {
            match (header >> 1) & 0x3F {
                16..=20 => return Start::Clean, // BLA and IDR pictures
                21 => return Start::Cra,
                0..=15 | 22..=23 => return Start::Open, // ordinary pictures
                _ => {} // parameter sets, delimiters, SEI: look at the next unit
            }
        } else {
            match header & 0x1F {
                5 => return Start::Clean,
                1..=4 => return Start::Open,
                _ => {}
            }
        }
        pos += length_size + length;
    }
    // Could not tell from the start of the frame: do not rule it out.
    Start::Clean
}

/// Relabel the first picture of an H.265 access unit (a CRA picture) as a
/// BLA_N_LP picture. Only the 6 type bits of the NAL header change.
fn cra_to_bla(frame: &mut [u8], length_size: usize) {
    const BLA_N_LP: u8 = 18;
    let mut pos = 0usize;
    while pos + length_size < frame.len() {
        let mut length = 0usize;
        for &byte in &frame[pos..pos + length_size] {
            length = (length << 8) | byte as usize;
        }
        let at = pos + length_size;
        let kind = (frame[at] >> 1) & 0x3F;
        if (16..=23).contains(&kind) || kind <= 15 {
            if kind == 21 {
                frame[at] = (frame[at] & 0x81) | (BLA_N_LP << 1);
            }
            return;
        }
        pos += length_size + length;
    }
}

// ---------------------------------------------------------------------------
// Rebuilding the sample tables
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Tables {
    durations: Vec<u32>,
    ctts: Vec<u32>,
    sizes: Vec<u32>,
    /// 1-based sample numbers of sync samples, in the new order.
    sync: Vec<u32>,
    /// (samples in chunk, sample description index) per new chunk.
    chunk_samples: Vec<(u32, u32)>,
    /// Offset of each new chunk relative to the start of the mdat payload.
    chunk_offsets: Vec<u64>,
    /// How long the track has to wait before its first sample (track ticks):
    /// not zero if the chunk that now comes first has no sound at its start.
    delay: u64,
}

impl Tables {
    /// Make the next sample of a sound track start at `wanted`, by changing how
    /// long the previous one lasts. `clock` is where the track has got to.
    fn align(&mut self, clock: &mut u64, wanted: u64) {
        match self.durations.last_mut() {
            Some(last) => {
                let start = *clock - *last as u64;
                *last = wanted.saturating_sub(start).clamp(1, u32::MAX as u64) as u32;
                *clock = start + *last as u64;
            }
            None => {
                self.delay = wanted;
                *clock = wanted;
            }
        }
    }
}

/// How far sound may be off its place before it is moved back there, which can
/// be heard. Less than this is corrected by using a sound frame more or less.
fn sound_tolerance(track: &Track, first: usize) -> u64 {
    (track.samples[first].dur as u64 * 4).max(track.timescale as u64 / 20)
}

/// How much later than the picture the sound of a chunk starts (track ticks).
/// Less than a frame is just where the cut happened to land.
fn sound_lateness(tracks: &[Track], plan: &Plan, ti: usize, seg: usize, first: usize) -> u64 {
    let (video, track) = (&tracks[0], &tracks[ti]);
    let from = video.dts[plan.ranges[0][seg].0] + plan.leading_ticks(video, seg);
    let from = rescale_u64(from, video.timescale, track.timescale);
    let late = track.dts[first].saturating_sub(from);
    if late <= track.samples[first].dur as u64 {
        0
    } else {
        late
    }
}

/// Choose the sound frames of every chunk so that, in the new order, the sound
/// runs on without a gap or overlap. A chunk's sound ends where its picture
/// does to within half a frame; what is missing or too much there is made up
/// for by the next chunk, so nothing adds up over many joins.
fn fit_sound(tracks: &[Track], plan: &mut Plan, order: &[usize]) {
    let video = &tracks[0];
    for ti in 1..tracks.len() {
        let track = &tracks[ti];
        let place = |ticks: u64| rescale_u64(ticks, video.timescale, track.timescale);
        let mut clock = 0u64;
        let mut shown = 0u64;
        for &seg in order {
            let start = place(shown);
            shown += plan
                .samples(0, seg)
                .map(|k| video.samples[k].dur as u64)
                .sum::<u64>();
            let end = place(shown);
            let (first, last) = plan.ranges[ti][seg];
            if first >= last {
                continue;
            }
            let wanted = start + sound_lateness(tracks, plan, ti, seg, first);
            if clock.abs_diff(wanted) > sound_tolerance(track, first) {
                clock = wanted;
            }
            let mut next = first;
            while next < track.samples.len() {
                let length = track.samples[next].dur as u64;
                if clock + length / 2 >= end {
                    break;
                }
                clock += length;
                next += 1;
            }
            plan.ranges[ti][seg] = (first, next);
        }
    }
}

/// Lay out the new file: for every segment in the new order, one chunk per
/// track. Returns the per-track tables and the total mdat payload size.
fn build_tables(
    tracks: &[Track],
    plan: &Plan,
    order: &[usize],
    switch: Option<&ParamSwitch>,
) -> (Vec<Tables>, u64) {
    let mut tables: Vec<Tables> = tracks.iter().map(|_| Tables::default()).collect();
    let mut cursor: u64 = 0;
    let video = &tracks[0];
    // Where every track has got to in the new file, in its own ticks. The sound
    // is lined up with the picture again at the start of every chunk, so a chunk
    // with too little, too much or no sound does not shift the ones after it.
    let mut clocks = vec![0u64; tracks.len()];

    for &seg in order {
        let chunk_start = clocks[0];
        let leading = plan.leading_ticks(video, seg);
        for (ti, track) in tracks.iter().enumerate() {
            let table = &mut tables[ti];
            let (s, e) = plan.ranges[ti][seg];
            if ti > 0 && s < e {
                // Normally `fit_sound` made it fit already. If there was no
                // sound for a while it has to be moved.
                let start = rescale_u64(chunk_start, video.timescale, track.timescale);
                let wanted = start + sound_lateness(tracks, plan, ti, seg, s);
                if clocks[ti].abs_diff(wanted) > sound_tolerance(track, s) {
                    table.align(&mut clocks[ti], wanted);
                }
            }

            let mut run: Option<(u32, u32)> = None; // (samples, description)
            for k in plan.samples(ti, seg) {
                let sample = &track.samples[k];
                run = match run {
                    Some((count, desc)) if desc == sample.desc => Some((count + 1, desc)),
                    finished => {
                        table.chunk_samples.extend(finished);
                        table.chunk_offsets.push(cursor);
                        Some((1, sample.desc))
                    }
                };
                let sets = switch
                    .filter(|_| ti == 0 && sample.sync)
                    .map_or(0, |switch| switch.sets_for(sample).len() as u32);
                let size = sample.size + sets;
                cursor += size as u64;
                clocks[ti] += sample.dur as u64;
                table.durations.push(sample.dur);
                if track.has_ctts {
                    // Without the leading pictures the keyframe is shown that
                    // much sooner after it is decoded.
                    let cts = if ti == 0 && k == s && leading > 0 {
                        let sooner = sample.cts as i32 as i64 - leading as i64;
                        let lowest = if track.ctts_header[0] == 1 { i32::MIN as i64 } else { 0 };
                        sooner.max(lowest) as i32 as u32
                    } else {
                        sample.cts
                    };
                    table.ctts.push(cts);
                }
                table.sizes.push(size);
                if sample.sync {
                    table.sync.push(table.sizes.len() as u32);
                }
            }
            table.chunk_samples.extend(run);
        }
    }
    let end = clocks[0];
    for ti in 1..tracks.len() {
        if !tables[ti].durations.is_empty() {
            let wanted = rescale_u64(end, video.timescale, tracks[ti].timescale);
            if clocks[ti].abs_diff(wanted) > sound_tolerance(&tracks[ti], 0) {
                tables[ti].align(&mut clocks[ti], wanted);
            }
        }
    }
    (tables, cursor)
}

fn run_lengths(values: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &value in values {
        if let Some(last) = runs.last_mut() {
            if last.1 == value {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, value));
    }
    runs
}

fn run_length_box(header: [u8; 4], values: &[u32]) -> Vec<u8> {
    let runs = run_lengths(values);
    let mut body = header.to_vec();
    push_u32(&mut body, runs.len() as u32);
    for &(count, value) in &runs {
        push_u32(&mut body, count);
        push_u32(&mut body, value);
    }
    body
}

fn stbl_children(
    track: &Track,
    tables: &Tables,
    base: u64,
    use_co64: bool,
) -> AppResult<Vec<Mp4Box>> {
    let mut kids = vec![Mp4Box::leaf(b"stsd", track.stsd.clone())];

    kids.push(Mp4Box::leaf(
        b"stts",
        run_length_box([0; 4], &tables.durations),
    ));
    if track.has_ctts {
        kids.push(Mp4Box::leaf(
            b"ctts",
            run_length_box(track.ctts_header, &tables.ctts),
        ));
    }
    if track.has_stss {
        let mut body = vec![0u8; 4];
        push_u32(&mut body, tables.sync.len() as u32);
        for &number in &tables.sync {
            push_u32(&mut body, number);
        }
        kids.push(Mp4Box::leaf(b"stss", body));
    }

    // stsc: one entry whenever (samples per chunk, description) changes.
    let mut entries: Vec<(u32, u32, u32)> = Vec::new();
    for (index, &(per_chunk, desc)) in tables.chunk_samples.iter().enumerate() {
        let changed = match entries.last() {
            Some(last) => last.1 != per_chunk || last.2 != desc,
            None => true,
        };
        if changed {
            entries.push((index as u32 + 1, per_chunk, desc));
        }
    }
    let mut stsc = vec![0u8; 4];
    push_u32(&mut stsc, entries.len() as u32);
    for &(first_chunk, per_chunk, desc) in &entries {
        push_u32(&mut stsc, first_chunk);
        push_u32(&mut stsc, per_chunk);
        push_u32(&mut stsc, desc);
    }
    kids.push(Mp4Box::leaf(b"stsc", stsc));

    let mut stsz = vec![0u8; 4];
    push_u32(&mut stsz, 0);
    push_u32(&mut stsz, tables.sizes.len() as u32);
    for &size in &tables.sizes {
        push_u32(&mut stsz, size);
    }
    kids.push(Mp4Box::leaf(b"stsz", stsz));

    let mut offsets = vec![0u8; 4];
    push_u32(&mut offsets, tables.chunk_offsets.len() as u32);
    if use_co64 {
        for &relative in &tables.chunk_offsets {
            offsets.extend_from_slice(&(base + relative).to_be_bytes());
        }
        kids.push(Mp4Box::leaf(b"co64", offsets));
    } else {
        for &relative in &tables.chunk_offsets {
            let absolute = u32::try_from(base + relative)
                .map_err(|_| BoxError::from("A chunk offset does not fit in 32 bits."))?;
            push_u32(&mut offsets, absolute);
        }
        kids.push(Mp4Box::leaf(b"stco", offsets));
    }
    Ok(kids)
}

/// Ticks per second of the movie header, which edit lists are measured in.
fn movie_timescale(moov: &[Mp4Box]) -> u32 {
    find_leaf(moov, b"mvhd")
        .and_then(|mvhd| u32_at(mvhd, if mvhd.first() == Some(&1) { 20 } else { 12 }).ok())
        .filter(|&scale| scale > 0)
        .unwrap_or(1000)
}

/// Make a track start later, with an empty entry in its edit list.
fn delay_track(trak: &mut Mp4Box, track: &Track, tables: &Tables, movie_scale: u32) {
    let kids = match &mut trak.body {
        Body::Container(kids) => kids,
        Body::Leaf(_) => return,
    };
    let (empty, media_time) = find_leaf(kids, b"edts").and_then(read_edts).unwrap_or((0, 0));
    let total: u64 = tables.durations.iter().map(|&d| d as u64).sum();
    let delay = rescale_u64(tables.delay, track.timescale, movie_scale);
    let duration = rescale_u64(total, track.timescale, movie_scale);
    let edts = Mp4Box::leaf(b"edts", elst_box(empty + delay, duration, media_time));
    match kids.iter_mut().find(|kid| &kid.typ == b"edts") {
        Some(old) => *old = edts,
        None => {
            // Right after the track header, before the media.
            let at = kids.iter().position(|kid| &kid.typ == b"mdia").unwrap_or(0);
            kids.insert(at, edts);
        }
    }
}

/// Serialise a new `moov`: everything from the original is kept (movie header,
/// edit lists, codec setup, user data ...) except the per-sample tables of the
/// kept tracks, which are replaced, and tracks that were left out.
fn build_moov(
    template: &[Mp4Box],
    tracks: &[Track],
    tables: &[Tables],
    base: u64,
    use_co64: bool,
) -> AppResult<Vec<u8>> {
    let movie_scale = movie_timescale(template);
    let mut children: Vec<Mp4Box> = Vec::new();
    for (index, original) in template.iter().enumerate() {
        match &original.typ {
            b"trak" => {
                if let Some(ti) = tracks.iter().position(|t| t.index == index) {
                    let mut trak = original.clone();
                    let mut replacement =
                        Some(stbl_children(&tracks[ti], &tables[ti], base, use_co64)?);
                    let replaced = match &mut trak.body {
                        Body::Container(kids) => replace_stbl(kids, &mut replacement),
                        Body::Leaf(_) => false,
                    };
                    if !replaced {
                        return Err(CORRUPT.into());
                    }
                    if tables[ti].delay > 0 {
                        delay_track(&mut trak, &tracks[ti], &tables[ti], movie_scale);
                    }
                    children.push(trak);
                }
            }
            // The initial object descriptor lists track ids; drop it.
            b"iods" => {}
            _ => children.push(original.clone()),
        }
    }
    let moov = Mp4Box {
        typ: *b"moov",
        body: Body::Container(children),
    };
    let mut bytes = Vec::new();
    write_box(&mut bytes, &moov)?;
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Reading and writing files
// ---------------------------------------------------------------------------

/// Returns the `ftyp` payload (if any) and the children of `moov`.
fn read_top_level(file: &mut File, file_len: u64) -> AppResult<(Option<Vec<u8>>, Vec<Mp4Box>)> {
    let mut pos = 0u64;
    let mut ftyp: Option<Vec<u8>> = None;
    let mut moov: Option<Vec<Mp4Box>> = None;

    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))?;
        let mut header = [0u8; 8];
        file.read_exact(&mut header)?;
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as u64;
        let typ: FourCC = [header[4], header[5], header[6], header[7]];
        let (header_len, size) = match size32 {
            0 => (8u64, file_len - pos),
            1 => {
                let mut extended = [0u8; 8];
                file.read_exact(&mut extended)?;
                (16u64, u64::from_be_bytes(extended))
            }
            n => (8u64, n),
        };
        if size < header_len {
            return Err(CORRUPT.into());
        }
        let fits = match pos.checked_add(size) {
            Some(end) => end <= file_len,
            None => false,
        };
        if !fits {
            if &typ == b"mdat" {
                break;
            }
            return Err("The file looks truncated (a header box runs past the end).".into());
        }

        match &typ {
            b"ftyp" => {
                let length = size - header_len;
                if length > (1 << 20) {
                    return Err(CORRUPT.into());
                }
                let mut payload = vec![0u8; length as usize];
                file.read_exact(&mut payload)?;
                ftyp = Some(payload);
            }
            b"moov" => {
                let length = size - header_len;
                if length > MAX_MOOV_BYTES {
                    return Err(CORRUPT.into());
                }
                let mut payload = vec![0u8; length as usize];
                file.read_exact(&mut payload)?;
                moov = Some(parse_boxes(&payload, 1)?);
            }
            b"moof" => {
                return Err("Fragmented MP4 files are not supported by this tool.".into());
            }
            _ => {}
        }
        pos += size;
    }

    match moov {
        Some(children) => Ok((ftyp, children)),
        None => Err("No movie header (moov) was found. Is this an MP4 file?".into()),
    }
}

fn default_ftyp_payload() -> Vec<u8> {
    let mut payload = b"isom".to_vec();
    push_u32(&mut payload, 512);
    for brand in [b"isom", b"iso2", b"avc1", b"mp41"] {
        payload.extend_from_slice(brand);
    }
    payload
}

/// Copy the sample data for `samples` (in order) from `input` to `out`,
/// merging samples that are adjacent in the input into single reads.
fn copy_samples<R: Read + Seek, W: Write>(
    input: &mut R,
    samples: &[Sample],
    out: &mut W,
    buffer: &mut [u8],
) -> io::Result<()> {
    let mut i = 0usize;
    while i < samples.len() {
        let start = samples[i].offset;
        let mut length = samples[i].size as u64;
        let mut j = i + 1;
        while j < samples.len() && samples[j].offset == start + length {
            length += samples[j].size as u64;
            j += 1;
        }
        input.seek(SeekFrom::Start(start))?;
        let mut remaining = length;
        while remaining > 0 {
            let take = remaining.min(buffer.len() as u64) as usize;
            input.read_exact(&mut buffer[..take])?;
            out.write_all(&buffer[..take])?;
            remaining -= take as u64;
        }
        i = j;
    }
    Ok(())
}

fn show_written(written: u64, total: u64) {
    let percent = (written * 100).checked_div(total).unwrap_or(100);
    set_progress(format!("Writing the shuffled video: {percent}%"));
}

#[allow(clippy::too_many_arguments)]
fn write_output<R: Read + Seek>(
    part: &Path,
    ftyp: &[u8],
    moov: &[u8],
    large_mdat: bool,
    payload: u64,
    input: &mut R,
    tracks: &[Track],
    plan: &Plan,
    order: &[usize],
    cuts: Option<&CutPoints>,
    switch: Option<&ParamSwitch>,
) -> AppResult<()> {
    let file = File::create(part)
        .map_err(|e| BoxError::from(format!("Could not create {}: {e}", part.display())))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);

    out.write_all(ftyp)?;
    out.write_all(moov)?;
    if large_mdat {
        out.write_all(&1u32.to_be_bytes())?;
        out.write_all(b"mdat")?;
        out.write_all(&(payload + 16).to_be_bytes())?;
    } else {
        out.write_all(&((payload + 8) as u32).to_be_bytes())?;
        out.write_all(b"mdat")?;
    }

    let mut buffer = vec![0u8; 1 << 20];
    let mut written = 0u64;
    let mut last_decile = 0u64;
    let copy_failed = |err: io::Error| {
        BoxError::from(format!(
            "Could not copy the video data (is the file damaged?): {err}"
        ))
    };
    for &seg in order {
        check_cancelled()?;
        for (ti, track) in tracks.iter().enumerate() {
            let (s, e) = plan.ranges[ti][seg];
            if ti == 0 {
                // The keyframe, then whatever follows the leading pictures.
                let start = s;
                let mut next = s;
                while next < e {
                    let sample = &track.samples[next];
                    let mut frame = vec![0u8; sample.size as usize];
                    input
                        .seek(SeekFrom::Start(sample.offset))
                        .and_then(|_| input.read_exact(&mut frame))
                        .map_err(copy_failed)?;
                    if let Some(cuts) = cuts.filter(|cuts| next == start && cuts.to_bla[start]) {
                        cuts.relabel(sample, &mut frame);
                    }
                    if let Some(switch) = switch.filter(|_| sample.sync) {
                        let at = switch.insert_at(&frame);
                        let sets = switch.sets_for(sample);
                        frame.splice(at..at, sets.iter().copied());
                    }
                    out.write_all(&frame)?;
                    written += frame.len() as u64;
                    let mut rest = next + 1;
                    if next == start {
                        rest += plan.leading[seg];
                    }
                    // Up to the next keyframe that needs its settings (if any)
                    // everything is copied as it is.
                    next = match switch {
                        Some(_) => (rest..e).find(|&k| track.samples[k].sync).unwrap_or(e),
                        None => e,
                    };
                    let samples = &track.samples[rest..next];
                    copy_samples(input, samples, &mut out, &mut buffer).map_err(copy_failed)?;
                    written += samples.iter().map(|x| x.size as u64).sum::<u64>();
                }
                continue;
            }
            let samples = &track.samples[s..e];
            copy_samples(input, samples, &mut out, &mut buffer).map_err(copy_failed)?;
            written += samples.iter().map(|x| x.size as u64).sum::<u64>();
        }
        let decile = if payload == 0 { 10 } else { written * 10 / payload };
        if decile > last_decile {
            last_decile = decile;
            println!("Writing: {}%", decile * 10);
        }
        show_written(written, payload);
    }
    out.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Matroska / WebM input
// ---------------------------------------------------------------------------
//
// An MKV file is read into the same `Track` / `Sample` model as an MP4: every
// frame is just a byte range of the input file, so cutting, shuffling, copying
// the bytes and writing the MP4 work exactly as before. The only extra step is
// building a `moov` template (movie header, track headers, codec setup) for the
// tracks, because an MKV has no `moov` to take over.

const MKV_CORRUPT: &str =
    "This file is damaged or uses a Matroska layout this tool does not support.";

const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];
const ID_SEGMENT: u32 = 0x1853_8067;
const ID_INFO: u32 = 0x1549_A966;
const ID_TIMECODE_SCALE: u32 = 0x2A_D7B1;
const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TIME: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_REFERENCE_BLOCK: u32 = 0xFB;
/// Children of the segment; meeting one ends a cluster of unknown size.
const MKV_LEVEL1: [u32; 8] = [
    0x114D_9B74, // SeekHead
    ID_INFO,
    ID_TRACKS,
    ID_CLUSTER,
    0x1C53_BB6B, // Cues
    0x1043_A770, // Chapters
    0x1254_C367, // Tags
    0x1941_A469, // Attachments
];

/// True if the file starts with the EBML magic number (MKV and WebM).
fn is_matroska(file: &mut File) -> io::Result<bool> {
    let mut magic = [0u8; 4];
    file.seek(SeekFrom::Start(0))?;
    match file.read_exact(&mut magic) {
        Ok(()) => Ok(magic == EBML_MAGIC),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// EBML variable-length integer at the start of `buf`: (value, byte length).
/// `marker` keeps the length-marker bit, which element IDs do.
fn read_vint(buf: &[u8], marker: bool) -> Option<(u64, usize)> {
    let first = *buf.first()?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    let bytes = buf.get(..len)?;
    let mut value = if marker {
        first as u64
    } else {
        (first as u64) & ((1u64 << (8 - len)) - 1)
    };
    for &b in &bytes[1..] {
        value = (value << 8) | b as u64;
    }
    Some((value, len))
}

fn ebml_uint(data: &[u8]) -> u64 {
    data.iter().take(8).fold(0, |v, &b| (v << 8) | b as u64)
}

fn ebml_float(data: &[u8]) -> f64 {
    match data.len() {
        4 => f32::from_be_bytes([data[0], data[1], data[2], data[3]]) as f64,
        8 => f64::from_be_bytes([
            data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
        ]),
        _ => 0.0,
    }
}

fn ebml_text(data: &[u8]) -> String {
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    String::from_utf8_lossy(&data[..end]).into_owned()
}

/// Split an in-memory run of elements into (id, payload) pairs.
fn ebml_children(data: &[u8]) -> AppResult<Vec<(u32, &[u8])>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (id, id_len) = read_vint(&data[pos..], true)
            .filter(|&(_, len)| len <= 4)
            .ok_or(MKV_CORRUPT)?;
        let (size, size_len) = read_vint(&data[pos + id_len..], false).ok_or(MKV_CORRUPT)?;
        let start = pos + id_len + size_len;
        let end = usize::try_from(size)
            .ok()
            .and_then(|size| start.checked_add(size))
            .filter(|&end| end <= data.len())
            .ok_or(MKV_CORRUPT)?;
        out.push((id as u32, &data[start..end]));
        pos = end;
    }
    Ok(out)
}

/// One element header read from the file, plus the first bytes of its payload
/// (enough for a block header, so most blocks cost a single read).
struct Element {
    id: u32,
    data_pos: u64,
    /// `None` for the "unknown size" marker (only clusters may use it).
    size: Option<u64>,
    head: [u8; 24],
    head_len: usize,
}

fn read_element(file: &mut File, pos: u64, limit: u64) -> AppResult<Option<Element>> {
    if pos >= limit {
        return Ok(None);
    }
    let want = (limit - pos).min(40) as usize;
    let mut buf = [0u8; 40];
    file.seek(SeekFrom::Start(pos))?;
    file.read_exact(&mut buf[..want])?;
    let parsed = read_vint(&buf[..want], true)
        .filter(|&(_, len)| len <= 4)
        .and_then(|(id, id_len)| {
            read_vint(&buf[id_len..want], false).map(|(size, size_len)| (id, id_len, size, size_len))
        });
    let (id, id_len, size, size_len) = match parsed {
        Some(found) => found,
        // Too few bytes left for a header: the file just ends here.
        None if want < 12 => return Ok(None),
        None => return Err(MKV_CORRUPT.into()),
    };
    let header = id_len + size_len;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let mut head = [0u8; 24];
    let head_len = (want - header).min(24);
    head[..head_len].copy_from_slice(&buf[header..header + head_len]);
    Ok(Some(Element {
        id: id as u32,
        data_pos: pos + header as u64,
        size: if unknown { None } else { Some(size) },
        head,
        head_len,
    }))
}

/// Value of a small unsigned-integer element, from the bytes already read.
fn head_uint(el: &Element) -> u64 {
    let size = el.size.unwrap_or(0).min(el.head_len as u64) as usize;
    ebml_uint(&el.head[..size])
}

fn read_payload(file: &mut File, el: &Element, limit: u64) -> AppResult<Vec<u8>> {
    let size = el.size.ok_or(MKV_CORRUPT)?;
    match el.data_pos.checked_add(size) {
        Some(end) if end <= limit => {}
        _ => return Err(MKV_CORRUPT.into()),
    }
    let mut data = vec![0u8; size as usize];
    file.seek(SeekFrom::Start(el.data_pos))?;
    file.read_exact(&mut data)?;
    Ok(data)
}

struct Frame {
    /// Presentation time in timecode units (may be negative).
    pts: i64,
    offset: u64,
    size: u32,
    key: bool,
    /// `BlockDuration` in timecode units, 0 if the file does not say.
    dur: u32,
}

struct MkvTrack {
    number: u64,
    /// 1 = video, 2 = audio, anything else is left out.
    kind: u64,
    codec: String,
    private: Vec<u8>,
    /// Nanoseconds per frame, 0 if unknown.
    default_duration: u64,
    width: u32,
    height: u32,
    display_width: u32,
    display_height: u32,
    rate: f64,
    channels: u32,
    bit_depth: u32,
    language: String,
    /// Compression or encryption of the frame data (not supported).
    encoding: Option<Vec<u8>>,
    /// The whole `TrackEntry` payload, copied as it is when writing Matroska.
    raw: Vec<u8>,
    frames: Vec<Frame>,
}

fn parse_track_entry(data: &[u8]) -> AppResult<MkvTrack> {
    let mut t = MkvTrack {
        number: 0,
        kind: 0,
        codec: String::new(),
        private: Vec::new(),
        default_duration: 0,
        width: 0,
        height: 0,
        display_width: 0,
        display_height: 0,
        rate: 8000.0,
        channels: 1,
        bit_depth: 0,
        language: String::from("eng"),
        encoding: None,
        raw: data.to_vec(),
        frames: Vec::new(),
    };
    for (id, body) in ebml_children(data)? {
        match id {
            0xD7 => t.number = ebml_uint(body),
            0x83 => t.kind = ebml_uint(body),
            0x86 => t.codec = ebml_text(body),
            0x63A2 => t.private = body.to_vec(),
            0x23E383 => t.default_duration = ebml_uint(body),
            0x22B59C => t.language = ebml_text(body),
            0x6D80 => t.encoding = Some(body.to_vec()),
            0xE0 => {
                for (vid, v) in ebml_children(body)? {
                    match vid {
                        0xB0 => t.width = ebml_uint(v) as u32,
                        0xBA => t.height = ebml_uint(v) as u32,
                        0x54B0 => t.display_width = ebml_uint(v) as u32,
                        0x54BA => t.display_height = ebml_uint(v) as u32,
                        _ => {}
                    }
                }
            }
            0xE1 => {
                let mut output_rate = 0.0;
                for (aid, a) in ebml_children(body)? {
                    match aid {
                        0xB5 => t.rate = ebml_float(a),
                        0x78B5 => output_rate = ebml_float(a),
                        0x9F => t.channels = ebml_uint(a) as u32,
                        0x6264 => t.bit_depth = ebml_uint(a) as u32,
                        _ => {}
                    }
                }
                if output_rate > 0.0 {
                    t.rate = output_rate;
                }
            }
            _ => {}
        }
    }
    Ok(t)
}

struct RawBlock {
    track: u64,
    timecode: i64,
    key_flag: bool,
    /// (file offset, size) of every frame in the block (more than one if laced).
    frames: Vec<(u64, u32)>,
}

/// Parse a `SimpleBlock` / `Block`. `None` if it runs past `limit` (a file that
/// was cut short).
fn read_block(
    file: &mut File,
    el: &Element,
    base: i64,
    limit: u64,
) -> AppResult<Option<RawBlock>> {
    let size = el.size.ok_or(MKV_CORRUPT)?;
    let end = match el.data_pos.checked_add(size) {
        Some(end) if end <= limit => end,
        _ => return Ok(None),
    };
    let head = &el.head[..el.head_len];
    let (track, track_len) = read_vint(head, false).ok_or(MKV_CORRUPT)?;
    if head.len() < track_len + 3 {
        return Err(MKV_CORRUPT.into());
    }
    let timecode = base + i16::from_be_bytes([head[track_len], head[track_len + 1]]) as i64;
    let flags = head[track_len + 2];
    let data_start = el.data_pos + (track_len + 3) as u64;
    let to_u32 = |value: u64| u32::try_from(value).map_err(|_| BoxError::from(MKV_CORRUPT));

    let mut frames: Vec<(u64, u32)> = Vec::new();
    let lacing = (flags >> 1) & 3;
    if lacing == 0 {
        frames.push((data_start, to_u32(end - data_start)?));
    } else {
        // Several frames in one block: read the lace header to split them.
        let want = (end - data_start).min(1 << 16) as usize;
        let mut lace = vec![0u8; want];
        file.seek(SeekFrom::Start(data_start))?;
        file.read_exact(&mut lace)?;
        let count = *lace.first().ok_or(MKV_CORRUPT)? as usize + 1;
        let mut sizes: Vec<u64> = Vec::with_capacity(count);
        let mut pos = 1usize;
        match lacing {
            // Xiph lacing: each size is a run of 255s ended by a smaller byte.
            1 => {
                for _ in 0..count - 1 {
                    let mut value = 0u64;
                    loop {
                        let b = *lace.get(pos).ok_or(MKV_CORRUPT)?;
                        pos += 1;
                        value += b as u64;
                        if b != 255 {
                            break;
                        }
                    }
                    sizes.push(value);
                }
            }
            // EBML lacing: the first size, then signed differences.
            3 => {
                for k in 0..count - 1 {
                    let (raw, len) =
                        read_vint(lace.get(pos..).ok_or(MKV_CORRUPT)?, false).ok_or(MKV_CORRUPT)?;
                    pos += len;
                    if k == 0 {
                        sizes.push(raw);
                    } else {
                        let delta = raw as i64 - ((1i64 << (7 * len - 1)) - 1);
                        let next = *sizes.last().unwrap_or(&0) as i64 + delta;
                        if next < 0 {
                            return Err(MKV_CORRUPT.into());
                        }
                        sizes.push(next as u64);
                    }
                }
            }
            // Fixed-size lacing: all frames are equally long.
            _ => {
                let total = (end - data_start) - 1;
                if total % count as u64 != 0 {
                    return Err(MKV_CORRUPT.into());
                }
                sizes = vec![total / count as u64; count - 1];
            }
        }
        let mut at = data_start + pos as u64;
        for frame_size in sizes {
            frames.push((at, to_u32(frame_size)?));
            at += frame_size;
        }
        if at > end {
            return Err(MKV_CORRUPT.into());
        }
        frames.push((at, to_u32(end - at)?));
    }
    Ok(Some(RawBlock {
        track,
        timecode,
        key_flag: flags & 0x80 != 0,
        frames,
    }))
}

fn push_block(
    tracks: &mut [MkvTrack],
    block: RawBlock,
    key: bool,
    duration: u32,
    scale: u64,
) -> AppResult<()> {
    let track = match tracks.iter_mut().find(|t| t.number == block.track) {
        Some(track) => track,
        None => return Ok(()),
    };
    let single = block.frames.len() == 1;
    for (i, &(offset, size)) in block.frames.iter().enumerate() {
        if track.frames.len() >= MAX_SAMPLES {
            return Err(MKV_CORRUPT.into());
        }
        // Laced frames follow each other at the track's frame duration.
        let step = (i as u64 * track.default_duration / scale) as i64;
        track.frames.push(Frame {
            pts: block.timecode + step,
            offset,
            size,
            key,
            dur: if single { duration } else { 0 },
        });
    }
    Ok(())
}

fn scan_block_group(
    file: &mut File,
    group: &Element,
    limit: u64,
    base: i64,
    scale: u64,
    tracks: &mut [MkvTrack],
) -> AppResult<()> {
    let size = group.size.ok_or(MKV_CORRUPT)?;
    let end = group.data_pos.saturating_add(size).min(limit);
    let mut block: Option<RawBlock> = None;
    let mut duration = 0u32;
    let mut has_reference = false;
    let mut pos = group.data_pos;
    while let Some(el) = read_element(file, pos, end)? {
        let size = el.size.ok_or(MKV_CORRUPT)?;
        match el.id {
            ID_BLOCK => block = read_block(file, &el, base, end)?,
            ID_BLOCK_DURATION => duration = head_uint(&el).min(u32::MAX as u64) as u32,
            ID_REFERENCE_BLOCK => has_reference = true,
            _ => {}
        }
        pos = el.data_pos.saturating_add(size);
    }
    if let Some(block) = block {
        // A block that refers to no other block is a keyframe.
        push_block(tracks, block, !has_reference, duration, scale)?;
    }
    Ok(())
}

/// Read the frames of one cluster; returns where the next element starts.
fn scan_cluster(
    file: &mut File,
    cluster: &Element,
    segment_end: u64,
    scale: u64,
    tracks: &mut [MkvTrack],
) -> AppResult<u64> {
    let end = match cluster.size {
        Some(size) => cluster.data_pos.saturating_add(size).min(segment_end),
        None => segment_end,
    };
    let mut base = 0i64;
    let mut pos = cluster.data_pos;
    while let Some(el) = read_element(file, pos, end)? {
        if cluster.size.is_none() && MKV_LEVEL1.contains(&el.id) {
            return Ok(pos);
        }
        let size = el.size.ok_or(MKV_CORRUPT)?;
        match el.id {
            ID_CLUSTER_TIME => base = head_uint(&el).min(i64::MAX as u64) as i64,
            ID_SIMPLE_BLOCK => {
                if let Some(block) = read_block(file, &el, base, end)? {
                    let key = block.key_flag;
                    push_block(tracks, block, key, 0, scale)?;
                }
            }
            ID_BLOCK_GROUP => scan_block_group(file, &el, end, base, scale, tracks)?,
            _ => {}
        }
        pos = el.data_pos.saturating_add(size);
    }
    Ok(end)
}

/// The segment: the element that holds everything but the file header.
fn find_segment(file: &mut File, file_len: u64) -> AppResult<Element> {
    let mut pos = 0u64;
    loop {
        let el = read_element(file, pos, file_len)?.ok_or(MKV_CORRUPT)?;
        if el.id == ID_SEGMENT {
            return Ok(el);
        }
        let size = el.size.ok_or(MKV_CORRUPT)?;
        pos = el.data_pos.checked_add(size).ok_or(MKV_CORRUPT)?;
    }
}

/// True if the file ends before the segment does: it was probably not copied or
/// downloaded completely. What is there can still be used.
fn matroska_cut_short(file: &mut File, file_len: u64) -> AppResult<bool> {
    let segment = find_segment(file, file_len)?;
    Ok(segment
        .size
        .map_or(false, |size| segment.data_pos.saturating_add(size) > file_len))
}

/// Walk the whole file: returns the timecode scale (nanoseconds per timecode
/// unit) and every track with the location of all its frames.
fn scan_matroska(file: &mut File, file_len: u64) -> AppResult<(u64, Vec<MkvTrack>)> {
    let segment = find_segment(file, file_len)?;
    let segment_start = segment.data_pos;
    let segment_end = match segment.size {
        Some(size) => segment_start.saturating_add(size).min(file_len),
        None => file_len,
    };

    let mut scale = 1_000_000u64;
    let mut tracks: Vec<MkvTrack> = Vec::new();
    let mut pos = segment_start;
    while let Some(el) = read_element(file, pos, segment_end)? {
        if el.id == ID_CLUSTER {
            check_cancelled()?;
            pos = scan_cluster(file, &el, segment_end, scale, &mut tracks)?;
            continue;
        }
        let size = el.size.ok_or(MKV_CORRUPT)?;
        match el.id {
            ID_INFO => {
                let payload = read_payload(file, &el, segment_end)?;
                for (id, body) in ebml_children(&payload)? {
                    if id == ID_TIMECODE_SCALE {
                        scale = ebml_uint(body);
                        if scale == 0 || scale > 1_000_000_000 {
                            return Err(MKV_CORRUPT.into());
                        }
                    }
                }
            }
            ID_TRACKS => {
                let payload = read_payload(file, &el, segment_end)?;
                for (id, body) in ebml_children(&payload)? {
                    if id == ID_TRACK_ENTRY {
                        tracks.push(parse_track_entry(body)?);
                    }
                }
            }
            _ => {}
        }
        pos = el.data_pos.saturating_add(size);
    }
    Ok((scale, tracks))
}

// ----- Sample descriptions (the codec setup an MP4 needs) -----------------------

fn make_box(typ: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    push_u32(&mut out, 8 + body.len() as u32);
    out.extend_from_slice(typ);
    out.extend_from_slice(body);
    out
}

fn container(typ: &FourCC, kids: Vec<Mp4Box>) -> Mp4Box {
    Mp4Box {
        typ: *typ,
        body: Body::Container(kids),
    }
}

fn visual_entry(typ: &[u8; 4], m: &MkvTrack, config_type: &[u8; 4], config: &[u8]) -> Vec<u8> {
    let mut b = vec![0u8; 6];
    b.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    b.extend_from_slice(&[0u8; 16]); // pre-defined / reserved
    b.extend_from_slice(&(m.width as u16).to_be_bytes());
    b.extend_from_slice(&(m.height as u16).to_be_bytes());
    push_u32(&mut b, 0x0048_0000); // 72 dpi
    push_u32(&mut b, 0x0048_0000);
    push_u32(&mut b, 0);
    b.extend_from_slice(&1u16.to_be_bytes()); // frames per sample
    b.extend_from_slice(&[0u8; 32]); // compressor name
    b.extend_from_slice(&0x0018u16.to_be_bytes()); // depth
    b.extend_from_slice(&0xFFFFu16.to_be_bytes());
    b.extend_from_slice(&make_box(config_type, config));
    make_box(typ, &b)
}

fn audio_entry(typ: &[u8; 4], channels: u32, bits: u32, rate: f64, config: Vec<u8>) -> Vec<u8> {
    let mut b = vec![0u8; 6];
    b.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    b.extend_from_slice(&[0u8; 8]);
    b.extend_from_slice(&(channels.min(65535) as u16).to_be_bytes());
    b.extend_from_slice(&(bits.min(65535) as u16).to_be_bytes());
    b.extend_from_slice(&[0u8; 4]);
    // 16.16 fixed point; rates above 65535 Hz are given by the codec setup only.
    let fixed = if (1.0..65536.0).contains(&rate) {
        (rate.round() as u32) << 16
    } else {
        0
    };
    push_u32(&mut b, fixed);
    b.extend_from_slice(&config);
    make_box(typ, &b)
}

/// MPEG-4 descriptor with a 4-byte length field (accepted by every parser).
fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    let len = body.len();
    let mut out = vec![
        tag,
        0x80 | ((len >> 21) & 0x7F) as u8,
        0x80 | ((len >> 14) & 0x7F) as u8,
        0x80 | ((len >> 7) & 0x7F) as u8,
        (len & 0x7F) as u8,
    ];
    out.extend_from_slice(body);
    out
}

fn esds_box(object_type: u8, setup: &[u8]) -> Vec<u8> {
    let mut decoder = vec![object_type, 0x15];
    decoder.extend_from_slice(&[0u8; 11]); // buffer size, max and average bit rate
    if !setup.is_empty() {
        decoder.extend_from_slice(&descriptor(0x05, setup));
    }
    let mut es = vec![0u8; 3]; // ES id, flags
    es.extend_from_slice(&descriptor(0x04, &decoder));
    es.extend_from_slice(&descriptor(0x06, &[2]));
    let mut body = vec![0u8; 4];
    body.extend_from_slice(&descriptor(0x03, &es));
    make_box(b"esds", &body)
}

/// `dac3` payload from the header of the first AC-3 frame.
fn ac3_config(frame: &[u8]) -> Option<[u8; 3]> {
    if frame.len() < 8 || frame[0] != 0x0B || frame[1] != 0x77 {
        return None;
    }
    let fscod = frame[4] >> 6;
    let bit_rate_code = (frame[4] & 0x3F) >> 1;
    let bsid = frame[5] >> 3;
    let bsmod = frame[5] & 7;
    let acmod = frame[6] >> 5;
    let mut bit = 3usize;
    if acmod & 1 != 0 && acmod != 1 {
        bit += 2; // centre mix level
    }
    if acmod & 4 != 0 {
        bit += 2; // surround mix level
    }
    if acmod == 2 {
        bit += 2; // Dolby surround mode
    }
    let lfeon = (frame.get(6 + bit / 8)? >> (7 - bit % 8)) & 1;
    let v = (fscod as u32) << 22
        | (bsid as u32) << 17
        | (bsmod as u32) << 14
        | (acmod as u32) << 11
        | (lfeon as u32) << 10
        | (bit_rate_code as u32) << 5;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// `dOps` payload (big-endian) from the `OpusHead` the MKV keeps as codec setup.
fn opus_config(head: &[u8]) -> Option<Vec<u8>> {
    if head.len() < 19 || &head[..8] != b"OpusHead" {
        return None;
    }
    let mut out = vec![0u8, head[9]];
    out.extend_from_slice(&u16::from_le_bytes([head[10], head[11]]).to_be_bytes());
    out.extend_from_slice(&u32::from_le_bytes([head[12], head[13], head[14], head[15]]).to_be_bytes());
    out.extend_from_slice(&i16::from_le_bytes([head[16], head[17]]).to_be_bytes());
    out.extend_from_slice(&head[18..]); // mapping family and channel table
    Some(out)
}

/// `vpcC` payload read from the header of the first (key) VP9 frame.
fn vp9_config(frame: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let mut bit = 0usize;
    let mut take = |count: usize| -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *frame.get(bit / 8)?;
            value = (value << 1) | ((byte >> (7 - bit % 8)) & 1) as u32;
            bit += 1;
        }
        Some(value)
    };
    if take(2)? != 2 {
        return None;
    }
    let low = take(1)?;
    let high = take(1)?;
    let profile = (high << 1) | low;
    if profile == 3 {
        take(1)?;
    }
    if take(1)? == 1 || take(1)? != 0 {
        return None; // not a key frame
    }
    take(2)?; // show_frame, error_resilient_mode
    if take(24)? != 0x49_83_42 {
        return None;
    }
    let bit_depth: u32 = if profile >= 2 {
        if take(1)? == 1 {
            12
        } else {
            10
        }
    } else {
        8
    };
    let color_space = take(3)?;
    let (sub_x, sub_y, full_range) = if color_space != 7 {
        let range = take(1)?;
        if profile == 1 || profile == 3 {
            let x = take(1)?;
            let y = take(1)?;
            (x, y, range)
        } else {
            (1, 1, range)
        }
    } else if profile == 1 || profile == 3 {
        (0, 0, 1)
    } else {
        return None;
    };
    let chroma: u8 = match (sub_x, sub_y) {
        (1, 1) => 0,
        (1, 0) => 2,
        _ => 3,
    };
    const LEVELS: [(u64, u8); 9] = [
        (36_864, 10),
        (73_728, 11),
        (122_880, 20),
        (245_760, 21),
        (552_960, 30),
        (983_040, 31),
        (2_228_224, 40),
        (8_912_896, 50),
        (35_651_584, 60),
    ];
    let pixels = width as u64 * height as u64;
    let level = LEVELS
        .iter()
        .find(|&&(limit, _)| pixels <= limit)
        .map_or(62, |&(_, level)| level);
    let mut config = vec![1, 0, 0, 0, profile as u8, level];
    config.push(((bit_depth as u8) << 4) | (chroma << 1) | full_range as u8);
    config.extend_from_slice(&[2, 2, 2]); // colour description unspecified
    config.extend_from_slice(&0u16.to_be_bytes()); // no initialisation data
    Some(config)
}

fn first_frame(file: &mut File, m: &MkvTrack, max: usize) -> AppResult<Vec<u8>> {
    let frame = m.frames.first().ok_or(MKV_CORRUPT)?;
    let mut data = vec![0u8; (frame.size as usize).min(max)];
    file.seek(SeekFrom::Start(frame.offset))?;
    file.read_exact(&mut data)?;
    Ok(data)
}

/// The `stsd` payload for a track, or `None` if its codec cannot go into an MP4.
fn mkv_stsd(file: &mut File, m: &MkvTrack) -> AppResult<Option<Vec<u8>>> {
    let codec = m.codec.as_str();
    let has_setup = !m.private.is_empty();
    let channels = m.channels.max(1);
    let entry = if m.kind == 1 {
        match codec {
            "V_MPEG4/ISO/AVC" if has_setup => visual_entry(b"avc1", m, b"avcC", &m.private),
            "V_MPEGH/ISO/HEVC" if has_setup => visual_entry(b"hvc1", m, b"hvcC", &m.private),
            "V_AV1" if has_setup => visual_entry(b"av01", m, b"av1C", &m.private),
            "V_VP9" => {
                let frame = first_frame(file, m, 32)?;
                let config = vp9_config(&frame, m.width, m.height).ok_or(MKV_CORRUPT)?;
                visual_entry(b"vp09", m, b"vpcC", &config)
            }
            _ => return Ok(None),
        }
    } else {
        match codec {
            c if c.starts_with("A_AAC") && has_setup => {
                audio_entry(b"mp4a", channels, 16, m.rate, esds_box(0x40, &m.private))
            }
            c if c.starts_with("A_MPEG/L") => {
                let object_type = if m.rate < 32000.0 { 0x69 } else { 0x6B };
                audio_entry(b"mp4a", channels, 16, m.rate, esds_box(object_type, &[]))
            }
            "A_AC3" => {
                let frame = first_frame(file, m, 16)?;
                let config = ac3_config(&frame).ok_or(MKV_CORRUPT)?;
                audio_entry(b"ac-3", channels, 16, m.rate, make_box(b"dac3", &config))
            }
            "A_OPUS" => {
                let config = opus_config(&m.private).ok_or(MKV_CORRUPT)?;
                audio_entry(b"Opus", channels, 16, 48000.0, make_box(b"dOps", &config))
            }
            "A_FLAC" if m.private.len() > 4 && &m.private[..4] == b"fLaC" => {
                let mut body = vec![0u8; 4];
                body.extend_from_slice(&m.private[4..]);
                let bits = if m.bit_depth > 0 { m.bit_depth } else { 16 };
                audio_entry(b"fLaC", channels, bits, m.rate, make_box(b"dfLa", &body))
            }
            _ => return Ok(None),
        }
    };
    let mut stsd = vec![0u8; 4];
    push_u32(&mut stsd, 1);
    stsd.extend_from_slice(&entry);
    Ok(Some(stsd))
}

// ----- Tracks and the movie header -----------------------------------------------

fn push_matrix(out: &mut Vec<u8>) {
    for value in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        push_u32(out, value);
    }
}

fn language_code(text: &str) -> u16 {
    let b = text.as_bytes();
    if b.len() >= 3 && b[..3].iter().all(|c| c.is_ascii_lowercase()) {
        (((b[0] - 0x60) as u16) << 10) | (((b[1] - 0x60) as u16) << 5) | (b[2] - 0x60) as u16
    } else {
        0x55C4 // "und"
    }
}

fn mvhd_box(duration_ms: u64, next_track_id: u32) -> Mp4Box {
    let mut b = vec![0u8; 4];
    push_u32(&mut b, 0);
    push_u32(&mut b, 0);
    push_u32(&mut b, 1000); // movie timescale: milliseconds
    push_u32(&mut b, duration_ms.min(u32::MAX as u64) as u32);
    push_u32(&mut b, 0x0001_0000); // normal speed
    b.extend_from_slice(&0x0100u16.to_be_bytes()); // full volume
    b.extend_from_slice(&[0u8; 10]);
    push_matrix(&mut b);
    b.extend_from_slice(&[0u8; 24]);
    push_u32(&mut b, next_track_id);
    Mp4Box::leaf(b"mvhd", b)
}

/// Turn the frames of one MKV track into a `Track` plus the `trak` box that
/// goes into the new `moov` (its sample tables are filled in later, as for any
/// other track). Also returns the track's length in milliseconds.
///
/// MKV stores presentation times in decode order and has no decode times. The
/// decode times are taken to be the same set of times in ascending order, and
/// the difference becomes the composition offset (`ctts`), shifted by `delay`
/// so that no offset is negative; an edit list hides that delay again.
fn mkv_track(
    m: &MkvTrack,
    stsd: Vec<u8>,
    index: usize,
    track_id: u32,
    timescale: u32,
    scale: u64,
    zero: i64,
) -> AppResult<(Track, Mp4Box, u64)> {
    let is_video = m.kind == 1;
    let n = m.frames.len();
    let mut sorted: Vec<i64> = m.frames.iter().map(|f| f.pts).collect();
    sorted.sort_unstable();
    let delay = m
        .frames
        .iter()
        .zip(&sorted)
        .map(|(f, &s)| s - f.pts)
        .max()
        .unwrap_or(0)
        .max(0);
    let default_ticks = m.default_duration / scale;

    let mut samples: Vec<Sample> = Vec::with_capacity(n);
    let mut dts: Vec<u64> = Vec::with_capacity(n);
    let mut previous = 0u64;
    for (i, f) in m.frames.iter().enumerate() {
        let gap = if i + 1 < n {
            (sorted[i + 1] - sorted[i]) as u64
        } else if f.dur > 0 {
            f.dur as u64
        } else if default_ticks > 0 {
            default_ticks
        } else {
            previous.max(1)
        };
        previous = gap;
        samples.push(Sample {
            offset: f.offset,
            size: f.size,
            dur: gap.min(u32::MAX as u64) as u32,
            cts: u32::try_from(f.pts - sorted[i] + delay).unwrap_or(u32::MAX),
            sync: !is_video || f.key || i == 0,
            desc: 1,
        });
        // Position on the common clock (all tracks share time zero), which is
        // what the chunk cutting compares; the stts built later starts at 0.
        dts.push((sorted[i] - zero) as u64);
    }

    let total: u64 = samples.iter().map(|s| s.dur as u64).sum();
    let to_ms = |ticks: u64| (ticks as u128 * 1000 / timescale as u128) as u64;
    let to_u32 = |value: u64| value.min(u32::MAX as u64) as u32;
    let end_ms = to_ms(total);

    let mut tkhd = vec![0, 0, 0, 3]; // version 0, enabled and in the movie
    push_u32(&mut tkhd, 0);
    push_u32(&mut tkhd, 0);
    push_u32(&mut tkhd, track_id);
    push_u32(&mut tkhd, 0);
    push_u32(&mut tkhd, to_u32(end_ms));
    tkhd.extend_from_slice(&[0u8; 8]);
    tkhd.extend_from_slice(&[0u8; 4]); // layer, alternate group
    tkhd.extend_from_slice(&(if is_video { 0u16 } else { 0x0100 }).to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 2]);
    push_matrix(&mut tkhd);
    let (shown_w, shown_h) = if !is_video {
        (0, 0)
    } else if m.display_width > 0 && m.display_height > 0 {
        (m.display_width, m.display_height)
    } else {
        (m.width, m.height)
    };
    push_u32(&mut tkhd, shown_w.min(65535) << 16);
    push_u32(&mut tkhd, shown_h.min(65535) << 16);

    let mut mdhd = vec![0u8; 4];
    push_u32(&mut mdhd, 0);
    push_u32(&mut mdhd, 0);
    push_u32(&mut mdhd, timescale);
    push_u32(&mut mdhd, to_u32(total));
    mdhd.extend_from_slice(&language_code(&m.language).to_be_bytes());
    mdhd.extend_from_slice(&[0u8; 2]);

    let mut hdlr = vec![0u8; 8];
    hdlr.extend_from_slice(if is_video { b"vide" } else { b"soun" });
    hdlr.extend_from_slice(&[0u8; 12]);
    hdlr.extend_from_slice(if is_video {
        b"VideoHandler\0"
    } else {
        b"SoundHandler\0"
    });

    let media_header = if is_video {
        Mp4Box::leaf(b"vmhd", vec![0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    } else {
        Mp4Box::leaf(b"smhd", vec![0u8; 8])
    };
    let mut dref = vec![0u8; 4];
    push_u32(&mut dref, 1);
    dref.extend_from_slice(&make_box(b"url ", &[0, 0, 0, 1]));
    let dinf = container(b"dinf", vec![Mp4Box::leaf(b"dref", dref)]);
    let minf = container(
        b"minf",
        vec![media_header, dinf, container(b"stbl", Vec::new())],
    );
    let mdia = container(
        b"mdia",
        vec![
            Mp4Box::leaf(b"mdhd", mdhd),
            Mp4Box::leaf(b"hdlr", hdlr),
            minf,
        ],
    );

    let mut trak_kids = vec![Mp4Box::leaf(b"tkhd", tkhd)];
    if delay > 0 {
        // Edit list that hides `delay`. (A leaf, as when an MP4 is read: that is
        // what `patch_movie_durations` looks for.)
        let elst = elst_box(0, end_ms, delay);
        trak_kids.push(Mp4Box::leaf(b"edts", elst));
    }
    trak_kids.push(mdia);

    let track = Track {
        index,
        timescale,
        stsd,
        has_ctts: is_video && delay > 0,
        ctts_header: [0; 4],
        has_stss: is_video,
        samples,
        dts,
    };
    Ok((track, container(b"trak", trak_kids), end_ms))
}

/// Read an MKV/WebM file. Returns the same things as `load_mp4`: no `ftyp`, the
/// children of a freshly built `moov`, the tracks to keep (video first) and how
/// many other tracks were left out.
fn read_matroska(
    file: &mut File,
    file_len: u64,
) -> AppResult<(Option<Vec<u8>>, Vec<Mp4Box>, Vec<Track>, usize)> {
    let (scale, mkv_tracks) = scan_matroska(file, file_len)?;
    let timescale = (1_000_000_000 / scale).max(1) as u32;

    // Keep the first video track and every audio track; leave anything else out.
    let mut skipped = 0usize;
    let mut video: Option<(usize, Vec<u8>)> = None;
    let mut audio: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut extra_audio = 0usize;
    for (i, m) in mkv_tracks.iter().enumerate() {
        let wanted = m.kind == 1 || m.kind == 2;
        if !wanted || m.frames.is_empty() || (m.kind == 1 && video.is_some()) {
            skipped += 1;
            continue;
        }
        // Only the first audio track is kept (the one listed as track 1), so a
        // player cannot pick another language by itself.
        if m.kind == 2 && !audio.is_empty() {
            let note = format!(
                "Audio track {} ({}, language {}) left out: only the first audio track is kept.",
                m.number, m.codec, m.language
            );
            println!("Note:     {note}");
            report(note);
            extra_audio += 1;
            continue;
        }
        let stsd = match mkv_stsd(file, m)? {
            Some(stsd) => stsd,
            None => {
                let note = format!(
                    "Track {} ({}) uses a codec that cannot be stored in an MP4 and was left out.",
                    m.number, m.codec
                );
                println!("Note:     {note}");
                report(note);
                continue;
            }
        };
        if m.encoding.is_some() {
            return Err(format!(
                "Track {} ({}) is compressed or encrypted inside the MKV, which this tool cannot copy unchanged.",
                m.number, m.codec
            )
            .into());
        }
        if m.kind == 1 {
            video = Some((i, stsd));
        } else {
            audio.push((i, stsd));
        }
    }
    let video = video.ok_or(
        "No video track this tool can copy was found (MKV video must be H.264, H.265, AV1 or VP9).",
    )?;
    if extra_audio > 0 {
        if let Some((i, _)) = audio.first() {
            let m = &mkv_tracks[*i];
            println!(
                "Note:     kept audio track {} ({}, language {})",
                m.number, m.codec, m.language
            );
        }
    }
    let mut kept = vec![video];
    kept.extend(audio);

    // Time zero is the earliest frame of any kept track.
    let zero = kept
        .iter()
        .filter_map(|(i, _)| mkv_tracks[*i].frames.iter().map(|f| f.pts).min())
        .min()
        .unwrap_or(0);

    let mut traks: Vec<Mp4Box> = Vec::new();
    let mut tracks: Vec<Track> = Vec::new();
    let mut movie_end = 0u64;
    for (k, (i, stsd)) in kept.into_iter().enumerate() {
        let (track, trak, end_ms) = mkv_track(
            &mkv_tracks[i],
            stsd,
            k + 1, // position in the moov (the movie header comes first)
            k as u32 + 1,
            timescale,
            scale,
            zero,
        )?;
        movie_end = movie_end.max(end_ms);
        traks.push(trak);
        tracks.push(track);
    }

    let mut moov_children = vec![mvhd_box(movie_end, tracks.len() as u32 + 1)];
    moov_children.extend(traks);
    Ok((None, moov_children, tracks, skipped))
}

// ---------------------------------------------------------------------------
// Matroska / WebM output
// ---------------------------------------------------------------------------
//
// A Matroska input can be written back as Matroska instead of MP4. That keeps
// every audio track whatever its codec (E-AC-3, DTS, TrueHD, Vorbis, PCM ... are
// not allowed in an MP4 by this tool, which is why they used to disappear):
// the original `TrackEntry` of each kept track is copied unchanged, and every
// frame is copied byte-for-byte into a `SimpleBlock` on the new timeline.

const MKV_ID_EBML: u32 = 0x1A45_DFA3;
const MKV_ID_EBML_VERSION: u32 = 0x4286;
const MKV_ID_EBML_READ_VERSION: u32 = 0x42F7;
const MKV_ID_EBML_MAX_ID_LENGTH: u32 = 0x42F2;
const MKV_ID_EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;
const MKV_ID_DOCTYPE: u32 = 0x4282;
const MKV_ID_DOCTYPE_VERSION: u32 = 0x4287;
const MKV_ID_DOCTYPE_READ_VERSION: u32 = 0x4285;
const MKV_ID_SEEK_HEAD: u32 = 0x114D_9B74;
const MKV_ID_SEEK: u32 = 0x4DBB;
const MKV_ID_SEEK_ID: u32 = 0x53AB;
const MKV_ID_SEEK_POSITION: u32 = 0x53AC;
const MKV_ID_DURATION: u32 = 0x4489;
const MKV_ID_MUXING_APP: u32 = 0x4D80;
const MKV_ID_WRITING_APP: u32 = 0x5741;
const MKV_ID_CUES: u32 = 0x1C53_BB6B;
const MKV_ID_CUE_POINT: u32 = 0xBB;
const MKV_ID_CUE_TIME: u32 = 0xB3;
const MKV_ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const MKV_ID_CUE_TRACK: u32 = 0xF7;
const MKV_ID_CUE_CLUSTER_POSITION: u32 = 0xF1;

/// An EBML size field holding `value` in exactly `len` bytes (1 to 8).
fn ebml_size_len(value: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for i in 0..len {
        out[len - 1 - i] = (value >> (8 * i)) as u8;
    }
    out[0] |= 1u8 << (8 - len);
    out
}

/// The shortest EBML size field for `value` (the all-ones pattern is reserved
/// for "unknown size", so it is never produced).
fn ebml_size(value: u64) -> Vec<u8> {
    let mut len = 1usize;
    while len < 8 && value >= (1u64 << (7 * len)) - 1 {
        len += 1;
    }
    ebml_size_len(value, len)
}

/// An element ID as it is written in a file (without leading zero bytes).
fn ebml_id(id: u32) -> Vec<u8> {
    let bytes = id.to_be_bytes();
    let skip = bytes.iter().position(|&b| b != 0).unwrap_or(3);
    bytes[skip..].to_vec()
}

fn ebml_element(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = ebml_id(id);
    out.extend_from_slice(&ebml_size(body.len() as u64));
    out.extend_from_slice(body);
    out
}

fn ebml_uint_element(id: u32, value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let skip = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    ebml_element(id, &bytes[skip..])
}

fn ebml_float_element(id: u32, value: f64) -> Vec<u8> {
    ebml_element(id, &value.to_be_bytes())
}

fn ebml_string_element(id: u32, text: &str) -> Vec<u8> {
    ebml_element(id, text.as_bytes())
}

/// The `SeekHead` pointing at the info, the tracks and the cues (positions are
/// relative to the start of the segment payload). Its size does not depend on
/// the positions, so it can be written first and filled in at the end.
fn mkv_seek_head(info: u64, tracks: u64, cues: u64) -> Vec<u8> {
    let mut body = Vec::new();
    for (id, position) in [(ID_INFO, info), (ID_TRACKS, tracks), (MKV_ID_CUES, cues)] {
        let mut entry = ebml_element(MKV_ID_SEEK_ID, &ebml_id(id));
        entry.extend_from_slice(&ebml_element(MKV_ID_SEEK_POSITION, &position.to_be_bytes()));
        body.extend_from_slice(&ebml_element(MKV_ID_SEEK, &entry));
    }
    ebml_element(MKV_ID_SEEK_HEAD, &body)
}

/// H.264 / H.265 videos whose codec setup differs from clip to clip (different
/// encoder settings, even at the same picture size), joined into one video
/// track. The track keeps the first clip's setup, and the parameter sets (SPS,
/// PPS, VPS) of the clip a keyframe comes from are written in front of every
/// keyframe, inside the stream. A decoder switches to them by itself. Without
/// this the clips would need separate sample descriptions in an MP4, and VLC
/// rebuilds its video window and starts the clip like a new file every time
/// they change.
struct ParamSwitch {
    hevc: bool,
    /// Bytes of the length in front of every NAL unit.
    length_size: usize,
    /// Where each clip starts in the combined source.
    bases: Vec<u64>,
    /// The parameter sets of each clip, every NAL unit with its length prefix.
    sets: Vec<Vec<u8>>,
}

impl ParamSwitch {
    /// The parameter sets that belong to a frame.
    fn sets_for(&self, sample: &Sample) -> &[u8] {
        &self.sets[self.clip_of(sample.offset)]
    }

    fn clip_of(&self, offset: u64) -> usize {
        self.bases
            .partition_point(|&base| base <= offset)
            .saturating_sub(1)
    }

    /// Where in a frame the parameter sets go: after a leading access unit
    /// delimiter if there is one, otherwise at the very start.
    fn insert_at(&self, frame: &[u8]) -> usize {
        if frame.len() <= self.length_size {
            return 0;
        }
        let mut length = 0usize;
        for &byte in &frame[..self.length_size] {
            length = (length << 8) | byte as usize;
        }
        let header = frame[self.length_size];
        let delimiter = if self.hevc {
            (header >> 1) & 0x3F == 35
        } else {
            header & 0x1F == 9
        };
        let end = self.length_size + length;
        if delimiter && end <= frame.len() {
            end
        } else {
            0
        }
    }
}

/// `Some(true)` for H.265, `Some(false)` for H.264, `None` for any other codec.
fn in_band_codec(codec: &str) -> Option<bool> {
    match codec {
        "V_MPEG4/ISO/AVC" => Some(false),
        "V_MPEGH/ISO/HEVC" => Some(true),
        _ => None,
    }
}

/// Bytes of the length in front of every NAL unit, from the codec setup.
fn nal_length_size(m: &MkvTrack) -> Option<usize> {
    match in_band_codec(&m.codec)? {
        false => m.private.get(4),
        true => m.private.get(21),
    }
    .map(|byte| (byte & 3) as usize + 1)
}

/// The parameter sets in a video's codec setup (`avcC` / `hvcC`), as NAL units
/// with a length prefix, ready to be written into the stream.
fn parameter_sets(data: &[u8], hevc: bool) -> Option<Vec<u8>> {
    let length_size = (data.get(if hevc { 21 } else { 4 })? & 3) as usize + 1;
    let mut out = Vec::new();
    let mut push = |nal: &[u8]| -> Option<()> {
        if length_size < 4 && nal.len() >> (8 * length_size) != 0 {
            return None;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes()[4 - length_size..]);
        out.extend_from_slice(nal);
        Some(())
    };
    let u16_at = |pos: usize| -> Option<usize> {
        Some(((*data.get(pos)? as usize) << 8) | *data.get(pos + 1)? as usize)
    };
    if !hevc {
        // avcC: 5 bytes, SPS count, SPS units, PPS count, PPS units.
        let mut pos = 5usize;
        for _ in 0..(data.get(pos)? & 0x1F) {
            let len = u16_at(pos + 1)?;
            push(data.get(pos + 3..pos + 3 + len)?)?;
            pos += 2 + len;
        }
        pos += 1;
        for _ in 0..*data.get(pos)? {
            let len = u16_at(pos + 1)?;
            push(data.get(pos + 3..pos + 3 + len)?)?;
            pos += 2 + len;
        }
    } else {
        // hvcC: 22 bytes, array count, then arrays of NAL units.
        let mut pos = 22usize;
        let arrays = *data.get(pos)?;
        pos += 1;
        for _ in 0..arrays {
            let kind = data.get(pos)? & 0x3F;
            let count = u16_at(pos + 1)?;
            pos += 3;
            for _ in 0..count {
                let len = u16_at(pos)?;
                let nal = data.get(pos + 2..pos + 2 + len)?;
                if (32..=34).contains(&kind) {
                    push(nal)?;
                }
                pos += 2 + len;
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// A frame placed on the new timeline.
struct MkvPlaced {
    /// Index into the kept tracks (0 = video).
    track: usize,
    /// Index of the frame in that track.
    sample: usize,
    /// New presentation time in timecode units.
    pts: i64,
    /// New decode time, used to interleave the tracks.
    time: i64,
    key: bool,
    /// The frame starts a chunk with an H.265 CRA picture, which is written
    /// as a BLA picture (see `CutPoints`).
    to_bla: bool,
    /// Write the parameter sets of this clip (index into `ParamSwitch::sets`)
    /// in front of the frame.
    sets: Option<usize>,
}

/// Counts the bytes that go through it, so element positions are known without
/// asking the file.
struct CountingWriter<W: Write> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// How many bytes of parameter sets are written in front of a frame.
fn extra_bytes(f: &MkvPlaced, inject: Option<&ParamSwitch>) -> u64 {
    match (f.sets, inject) {
        (Some(clip), Some(switch)) => switch.sets[clip].len() as u64,
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn write_matroska<R: Read + Seek>(
    part: &Path,
    input: &mut R,
    ebml_header: &[u8],
    info: &[u8],
    tracks_element: &[u8],
    track_numbers: &[u64],
    tracks: &[Track],
    clusters: &[Vec<MkvPlaced>],
    total_bytes: u64,
    cuts: Option<&CutPoints>,
    inject: Option<&ParamSwitch>,
) -> AppResult<()> {
    let file = File::create(part)
        .map_err(|e| BoxError::from(format!("Could not create {}: {e}", part.display())))?;
    let mut out = CountingWriter {
        inner: BufWriter::with_capacity(1 << 20, file),
        written: 0,
    };

    out.write_all(ebml_header)?;
    out.write_all(&ebml_id(ID_SEGMENT))?;
    let size_field_pos = out.written;
    out.write_all(&ebml_size_len(0, 8))?; // the real size is filled in at the end
    let data_start = out.written;

    let seek_head_pos = out.written;
    out.write_all(&mkv_seek_head(0, 0, 0))?; // filled in at the end
    let info_pos = out.written - data_start;
    out.write_all(info)?;
    let tracks_pos = out.written - data_start;
    out.write_all(tracks_element)?;

    let number_fields: Vec<Vec<u8>> = track_numbers.iter().map(|&n| ebml_size(n)).collect();
    let mut cues: Vec<(i64, u64)> = Vec::new();
    let mut buffer: Vec<u8> = Vec::new();
    let mut written_bytes = 0u64;
    let mut last_decile = 0u64;

    for cluster in clusters {
        check_cancelled()?;
        let cluster_pos = out.written - data_start;
        let cluster_time = cluster[0].pts;
        let time_element = ebml_uint_element(ID_CLUSTER_TIME, cluster_time.max(0) as u64);

        let mut payload = time_element.len() as u64;
        for f in cluster {
            let size = tracks[f.track].samples[f.sample].size as u64 + extra_bytes(f, inject);
            let inner = number_fields[f.track].len() as u64 + 3 + size;
            payload += 1 + ebml_size(inner).len() as u64 + inner;
        }

        out.write_all(&ebml_id(ID_CLUSTER))?;
        out.write_all(&ebml_size(payload))?;
        out.write_all(&time_element)?;
        for f in cluster {
            let sample = &tracks[f.track].samples[f.sample];
            let number_field = &number_fields[f.track];
            let inner = number_field.len() as u64 + 3 + sample.size as u64 + extra_bytes(f, inject);
            let relative = (f.pts - cluster_time) as i16;

            out.write_all(&ebml_id(ID_SIMPLE_BLOCK))?;
            out.write_all(&ebml_size(inner))?;
            out.write_all(number_field)?;
            out.write_all(&relative.to_be_bytes())?;
            out.write_all(&[if f.key { 0x80 } else { 0x00 }])?;

            buffer.resize(sample.size as usize, 0);
            input.seek(SeekFrom::Start(sample.offset))?;
            input.read_exact(&mut buffer).map_err(|err| {
                BoxError::from(format!(
                    "Could not copy the video data (is the file damaged?): {err}"
                ))
            })?;
            if let Some(cuts) = cuts.filter(|_| f.to_bla) {
                cuts.relabel(sample, &mut buffer);
            }
            match (f.sets, inject) {
                (Some(clip), Some(switch)) => {
                    let at = switch.insert_at(&buffer);
                    out.write_all(&buffer[..at])?;
                    out.write_all(&switch.sets[clip])?;
                    out.write_all(&buffer[at..])?;
                }
                _ => out.write_all(&buffer)?,
            }

            written_bytes += sample.size as u64;
            if f.track == 0 && f.key {
                cues.push((f.pts, cluster_pos));
            }
        }

        let decile = if total_bytes == 0 {
            10
        } else {
            written_bytes * 10 / total_bytes
        };
        if decile > last_decile {
            last_decile = decile;
            println!("Writing: {}%", decile * 10);
        }
        show_written(written_bytes, total_bytes);
    }

    // Cues (the seek index), so players can jump around in the shuffled file.
    cues.sort_by_key(|cue| cue.0);
    let mut cues_body = Vec::new();
    for &(time, cluster_pos) in &cues {
        let mut positions = ebml_uint_element(MKV_ID_CUE_TRACK, track_numbers[0]);
        positions.extend_from_slice(&ebml_uint_element(MKV_ID_CUE_CLUSTER_POSITION, cluster_pos));
        let mut point = ebml_uint_element(MKV_ID_CUE_TIME, time.max(0) as u64);
        point.extend_from_slice(&ebml_element(MKV_ID_CUE_TRACK_POSITIONS, &positions));
        cues_body.extend_from_slice(&ebml_element(MKV_ID_CUE_POINT, &point));
    }
    let cues_pos = out.written - data_start;
    out.write_all(&ebml_element(MKV_ID_CUES, &cues_body))?;
    let end = out.written;
    out.flush()?;

    let mut file = out.inner.into_inner().map_err(|e| e.into_error())?;
    file.seek(SeekFrom::Start(size_field_pos))?;
    file.write_all(&ebml_size_len(end - data_start, 8))?;
    file.seek(SeekFrom::Start(seek_head_pos))?;
    file.write_all(&mkv_seek_head(info_pos, tracks_pos, cues_pos))?;
    file.flush()?;
    Ok(())
}

/// Shuffle a Matroska/WebM video and write it as Matroska/WebM again. The first
/// video track and every audio track (any codec) are kept; subtitles, chapters
/// and attachments are left out. `doctype` is "matroska" or "webm".
fn shuffle_matroska(
    file: &mut File,
    file_len: u64,
    output: &Path,
    chunk: f64,
    seed: Option<u64>,
    doctype: &str,
) -> AppResult<PathBuf> {
    let (scale, mkv_tracks) = scan_matroska(file, file_len)?;
    shuffle_matroska_tracks(file, scale, mkv_tracks, output, chunk, seed, doctype, None)
}

/// The rest of `shuffle_matroska`, once the tracks are known. `source` is where
/// the byte ranges of the frames are read from: one file, or several files laid
/// end to end (a folder that was combined first).
fn shuffle_matroska_tracks<R: Read + Seek>(
    source: &mut R,
    scale: u64,
    mkv_tracks: Vec<MkvTrack>,
    output: &Path,
    chunk: f64,
    seed: Option<u64>,
    doctype: &str,
    switch: Option<&ParamSwitch>,
) -> AppResult<PathBuf> {
    let timescale = (1_000_000_000 / scale).max(1) as u32;

    let mut video: Option<usize> = None;
    let mut audio: Vec<usize> = Vec::new();
    let mut skipped = 0usize;
    for (i, m) in mkv_tracks.iter().enumerate() {
        if m.frames.is_empty() {
            skipped += 1;
            continue;
        }
        match m.kind {
            1 if video.is_none() => video = Some(i),
            2 => audio.push(i),
            _ => skipped += 1,
        }
    }
    let video = video.ok_or("No video track was found in this file.")?;
    let mut picked = vec![video];
    picked.extend_from_slice(&audio);
    let kept: Vec<&MkvTrack> = picked.iter().map(|&i| &mkv_tracks[i]).collect();

    // Time zero is the earliest frame of any kept track.
    let zero = kept
        .iter()
        .filter_map(|m| m.frames.iter().map(|f| f.pts).min())
        .min()
        .unwrap_or(0);

    let mut tracks: Vec<Track> = Vec::new();
    for (k, m) in kept.iter().enumerate() {
        let (track, _, _) = mkv_track(m, Vec::new(), k + 1, k as u32 + 1, timescale, scale, zero)?;
        tracks.push(track);
    }

    let keyframes = tracks[0].samples.iter().filter(|s| s.sync).count();
    let total_ticks = tracks[0].dts.last().copied().unwrap_or(0)
        + tracks[0].samples.last().map_or(0, |s| s.dur as u64);
    let seconds = total_ticks as f64 / tracks[0].timescale as f64;
    println!(
        "Video:    {} frames, {} keyframes, {:.2} seconds",
        tracks[0].samples.len(),
        keyframes,
        seconds
    );
    println!("Audio:    {} track(s)", tracks.len() - 1);
    for m in kept.iter().skip(1) {
        println!(
            "          track {}: {}, language {}",
            m.number, m.codec, m.language
        );
    }
    if skipped > 0 {
        let note = format!("{skipped} other track(s) (subtitles or extra video) left out.");
        println!("Note:     {note}");
        report(note);
    }

    // Cut points. For H.264 and H.265 only keyframes that a decoder can start
    // from cleanly (IDR pictures) may begin a chunk: an "open GOP" keyframe is
    // followed by pictures that need the frames before it, and once the chunks
    // are shuffled those frames are the wrong ones, which shows up as broken
    // pictures and decoder stalls at every join.
    let cuts = clean_cut_points(source, vec![mkv_nal_layout(kept[0])], &tracks[0])?;
    let allowed = usable_keyframes(cuts.as_ref(), &tracks[0]);

    let plan = plan_segments(&tracks, chunk, allowed);
    if plan.segments < 2 {
        return Err(format!(
            "Could not split this video into at least two chunks. Cuts can only land on \
             keyframes, and this video has {keyframes} keyframe(s) in {seconds:.1} seconds. \
             Try a smaller chunk duration, or use the FFmpeg version, which re-encodes and \
             can cut anywhere."
        )
        .into());
    }

    let mut order = shuffle_segments((0..plan.segments).collect::<Vec<usize>>(), seed)?;
    separate_clashing_chunks(source, &tracks[0], &plan, cuts.as_ref(), &mut order)?;
    let order_text = order
        .iter()
        .map(|seg| format!("{seg:06}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!("\nShuffling and joining {} chunks...", plan.segments);
    println!("Chunk order: {order_text}\n");
    report_chunk_lengths(&tracks[0], &plan, chunk);

    // Lay the chunks out one after the other.
    //
    // Picture: every chunk is shown right after the one before it, with no
    // overlap and no hole. A chunk's first shown picture goes where the
    // previous chunk's last one ends; inside a chunk each picture keeps its
    // distance from the first shown picture. (Pictures that are shown before
    // the keyframe the chunk starts with are left out: they need frames from
    // the chunk before and cannot be decoded after a shuffle.)
    //
    // Sound: every audio track is laid down gaplessly, frame after frame, so
    // the audio device never sees a jump at a join. The frames of a chunk start
    // where the picture's chunk is shown and are cut so that they end where the
    // next picture chunk begins (to within half an audio frame). Frames next to
    // the cut may therefore come from the neighbouring chunk, which is only a
    // few milliseconds of sound.
    let mut placed: Vec<Vec<MkvPlaced>> = Vec::with_capacity(order.len());
    let mut last_time: Vec<Option<i64>> = vec![None; tracks.len()];
    let mut audio_cursor: Vec<Option<i64>> = vec![None; tracks.len()];
    let mut left_out_leading = 0usize;
    let mut base = 0i64;
    for &seg in &order {
        let mut items: Vec<MkvPlaced> = Vec::new();

        let (vs, ve) = plan.ranges[0][seg];
        let first_shown = kept[0].frames[vs].pts - zero;
        let mut frames: Vec<usize> = Vec::with_capacity(ve - vs);
        for k in vs..ve {
            if k > vs && kept[0].frames[k].pts - zero < first_shown {
                left_out_leading += 1;
                continue;
            }
            frames.push(k);
        }
        let range_ticks: i64 = tracks[0].samples[vs..ve]
            .iter()
            .map(|x| x.dur as i64)
            .sum();
        let length = if frames.len() == ve - vs {
            range_ticks
        } else {
            let all = (ve - vs) as i64;
            (range_ticks * frames.len() as i64 + all / 2) / all
        };
        let min_shown = frames
            .iter()
            .map(|&k| kept[0].frames[k].pts - zero)
            .min()
            .unwrap_or(first_shown);
        for &k in &frames {
            let shown = kept[0].frames[k].pts - zero;
            // In front of every keyframe, not only where the clip changes: a
            // player that jumps into the middle of a clip has to get its setup.
            let sets = switch
                .filter(|_| tracks[0].samples[k].sync)
                .map(|switch| switch.clip_of(kept[0].frames[k].offset));
            items.push(MkvPlaced {
                track: 0,
                sample: k,
                pts: base + (shown - min_shown),
                time: base + (tracks[0].dts[k] as i64 - min_shown),
                key: tracks[0].samples[k].sync,
                to_bla: k == vs && cuts.as_ref().map_or(false, |c| c.to_bla[k]),
                sets,
            });
        }

        let chunk_start = base;
        let chunk_end = base + length;
        for ti in 1..tracks.len() {
            let track = &tracks[ti];
            let count = track.samples.len();
            let first = cut_index(track, tracks[0].timescale, min_shown.max(0) as u64);
            if first >= count {
                continue;
            }
            // Start exactly where the previous audio of this track ended; only
            // if that is far from the picture (audio ran out, or this is the
            // first chunk) start where the picture starts.
            let frame = track.samples[first].dur.max(1) as i64;
            let tolerance = (frame * 4).max(tracks[0].timescale as i64 / 20);
            let start = match audio_cursor[ti] {
                Some(cursor) if (cursor - chunk_start).abs() <= tolerance => cursor,
                _ => chunk_start,
            };
            let origin = track.dts[first] as i64;
            let mut next = first;
            while next < count {
                let at = start + (track.dts[next] as i64 - origin);
                let duration = track.samples[next].dur.max(1) as i64;
                if at + duration / 2 >= chunk_end {
                    break;
                }
                items.push(MkvPlaced {
                    track: ti,
                    sample: next,
                    pts: at,
                    time: at,
                    key: track.samples[next].sync,
                    to_bla: false,
                    sets: None,
                });
                next += 1;
            }
            let finish = if next < count {
                start + (track.dts[next] as i64 - origin)
            } else if next > first {
                let last = next - 1;
                start + (track.dts[last] as i64 - origin) + track.samples[last].dur as i64
            } else {
                start
            };
            audio_cursor[ti] = Some(finish);
        }

        items.sort_by_key(|f| (f.time, f.track));
        // Times of one track must keep increasing across the joins.
        for f in items.iter_mut() {
            if let Some(previous) = last_time[f.track] {
                if f.time <= previous {
                    let push = previous + 1 - f.time;
                    f.time += push;
                    // For the picture this time only sets the order of the
                    // frames; when it is shown must not change, or it would
                    // collide with the next picture.
                    if f.track > 0 {
                        f.pts += push;
                    }
                }
            }
            last_time[f.track] = Some(f.time);
        }
        base = chunk_end;
        placed.push(items);
    }
    let total_duration = base;
    report_left_out(left_out_leading);

    // No negative times in the new file.
    let min_pts = placed
        .iter()
        .flatten()
        .map(|f| f.pts)
        .min()
        .unwrap_or(0);
    if min_pts < 0 {
        for f in placed.iter_mut().flatten() {
            f.pts -= min_pts;
        }
    }

    // A new cluster for every chunk, and also whenever the 16-bit time offset of
    // a block would not fit.
    let mut clusters: Vec<Vec<MkvPlaced>> = Vec::new();
    for items in placed {
        let mut current: Vec<MkvPlaced> = Vec::new();
        let mut cluster_time = 0i64;
        for f in items {
            if !current.is_empty() {
                let relative = f.pts - cluster_time;
                if relative < i16::MIN as i64 || relative > i16::MAX as i64 {
                    clusters.push(std::mem::take(&mut current));
                }
            }
            if current.is_empty() {
                cluster_time = f.pts;
            }
            current.push(f);
        }
        if !current.is_empty() {
            clusters.push(current);
        }
    }

    // Headers. The track entries are the originals, so codec setup, language,
    // names and flags all stay as they were.
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_EBML_VERSION, 1));
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_EBML_READ_VERSION, 1));
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_EBML_MAX_ID_LENGTH, 4));
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_EBML_MAX_SIZE_LENGTH, 8));
    ebml_body.extend_from_slice(&ebml_string_element(MKV_ID_DOCTYPE, doctype));
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_DOCTYPE_VERSION, 4));
    ebml_body.extend_from_slice(&ebml_uint_element(MKV_ID_DOCTYPE_READ_VERSION, 2));
    let ebml_header = ebml_element(MKV_ID_EBML, &ebml_body);

    let mut info_body = Vec::new();
    info_body.extend_from_slice(&ebml_uint_element(ID_TIMECODE_SCALE, scale));
    info_body.extend_from_slice(&ebml_float_element(MKV_ID_DURATION, total_duration as f64));
    info_body.extend_from_slice(&ebml_string_element(MKV_ID_MUXING_APP, "pureshuffler"));
    info_body.extend_from_slice(&ebml_string_element(MKV_ID_WRITING_APP, "pureshuffler"));
    let info = ebml_element(ID_INFO, &info_body);

    let mut tracks_body = Vec::new();
    for m in &kept {
        tracks_body.extend_from_slice(&ebml_element(ID_TRACK_ENTRY, &m.raw));
    }
    let tracks_element = ebml_element(ID_TRACKS, &tracks_body);
    let track_numbers: Vec<u64> = kept.iter().map(|m| m.number).collect();

    let total_bytes: u64 = tracks
        .iter()
        .flat_map(|t| t.samples.iter())
        .map(|s| s.size as u64)
        .sum();

    // Write to a temporary file next to the output, then move it into place,
    // so a failed run never leaves a half-written output file behind.
    let mut part_name = output.file_name().ok_or("Invalid output path.")?.to_os_string();
    part_name.push(".part");
    let part = output.with_file_name(part_name);

    if let Err(error) = write_matroska(
        &part,
        source,
        &ebml_header,
        &info,
        &tracks_element,
        &track_numbers,
        &tracks,
        &clusters,
        total_bytes,
        cuts.as_ref(),
        switch,
    ) {
        let _ = fs::remove_file(&part);
        return Err(error);
    }
    if let Err(error) = fs::rename(&part, output) {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "Could not move the finished file to {} (is it open in another program?): {error}",
            output.display()
        )
        .into());
    }

    println!("\nDone: {}", output.display());
    Ok(output.to_path_buf())
}

// ---------------------------------------------------------------------------
// The actual work
// ---------------------------------------------------------------------------

/// Recorders often stop in the middle of a group of B-frames. The last picture
/// then waits for pictures that are not there, and in a joined video it would
/// flash up inside the clip that comes next. Show it right after the picture
/// before it instead. Only the pictures after the last keyframe are touched.
fn close_end_gap(video: &mut Track) {
    let shown = |t: &Track, k: usize| t.dts[k] as i64 + t.samples[k].cts as i32 as i64;
    let count = video.samples.len();
    let start = match video.samples.iter().rposition(|sample| sample.sync) {
        Some(start) if video.has_ctts => start,
        _ => return,
    };
    let delay = (0..count).map(|k| shown(video, k)).min().unwrap_or(0);
    let end = video.dts[count - 1] as i64 + video.samples[count - 1].dur as i64;
    if (start..count).all(|k| shown(video, k) - delay < end) {
        return;
    }
    let mut order: Vec<usize> = (start..count).collect();
    order.sort_by_key(|&k| shown(video, k));
    let lowest = if video.ctts_header[0] == 1 { i32::MIN as i64 } else { 0 };
    for (place, k) in order.into_iter().enumerate() {
        let at = video.dts[start + place] as i64 + delay;
        video.samples[k].cts = (at - video.dts[k] as i64).max(lowest) as i32 as u32;
    }
}

/// Read an MP4/MOV: the `ftyp` payload, the children of `moov`, the tracks to
/// keep (the first video track, then every audio track) and how many other
/// tracks are left out.
fn load_mp4(
    file: &mut File,
    file_len: u64,
) -> AppResult<(Option<Vec<u8>>, Vec<Mp4Box>, Vec<Track>, usize)> {
    let (ftyp_payload, moov_children) = read_top_level(file, file_len)?;

    if find_box(&moov_children, b"mvex").is_some() {
        return Err("Fragmented MP4 files are not supported by this tool.".into());
    }

    // Keep the first video track and every audio track; leave anything else out.
    let mut video: Option<Track> = None;
    let mut audio: Vec<Track> = Vec::new();
    let mut skipped = 0usize;
    for (index, b) in moov_children.iter().enumerate() {
        if &b.typ != b"trak" {
            continue;
        }
        let kids = match &b.body {
            Body::Container(kids) => kids,
            Body::Leaf(_) => continue,
        };
        let is_video = match handler_of(kids) {
            Some(h) if &h == b"vide" => true,
            Some(h) if &h == b"soun" => false,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let track = parse_track(kids, index)?;
        if track.samples.is_empty() {
            skipped += 1;
        } else if is_video {
            if video.is_none() {
                video = Some(track);
            } else {
                skipped += 1;
            }
        } else if audio.is_empty() {
            // Only the first audio track is kept, so a player cannot pick
            // another language by itself.
            audio.push(track);
        } else {
            skipped += 1;
        }
    }
    let mut video = video.ok_or("No video track was found in this file.")?;
    close_end_gap(&mut video);
    let mut tracks: Vec<Track> = vec![video];
    tracks.extend(audio);
    Ok((ftyp_payload, moov_children, tracks, skipped))
}

fn shuffle_video(
    input: &Path,
    chunk: f64,
    output: Option<&Path>,
    seed: Option<u64>,
) -> AppResult<PathBuf> {
    let _ = take_report();
    let input = absolutize(input)?;
    if !input.is_file() {
        return Err(format!("Video not found: {}", input.display()).into());
    }
    let mut file = File::open(&input)
        .map_err(|e| BoxError::from(format!("Could not open {}: {e}", input.display())))?;
    let file_len = file.metadata()?.len();
    let input_is_matroska = is_matroska(&mut file)?;

    // A Matroska video stays Matroska by default (every audio track fits in it);
    // an output name ending in .mp4 converts it to MP4 instead.
    let output = match output {
        Some(path) => absolutize(path)?,
        None if input_is_matroska => input.with_file_name("1.mkv"),
        None => input.with_file_name("1.mp4"),
    };
    let output_extension = output
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase());
    let output_is_matroska = matches!(output_extension.as_deref(), Some("mkv") | Some("webm"));
    if output_is_matroska && !input_is_matroska {
        return Err(
            "An MP4/MOV video can only be written as an MP4 file, so please give the output a .mp4 name."
                .into(),
        );
    }
    if !chunk.is_finite() || chunk <= 0.0 {
        return Err("Chunk duration must be greater than zero.".into());
    }
    if same_file(&input, &output) {
        return Err("Input and output paths must be different.".into());
    }
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }

    println!("{}", "=".repeat(60));
    println!("PURE RUST VIDEO SHUFFLER (no FFmpeg, no re-encoding)");
    println!("{}", "=".repeat(60));
    println!("Input:    {}", input.display());
    println!("Output:   {}", output.display());
    println!("Wanted:   chunks of about {chunk} seconds (cuts land on keyframes)\n");

    if input_is_matroska && matroska_cut_short(&mut file, file_len)? {
        report(String::from(CUT_SHORT));
    }
    if output_is_matroska {
        println!("Format:   Matroska/WebM (the output stays Matroska, all audio tracks are kept)");
        let doctype = if output_extension.as_deref() == Some("webm") {
            "webm"
        } else {
            "matroska"
        };
        return shuffle_matroska(&mut file, file_len, &output, chunk, seed, doctype);
    }
    let (ftyp_payload, moov_children, tracks, skipped) = if input_is_matroska {
        println!("Format:   Matroska/WebM (the output is written as an MP4 file)");
        read_matroska(&mut file, file_len)?
    } else {
        load_mp4(&mut file, file_len)?
    };

    finish_mp4(file, ftyp_payload, moov_children, tracks, skipped, &output, chunk, seed, None)
}

/// Everything after reading an MP4-style movie: cut the tracks into chunks,
/// shuffle them and write the new MP4. `source` is where the byte ranges of the
/// samples are read from: one file, or several files laid end to end (a folder
/// that was combined first).
#[allow(clippy::too_many_arguments)]
fn finish_mp4<R: Read + Seek>(
    mut source: R,
    ftyp_payload: Option<Vec<u8>>,
    moov_children: Vec<Mp4Box>,
    tracks: Vec<Track>,
    skipped: usize,
    output: &Path,
    chunk: f64,
    seed: Option<u64>,
    switch: Option<&ParamSwitch>,
) -> AppResult<PathBuf> {
    let keyframes = tracks[0].samples.iter().filter(|s| s.sync).count();
    let total_ticks = tracks[0].dts.last().copied().unwrap_or(0)
        + tracks[0].samples.last().map_or(0, |s| s.dur as u64);
    let seconds = total_ticks as f64 / tracks[0].timescale as f64;
    println!(
        "Video:    {} frames, {} keyframes, {:.2} seconds",
        tracks[0].samples.len(),
        keyframes,
        seconds
    );
    println!("Audio:    {} track(s)", tracks.len() - 1);
    if skipped > 0 {
        let note = format!(
            "{skipped} other track(s) (subtitles, timecode, extra video or audio) left out."
        );
        println!("Note:     {note}");
        report(note);
    }

    // Only cut where a decoder can start cleanly (see `clean_cut_points`).
    let layouts = split_stsd(&tracks[0].stsd)?
        .iter()
        .map(|entry| entry_nal_layout(entry))
        .collect();
    let cuts = clean_cut_points(&mut source, layouts, &tracks[0])?;
    let allowed = usable_keyframes(cuts.as_ref(), &tracks[0]);
    let mut plan = plan_segments(&tracks, chunk, allowed);
    if plan.segments < 2 {
        return Err(format!(
            "Could not split this video into at least two chunks. Cuts can only land on \
             keyframes, and this video has {keyframes} keyframe(s) in {seconds:.1} seconds. \
             Try a smaller chunk duration, or use the FFmpeg version, which re-encodes and \
             can cut anywhere."
        )
        .into());
    }

    let mut order = shuffle_segments((0..plan.segments).collect::<Vec<usize>>(), seed)?;
    separate_clashing_chunks(&mut source, &tracks[0], &plan, cuts.as_ref(), &mut order)?;
    fit_sound(&tracks, &mut plan, &order);
    let order_text = order
        .iter()
        .map(|seg| format!("{seg:06}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!("\nShuffling and joining {} chunks...", plan.segments);
    println!("Chunk order: {order_text}\n");
    report_chunk_lengths(&tracks[0], &plan, chunk);
    report_left_out(plan.leading.iter().sum());

    let (tables, payload) = build_tables(&tracks, &plan, &order, switch);

    let ftyp_payload = ftyp_payload.unwrap_or_else(default_ftyp_payload);
    let mut ftyp_box = Vec::new();
    push_u32(&mut ftyp_box, (8 + ftyp_payload.len()) as u32);
    ftyp_box.extend_from_slice(b"ftyp");
    ftyp_box.extend_from_slice(&ftyp_payload);

    // The moov goes in front of the mdat (fast start). Its size does not depend
    // on the offset values, so build it once to measure it, then for real.
    let large_mdat = payload + 8 > u32::MAX as u64;
    let mdat_header_len: u64 = if large_mdat { 16 } else { 8 };
    // 64-bit offsets (co64) always fit and give the largest possible moov, so
    // measure with those first. Only if even that total stays safely below 4 GiB
    // can the compact 32-bit table (stco) be used.
    let probe = build_moov(&moov_children, &tracks, &tables, 0, true)?;
    let estimate = ftyp_box.len() as u64 + probe.len() as u64 + mdat_header_len + payload;
    let use_co64 = estimate > u32::MAX as u64 - (16 << 20);
    let moov_len = if use_co64 {
        probe.len()
    } else {
        build_moov(&moov_children, &tracks, &tables, 0, false)?.len()
    };
    let base = ftyp_box.len() as u64 + moov_len as u64 + mdat_header_len;
    let moov_bytes = build_moov(&moov_children, &tracks, &tables, base, use_co64)?;
    if moov_bytes.len() != moov_len {
        return Err("Internal error: the rebuilt header changed size.".into());
    }

    // Write to a temporary file next to the output, then move it into place,
    // so a failed run never leaves a half-written output file behind.
    let mut part_name = output.file_name().ok_or("Invalid output path.")?.to_os_string();
    part_name.push(".part");
    let part = output.with_file_name(part_name);

    if let Err(error) = write_output(
        &part,
        &ftyp_box,
        &moov_bytes,
        large_mdat,
        payload,
        &mut source,
        &tracks,
        &plan,
        &order,
        cuts.as_ref(),
        switch,
    ) {
        let _ = fs::remove_file(&part);
        return Err(error);
    }
    drop(source);
    if let Err(error) = fs::rename(&part, &output) {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "Could not move the finished file to {} (is it open in another program?): {error}",
            output.display()
        )
        .into());
    }

    println!("\nDone: {}", output.display());
    Ok(output.to_path_buf())
}

// ---------------------------------------------------------------------------
// A whole folder: combine every video first, then shuffle the combined video
// ---------------------------------------------------------------------------
//
// The videos of the folder are joined end to end without re-encoding: every
// sample (or frame) stays a byte range of its own file, and the tracks of all
// files are simply appended to each other on one timeline. The shuffling that
// follows then works on that one long video exactly as it does for a single
// file, so chunks from different videos get mixed with each other.

/// Extensions of the files that are picked up from a folder.
const VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "m4v", "mov", "mkv", "webm"];

const CUT_SHORT: &str = "The file is cut short (it was probably not copied or downloaded \
     completely). Only the part that is there was used.";

const SETTINGS_IN_STREAM: &str = "The videos do not all use the same codec settings (the same \
     picture size, but different encoder settings). Each clip's settings are written into the \
     video stream where it starts, so the player switches by itself and keeps playing as one video.";

/// What a finished run reports back.
#[allow(dead_code)] // `videos` is only shown by the Windows window
struct ShuffleOutcome {
    path: PathBuf,
    /// How many videos went into the result (1 for a single file).
    videos: usize,
    /// Things worth knowing about the result (differences between the videos).
    notes: Vec<String>,
    /// What was reported while shuffling (how long the chunks really are, cut
    /// points that were left out). The command-line version already printed
    /// these as they happened; the window shows them at the end.
    #[allow(dead_code)] // only shown by the Windows window
    details: Vec<String>,
}

/// Where the combined and shuffled video of a folder is written.
#[allow(dead_code)] // `File` is only used by the command-line version
#[derive(Clone, Copy)]
enum FolderOutput<'a> {
    /// This exact file; its extension (`.mp4`, `.mkv`, `.webm`) picks the format.
    File(&'a Path),
    /// This folder; the file is named after the input folder and never replaces
    /// an existing file. MKV/WebM videos stay MKV/WebM, anything else is MP4.
    Folder(&'a Path),
}

/// Several files that are read as if they were one long file, one after the
/// other. A sample's offset in the combined movie is its offset in its own file
/// plus the place where that file starts. Only the file being read is kept
/// open, so a folder with hundreds of videos does not run into the limit on
/// open files.
struct MultiSource {
    paths: Vec<PathBuf>,
    starts: Vec<u64>,
    lens: Vec<u64>,
    total: u64,
    pos: u64,
    open: Option<(usize, File)>,
}

impl MultiSource {
    fn new() -> Self {
        Self {
            paths: Vec::new(),
            starts: Vec::new(),
            lens: Vec::new(),
            total: 0,
            pos: 0,
            open: None,
        }
    }

    fn add(&mut self, path: PathBuf, len: u64) {
        self.starts.push(self.total);
        self.lens.push(len);
        self.paths.push(path);
        self.total += len;
    }
}

impl Read for MultiSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.total {
            return Ok(0);
        }
        let index = self.starts.partition_point(|&start| start <= self.pos) - 1;
        let local = self.pos - self.starts[index];
        let room = self.lens[index] - local;
        let take = (buf.len() as u64).min(room) as usize;
        if self.open.as_ref().map(|(open, _)| *open) != Some(index) {
            let path = &self.paths[index];
            let file = File::open(path).map_err(|e| {
                io::Error::new(e.kind(), format!("Could not open {}: {e}", path.display()))
            })?;
            self.open = Some((index, file));
        }
        let file = match self.open.as_mut() {
            Some((_, file)) => file,
            None => return Ok(0),
        };
        file.seek(SeekFrom::Start(local))?;
        let got = file.read(&mut buf[..take])?;
        self.pos += got as u64;
        Ok(got)
    }
}

impl Seek for MultiSource {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let target = match from {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(d) => self.total as i128 + d as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before the start of the data",
            ));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }
}

/// File names the way a person sorts them: `clip2` before `clip10`, and no
/// difference between capital and small letters.
fn natural_cmp(a: &str, b: &str) -> Ordering {
    let x: Vec<char> = a.chars().collect();
    let y: Vec<char> = b.chars().collect();
    let (mut i, mut j) = (0usize, 0usize);
    while i < x.len() && j < y.len() {
        if x[i].is_ascii_digit() && y[j].is_ascii_digit() {
            let (si, sj) = (i, j);
            while i < x.len() && x[i].is_ascii_digit() {
                i += 1;
            }
            while j < y.len() && y[j].is_ascii_digit() {
                j += 1;
            }
            let da: String = x[si..i].iter().collect();
            let db: String = y[sj..j].iter().collect();
            let (ta, tb) = (da.trim_start_matches('0'), db.trim_start_matches('0'));
            let order = ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb));
            if order != Ordering::Equal {
                return order;
            }
        } else {
            let lower = |c: char| c.to_lowercase().next().unwrap_or(c);
            let (ca, cb) = (lower(x[i]), lower(y[j]));
            if ca != cb {
                return ca.cmp(&cb);
            }
            i += 1;
            j += 1;
        }
    }
    (x.len() - i)
        .cmp(&(y.len() - j))
        .then_with(|| a.cmp(b))
}

/// True for the names this tool gives its own results: `name_shuffled` and
/// `name_shuffled (2)`. They are left out when a folder is combined, so running
/// the tool twice on the same folder does not feed the first result back in.
fn is_shuffler_output(stem: &str) -> bool {
    let lower = stem.to_lowercase();
    if lower.ends_with("_shuffled") {
        return true;
    }
    if lower.ends_with(')') {
        if let Some(open) = lower.rfind(" (") {
            let number = &lower[open + 2..lower.len() - 1];
            return !number.is_empty()
                && number.chars().all(|c| c.is_ascii_digit())
                && lower[..open].ends_with("_shuffled");
        }
    }
    false
}

/// How many levels of folders inside folders are searched. Far more than any
/// real collection needs; it only stops runaway structures.
const MAX_FOLDER_DEPTH: usize = 64;

/// What `list_videos` found.
struct FoundVideos {
    /// Every video: the name to show (its path below the chosen folder) and its
    /// full path, in the order they are joined.
    videos: Vec<(String, PathBuf)>,
    /// Earlier results of this tool that were left out.
    earlier: Vec<String>,
    /// How many folders inside the chosen one were searched.
    subfolders: usize,
    /// Folders inside the chosen one that could not be searched, and why.
    unreadable: Vec<String>,
    /// How many folders marked Hidden in Windows were skipped.
    hidden_folders: usize,
}

/// Folders that Windows keeps on every drive and that never hold videos.
fn is_system_folder(name: &str) -> bool {
    name.eq_ignore_ascii_case("$RECYCLE.BIN") || name.eq_ignore_ascii_case("System Volume Information")
}

/// True if Windows marks this folder (or file) as Hidden: the "Hidden" box in
/// its Properties window. Other systems have no such mark, so this is always
/// false there (names that start with a dot are skipped separately).
#[cfg(windows)]
fn is_hidden_by_windows(entry: &fs::DirEntry) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    entry
        .metadata()
        .map(|meta| (meta.file_attributes() & FILE_ATTRIBUTE_HIDDEN) != 0)
        .unwrap_or(false)
}

#[cfg(not(windows))]
fn is_hidden_by_windows(_entry: &fs::DirEntry) -> bool {
    false
}

/// Every video in `root` and, continuing folder after folder, in every folder
/// inside it, however deep. In each folder the videos come first (in natural
/// name order), then the folders (in natural name order), each searched in
/// turn. A folder that Windows marks as Hidden (or whose name starts with a
/// dot) is not searched. A folder that cannot be read is skipped and mentioned
/// in the result; only an unreadable `root` is an error.
fn list_videos(root: &Path) -> AppResult<FoundVideos> {
    let mut found = FoundVideos {
        videos: Vec::new(),
        earlier: Vec::new(),
        subfolders: 0,
        unreadable: Vec::new(),
        hidden_folders: 0,
    };
    let mut seen: HashSet<PathBuf> = HashSet::new();
    seen.insert(fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf()));
    search_folder(root, root, 0, &mut seen, &mut found)?;
    Ok(found)
}

fn search_folder(
    folder: &Path,
    root: &Path,
    depth: usize,
    seen: &mut HashSet<PathBuf>,
    found: &mut FoundVideos,
) -> AppResult<()> {
    let shown = |path: &Path| -> String {
        path.strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned()
    };
    let entries = match fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(error) if depth == 0 => {
            return Err(BoxError::from(format!(
                "Could not read the folder {}: {error}",
                folder.display()
            )));
        }
        Err(error) => {
            found.unreadable.push(format!("{} ({error})", shown(folder)));
            return Ok(());
        }
    };
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let mut folders: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if is_system_folder(&name) {
                continue;
            }
            // A folder marked Hidden in Windows is not searched.
            if is_hidden_by_windows(&entry) {
                found.hidden_folders += 1;
                continue;
            }
            folders.push((name, path));
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let extension = path
            .extension()
            .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if !VIDEO_EXTENSIONS.contains(&extension.as_str()) {
            continue;
        }
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if is_shuffler_output(&stem) {
            found.earlier.push(shown(&path));
            continue;
        }
        files.push((name, path));
    }
    files.sort_by(|a, b| natural_cmp(&a.0, &b.0));
    folders.sort_by(|a, b| natural_cmp(&a.0, &b.0));

    for (_, path) in files {
        found.videos.push((shown(&path), path));
    }
    for (_, path) in folders {
        if depth + 1 > MAX_FOLDER_DEPTH {
            found
                .unreadable
                .push(format!("{} (folders nested too deeply)", shown(&path)));
            continue;
        }
        // A shortcut or link that leads back to a folder already searched.
        let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen.insert(key) {
            continue;
        }
        found.subfolders += 1;
        search_folder(&path, root, depth + 1, seen, found)?;
    }
    Ok(())
}

/// A video that could not be read, and why.
struct BrokenVideo {
    /// The name shown for it (its path below the chosen folder).
    name: String,
    path: PathBuf,
    reason: String,
}

/// How a video's picture is stored and how it is meant to be shown.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Picture {
    /// The size of the stored picture.
    coded: (u32, u32),
    /// The size it is shown at: upright, and with square pixels.
    shown: (u32, u32),
    /// The part of the MP4 track matrix that turns or mirrors the picture.
    /// Phones film sideways and have the player turn the video with this.
    turn: [i32; 4],
}

const UPRIGHT: [i32; 4] = [0x0001_0000, 0, 0, 0x0001_0000];

impl Picture {
    /// `display` is only used for its shape: some files give an aspect ratio
    /// there and not a size.
    fn new(coded: (u32, u32), display: (u32, u32), turn: [i32; 4]) -> Self {
        let mut shown = coded;
        let (across, down) = (
            display.0 as u64 * coded.1 as u64,
            display.1 as u64 * coded.0 as u64,
        );
        // Up to 1% off is rounding.
        if across > 0 && down > 0 && across.abs_diff(down) * 100 > down {
            let height = display.1 as u64;
            shown.0 = ((across + height / 2) / height).min(u32::MAX as u64) as u32;
        }
        if turn[0] == 0 && turn[3] == 0 {
            shown = (shown.1, shown.0);
        }
        Picture { coded, shown, turn }
    }

    fn is_upright(&self) -> bool {
        self.turn[1] == 0 && self.turn[2] == 0 && self.turn[0] >= 0 && self.turn[3] >= 0
    }
}

/// Display size and turn from a track header (`tkhd`).
fn track_header_picture(tkhd: &[u8]) -> Option<((u32, u32), [i32; 4])> {
    let matrix = if *tkhd.first()? == 1 { 52 } else { 40 };
    let value = |at: usize| u32_at(tkhd, matrix + at).ok();
    let turn = [
        value(0)? as i32,
        value(4)? as i32,
        value(12)? as i32,
        value(16)? as i32,
    ];
    Some(((value(36)? >> 16, value(40)? >> 16), turn))
}

/// What the check of one video found out about it.
struct Checked {
    /// `None` if the file does not say how big the picture is.
    picture: Option<Picture>,
    /// An MKV that ends too early.
    cut_short: bool,
    /// When the keyframes are shown, and how long the video is, in seconds.
    keyframes: Vec<f64>,
    seconds: f64,
}

/// Reads one video far enough to know that the shuffler can use it: the same
/// first steps the shuffler itself takes (read the file's layout and find the
/// video track).
fn check_video(path: &Path) -> AppResult<Checked> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if is_matroska(&mut file)? {
        let (scale, tracks) = scan_matroska(&mut file, len)?;
        let tick = scale as f64 / 1e9;
        let video = tracks
            .iter()
            .find(|m| m.kind == 1 && !m.frames.is_empty())
            .ok_or("No video track was found in this file.")?;
        let first = video.frames.iter().map(|f| f.pts).min().unwrap_or(0);
        Ok(Checked {
            picture: (video.width > 0 && video.height > 0).then(|| {
                Picture::new(
                    (video.width, video.height),
                    (video.display_width, video.display_height),
                    UPRIGHT,
                )
            }),
            cut_short: matroska_cut_short(&mut file, len)?,
            keyframes: video
                .frames
                .iter()
                .filter(|f| f.key)
                .map(|f| (f.pts - first) as f64 * tick)
                .collect(),
            seconds: mkv_length(video, scale) as f64 * tick,
        })
    } else {
        let (_, moov, tracks, _) = load_mp4(&mut file, len)?;
        for track in &tracks {
            let ends = track.samples.iter().map(|s| s.offset.saturating_add(s.size as u64));
            check_data_fits(ends, track.samples.len(), len)?;
        }
        let coded = split_stsd(&tracks[0].stsd)?
            .first()
            .and_then(|entry| entry_dimensions(entry))
            .filter(|&(w, h)| w > 0 && h > 0);
        let (display, turn) = moov
            .get(tracks[0].index)
            .and_then(|trak| match &trak.body {
                Body::Container(kids) => find_leaf(kids, b"tkhd"),
                Body::Leaf(_) => None,
            })
            .and_then(track_header_picture)
            .unwrap_or(((0, 0), UPRIGHT));
        Ok(Checked {
            picture: coded.map(|coded| Picture::new(coded, display, turn)),
            cut_short: false,
            keyframes: (0..tracks[0].samples.len())
                .filter(|&k| tracks[0].samples[k].sync)
                .map(|k| tracks[0].dts[k] as f64 / tracks[0].timescale as f64)
                .collect(),
            seconds: tracks[0].samples.iter().map(|s| s.dur as f64).sum::<f64>()
                / tracks[0].timescale as f64,
        })
    }
}

/// A file that was copied or downloaded only in part still has its index at the
/// start, so it looks fine until the pictures and sound it points to turn out to
/// lie past the end of the file. `ends` are the end positions of all the
/// samples (or frames) of one track; `count` is how many there are.
fn check_data_fits(ends: impl Iterator<Item = u64>, count: usize, len: u64) -> AppResult<()> {
    let missing = ends.filter(|&end| end > len).count();
    if missing > 0 {
        return Err(format!(
            "The file is cut short: {missing} of {count} pieces of picture or sound lie past the \
             end of the file (it was probably not copied or downloaded completely)."
        )
        .into());
    }
    Ok(())
}

/// Checks one video, treating a reader that panics as a damaged file instead of
/// letting it stop the whole program.
fn check_video_safely(path: &Path) -> std::result::Result<Checked, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_video(path))) {
        Ok(Ok(checked)) => Ok(checked),
        Ok(Err(error)) => Err(error.to_string()),
        Err(_) => Err(String::from(
            "Reading this file caused an internal error, so it is most likely damaged.",
        )),
    }
}

/// Checks every video and returns *all* the ones that cannot be used, instead
/// of stopping at the first, next to what was found out about the others. A
/// file that makes the reader panic counts as broken too.
fn check_videos(videos: &[(String, PathBuf)]) -> (Vec<Checked>, Vec<BrokenVideo>) {
    let mut checked = Vec::new();
    let mut broken = Vec::new();
    for (i, (name, path)) in videos.iter().enumerate() {
        if is_cancelled() {
            break;
        }
        set_progress(format!("Checking video {} of {}", i + 1, videos.len()));
        match check_video_safely(path) {
            Ok(found) => checked.push(found),
            Err(reason) => broken.push(BrokenVideo {
                name: name.clone(),
                path: path.clone(),
                reason,
            }),
        }
    }
    (checked, broken)
}

/// The error that says the list of files to fix has already been written, so
/// the same failure is not listed a second time further up.
#[derive(Debug)]
struct FilesListed(String);

impl std::fmt::Display for FilesListed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for FilesListed {}

/// An error that is about the chosen settings and not about any video, so
/// there is no point in checking the videos again to look for a culprit.
#[derive(Debug)]
struct SettingsProblem(String);

impl std::fmt::Display for SettingsProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for SettingsProblem {}

fn settings_problem(text: impl Into<String>) -> BoxError {
    BoxError::from(SettingsProblem(text.into()))
}

/// A reason squeezed onto one line, for the short message in the window (the
/// text file keeps the full reason).
fn one_line(text: &str) -> String {
    let joined = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if joined.chars().count() > 200 {
        let cut: String = joined.chars().take(200).collect();
        format!("{cut}...")
    } else {
        joined
    }
}

/// What is needed to write the list of files to fix.
struct FailureList<'a> {
    /// Where the text file goes: the output folder.
    dir: PathBuf,
    folder: &'a Path,
    /// How many videos were found in the folder.
    total: usize,
    unreadable_folders: &'a [String],
}

impl<'a> FailureList<'a> {
    fn new(
        output: FolderOutput<'_>,
        folder: &'a Path,
        total: usize,
        unreadable_folders: &'a [String],
    ) -> AppResult<Self> {
        let dir = match output {
            FolderOutput::Folder(dir) => absolutize(dir)?,
            FolderOutput::File(path) => absolutize(path)?
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| folder.to_path_buf()),
        };
        Ok(Self {
            dir,
            folder,
            total,
            unreadable_folders,
        })
    }

    /// Writes the list of files that have to be fixed to a text file in the
    /// output folder (never over an existing file) and returns the error to
    /// show the person. `stage` says what the shuffler was doing when it
    /// failed; `error` is the error that stopped it, when there is one.
    fn write(&self, stage: &str, broken: &[BrokenVideo], error: Option<&str>) -> BoxError {
        if is_cancelled() {
            // Whatever failed did so because the run was being stopped.
            return BoxError::from(Cancelled);
        }
        let total = self.total;
        let stem = self
            .folder
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| String::from("videos"));

        let mut text = String::new();
        text.push_str("SHUFFLE FAILED: FILES THAT NEED TO BE FIXED\n");
        text.push_str("===========================================\n\n");
        text.push_str(&format!("Folder:  {}\n", self.folder.display()));
        text.push_str(&format!(
            "Videos:  {total} found, {} of them cannot be used\n",
            broken.len()
        ));
        text.push_str(&format!("Stopped: {stage}\n"));
        if let Some(error) = error {
            text.push_str(&format!("Error:   {}\n", error.replace('\n', "\n         ")));
        }
        text.push('\n');
        text.push_str(
            "The shuffle did not finish. The shuffler needs every video in the folder to be\n\
             usable, and the files below are not. Repair or replace them (or move them out of\n\
             the folder), then run the shuffler again.\n\n",
        );
        for (number, video) in broken.iter().enumerate() {
            text.push_str(&format!(
                "{}. {}\n   Full path: {}\n   Problem:   {}\n\n",
                number + 1,
                video.name,
                video.path.display(),
                video.reason.replace('\n', "\n              ")
            ));
        }
        if !self.unreadable_folders.is_empty() {
            text.push_str("Folders that could not be searched:\n");
            for skipped in self.unreadable_folders {
                text.push_str(&format!("   {skipped}\n"));
            }
            text.push('\n');
        }
        if cfg!(windows) {
            text = text.replace('\n', "\r\n");
        }

        let saved = fs::create_dir_all(&self.dir).and_then(|_| {
            let path = unique_path(&self.dir, &format!("{stem}_files_to_fix"), "txt");
            fs::write(&path, text.as_bytes()).map(|_| path)
        });

        // The window shows only a few of them; the text file has every one.
        let limit = if saved.is_ok() { 5 } else { broken.len() };
        let mut shown: Vec<String> = broken
            .iter()
            .take(limit)
            .map(|video| format!("  - {}: {}", video.name, one_line(&video.reason)))
            .collect();
        if broken.len() > limit {
            shown.push(format!("  ... and {} more", broken.len() - limit));
        }
        let saved_note = match saved {
            Ok(path) => format!(
                "The full list of files to fix was saved to:\n{}",
                path.display()
            ),
            Err(error) => format!("The list of files to fix could not be saved ({error})."),
        };
        BoxError::from(FilesListed(format!(
            "{} of {total} video(s) could not be used ({stage}), so the shuffle did not finish:\n{}\n\n{saved_note}",
            broken.len(),
            shown.join("\n")
        )))
    }
}

/// Finds the videos that have a different amount of sound than most of the
/// others (videos with and without sound cannot be joined without gaps in the
/// sound). When the two groups are equally big, the ones without sound are
/// listed. Empty if all videos have the same tracks.
fn find_sound_mismatch(movies: &[LoadedMovie], originals: &[(String, PathBuf)]) -> Vec<BrokenVideo> {
    let mut counts: Vec<(usize, usize)> = Vec::new(); // (tracks, how many videos)
    for movie in movies {
        match counts.iter_mut().find(|(tracks, _)| *tracks == movie.tracks.len()) {
            Some(entry) => entry.1 += 1,
            None => counts.push((movie.tracks.len(), 1)),
        }
    }
    if counts.len() < 2 {
        return Vec::new();
    }
    let (wanted, how_many) = counts
        .iter()
        .copied()
        .max_by_key(|&(tracks, n)| (n, tracks))
        .unwrap_or((0, 0));
    let total = movies.len();
    let wanted_audio = wanted.saturating_sub(1);
    movies
        .iter()
        .enumerate()
        .filter(|(_, movie)| movie.tracks.len() != wanted)
        .map(|(i, movie)| {
            let audio = movie.tracks.len().saturating_sub(1);
            let reason = if audio == 0 {
                format!(
                    "This video has no sound, but {how_many} of the {total} videos do. Videos \
                     with and without sound cannot be joined."
                )
            } else if wanted_audio == 0 {
                format!(
                    "This video has sound, but {how_many} of the {total} videos have none. \
                     Videos with and without sound cannot be joined."
                )
            } else {
                format!(
                    "This video has {audio} audio track(s), but {how_many} of the {total} videos \
                     have {wanted_audio}."
                )
            };
            BrokenVideo {
                name: movie.name.clone(),
                path: originals[i].1.clone(),
                reason,
            }
        })
        .collect()
}

/// `<stem>.<ext>` in `dir`, or `<stem> (2).<ext>`, `<stem> (3).<ext>` ... if that
/// name is taken.
fn unique_path(dir: &Path, stem: &str, extension: &str) -> PathBuf {
    let mut number = 1u32;
    loop {
        let name = if number == 1 {
            format!("{stem}.{extension}")
        } else {
            format!("{stem} ({number}).{extension}")
        };
        let candidate = dir.join(name);
        if !candidate.exists() {
            return candidate;
        }
        number += 1;
    }
}

fn rescale_u64(value: u64, from: u32, to: u32) -> u64 {
    if from == to {
        return value;
    }
    let scaled = (value as u128 * to as u128 + from as u128 / 2) / from as u128;
    scaled.min(u64::MAX as u128) as u64
}

fn rescale_i64(value: i64, from: u32, to: u32) -> i64 {
    let magnitude = rescale_u64(value.unsigned_abs(), from, to).min(i64::MAX as u64) as i64;
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}

// ----- Combining MP4-style movies ------------------------------------------------

/// One video of the folder, read into the MP4 model.
struct LoadedMovie {
    name: String,
    ftyp: Option<Vec<u8>>,
    moov: Vec<Mp4Box>,
    /// The video track first, then the audio track if there is one.
    tracks: Vec<Track>,
    skipped: usize,
    /// Where this file starts inside the combined source.
    base: u64,
}

/// The entries of an `stsd` payload, each with its own size and type header.
fn split_stsd(stsd: &[u8]) -> AppResult<Vec<Vec<u8>>> {
    let count = u32_at(stsd, 4)? as usize;
    if count > 4096 {
        return Err(CORRUPT.into());
    }
    let mut entries = Vec::new();
    let mut pos = 8usize;
    for _ in 0..count {
        let size = u32_at(stsd, pos)? as usize;
        if size < 8 {
            return Err(CORRUPT.into());
        }
        entries.push(slice_at(stsd, pos, size)?.to_vec());
        pos += size;
    }
    Ok(entries)
}

/// Width and height stored in a video sample entry.
fn entry_dimensions(entry: &[u8]) -> Option<(u32, u32)> {
    let w = entry.get(32..34)?;
    let h = entry.get(34..36)?;
    Some((
        u16::from_be_bytes([w[0], w[1]]) as u32,
        u16::from_be_bytes([h[0], h[1]]) as u32,
    ))
}

/// Length of an MPEG-4 descriptor length field starting at `pos`: (value, bytes).
fn descriptor_length(data: &[u8], pos: usize) -> Option<(usize, usize)> {
    let mut value = 0usize;
    for i in 0..4 {
        let byte = *data.get(pos + i)?;
        value = (value << 7) | (byte & 0x7F) as usize;
        if byte & 0x80 == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Blank the buffer size and bitrate fields inside the payload of an `esds` box.
/// They describe the stream's bitrate, not how to decode it, and differ from
/// file to file even when the audio settings are the same.
fn blank_esds_bitrates(payload: &mut [u8]) -> Option<()> {
    let mut pos = 4; // version and flags
    if *payload.get(pos)? != 0x03 {
        return None;
    }
    pos += 1;
    let (_, used) = descriptor_length(payload, pos)?;
    pos += used;
    let flags = *payload.get(pos + 2)?;
    pos += 3;
    if flags & 0x80 != 0 {
        pos += 2;
    }
    if flags & 0x40 != 0 {
        pos += 1 + *payload.get(pos)? as usize;
    }
    if flags & 0x20 != 0 {
        pos += 2;
    }
    if *payload.get(pos)? != 0x04 {
        return None;
    }
    pos += 1;
    let (_, used) = descriptor_length(payload, pos)?;
    pos += used;
    // object type, stream type, then buffer size (3), max bitrate (4), average (4)
    payload.get_mut(pos + 2..pos + 13)?.fill(0);
    Some(())
}

/// A sample entry with the parts removed that vary between files without
/// changing how the stream is decoded (`btrt`, bitrates in `esds`). Two entries
/// with the same canonical form are the same codec setup.
fn canonical_entry(entry: &[u8], is_video: bool) -> Vec<u8> {
    let start = if is_video {
        86
    } else {
        match entry.get(16..18).map(|v| u16::from_be_bytes([v[0], v[1]])) {
            Some(0) => 36,
            Some(1) => 52,
            Some(2) => 72,
            _ => return entry.to_vec(),
        }
    };
    if entry.len() < start {
        return entry.to_vec();
    }
    let mut out = entry[..start].to_vec();
    let mut pos = start;
    while pos + 8 <= entry.len() {
        let size = match u32_at(entry, pos) {
            Ok(size) => size as usize,
            Err(_) => return entry.to_vec(),
        };
        if size < 8 || pos + size > entry.len() {
            return entry.to_vec();
        }
        let typ = &entry[pos + 4..pos + 8];
        if typ == b"btrt" {
            // dropped
        } else if typ == b"esds" {
            let mut copy = entry[pos..pos + size].to_vec();
            let _ = blank_esds_bitrates(&mut copy[8..]);
            out.extend_from_slice(&copy);
        } else {
            out.extend_from_slice(&entry[pos..pos + size]);
        }
        pos += size;
    }
    out.extend_from_slice(&entry[pos..]);
    out
}

struct CombinedTrack {
    track: Track,
    /// Position in the combined track (in its timescale) where each video
    /// starts, plus the end of the last one.
    starts: Vec<u64>,
    /// The distinct sample descriptions that ended up in the track.
    entries: Vec<Vec<u8>>,
}

/// Append track number `slot` of every video to one track.
///
/// `video_starts` is `None` for the video track. For an audio track it holds the
/// video track's start times and timescale: every video's audio is cut or
/// stretched (at its last sample) to exactly the length of that video's picture,
/// so sound and picture cannot drift apart over many files.
fn combine_slot(
    movies: &[LoadedMovie],
    slot: usize,
    video_starts: Option<(&[u64], u32)>,
) -> AppResult<CombinedTrack> {
    let first = &movies[0].tracks[slot];
    let target_scale = first.timescale;

    let mut entries: Vec<Vec<u8>> = Vec::new();
    let mut canon: Vec<Vec<u8>> = Vec::new();
    let mut samples: Vec<Sample> = Vec::new();
    let mut starts: Vec<u64> = Vec::with_capacity(movies.len() + 1);
    // Index of the first sample of every video.
    let mut firsts: Vec<usize> = Vec::with_capacity(movies.len());
    let mut clock = 0u64;
    let mut any_ctts = false;
    let mut any_stss = false;
    let mut ctts_header: Option<[u8; 4]> = None;
    let mut signed_ctts = false;
    // Composition offset of every sample (picture time minus decode time).
    let mut offsets: Vec<i64> = Vec::new();
    // Where the first picture of the first video appears, relative to its
    // decode time. Every other video is shifted to the same convention.
    let mut reference_delay = 0i64;

    for (index, movie) in movies.iter().enumerate() {
        let track = &movie.tracks[slot];
        any_ctts |= track.has_ctts;
        any_stss |= track.has_stss;
        if track.has_ctts {
            if ctts_header.is_none() {
                ctts_header = Some(track.ctts_header);
            }
            signed_ctts |= track.ctts_header[0] == 1;
        }

        // Merge the codec setups; samples are renumbered to match.
        let mut map: Vec<u32> = Vec::new();
        for entry in split_stsd(&track.stsd)? {
            let plain = canonical_entry(&entry, slot == 0);
            let position = match canon.iter().position(|c| *c == plain) {
                Some(position) => position,
                None => {
                    canon.push(plain);
                    entries.push(entry);
                    entries.len() - 1
                }
            };
            map.push(position as u32 + 1);
        }

        let target = video_starts.map(|(starts_v, scale_v)| {
            rescale_u64(starts_v[index + 1], scale_v, target_scale)
                .saturating_sub(rescale_u64(starts_v[index], scale_v, target_scale))
        });
        let signed_here = track.has_ctts && track.ctts_header[0] == 1;

        starts.push(clock);
        firsts.push(samples.len());
        let first_sample = samples.len();
        let mut source_end: u128 = 0;
        let mut written = 0u64;
        for sample in &track.samples {
            if let Some(limit) = target {
                if written >= limit && samples.len() > first_sample {
                    break; // the sound runs longer than the picture: cut it
                }
            }
            source_end += sample.dur as u128;
            let end = if track.timescale == target_scale {
                source_end as u64
            } else {
                rescale_u64(source_end.min(u64::MAX as u128) as u64, track.timescale, target_scale)
            };
            let dur = end.saturating_sub(written).min(u32::MAX as u64) as u32;
            written = end;

            let offset = if !track.has_ctts {
                0
            } else {
                let raw = if signed_here {
                    sample.cts as i32 as i64
                } else {
                    sample.cts as i64
                };
                rescale_i64(raw, track.timescale, target_scale)
            };
            offsets.push(offset);
            let desc = *map
                .get((sample.desc as usize).wrapping_sub(1))
                .ok_or(CORRUPT)?;
            samples.push(Sample {
                offset: sample.offset + movie.base,
                size: sample.size,
                dur,
                cts: 0, // filled in below, once all offsets are known
                sync: sample.sync,
                desc,
            });
        }
        if samples.len() == first_sample {
            return Err(format!("{} has no usable samples.", movie.name).into());
        }
        if let Some(limit) = target {
            // The sound is shorter (a gap) or a little longer than the picture:
            // the last sample takes up the difference. Less than one frame is
            // left alone, because a player plays a whole frame anyway; only the
            // next video's place in `dts` counts (see `fit_sound`).
            let last = samples.last_mut().ok_or(CORRUPT)?;
            let missing = limit as i64 - written as i64;
            if missing.unsigned_abs() > last.dur as u64 {
                last.dur = (last.dur as i64 + missing).clamp(1, u32::MAX as i64) as u32;
            }
            written = limit;
        }

        // Every encoder picks its own constant delay between decode time and
        // picture time (it makes room for B-frames). Joined as they are, two
        // videos with different delays would show one frame twice or skip one
        // at the join, so each video is moved to the first video's convention.
        if any_ctts {
            let mut at = 0i64;
            let mut earliest = i64::MAX;
            for k in first_sample..samples.len() {
                earliest = earliest.min(at + offsets[k]);
                at += samples[k].dur as i64;
            }
            if index == 0 {
                reference_delay = earliest;
            } else if earliest != reference_delay {
                for value in offsets[first_sample..].iter_mut() {
                    *value += reference_delay - earliest;
                }
            }
        }
        clock += written;
    }
    starts.push(clock);

    // Version 1 of `ctts` holds signed values, and a version 0 value always fits
    // in it, so one signed movie (or one negative offset) makes the box signed.
    let negative = offsets.iter().any(|&v| v < 0);
    let header = if signed_ctts || negative {
        [1, 0, 0, 0]
    } else {
        ctts_header.unwrap_or([0; 4])
    };
    for (sample, &value) in samples.iter_mut().zip(&offsets) {
        sample.cts = if header[0] == 1 {
            value.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32
        } else {
            value.clamp(0, u32::MAX as i64) as u32
        };
    }
    let mut dts = Vec::with_capacity(samples.len());
    for (index, &first) in firsts.iter().enumerate() {
        let end = firsts.get(index + 1).copied().unwrap_or(samples.len());
        let mut at = starts[index];
        for sample in &samples[first..end] {
            // The whole track stays in order, also where a video's last frame
            // of sound reaches into the next video.
            dts.push(at.min(starts[index + 1]));
            at += sample.dur as u64;
        }
    }
    let mut stsd = vec![0u8; 4];
    push_u32(&mut stsd, entries.len() as u32);
    for entry in &entries {
        stsd.extend_from_slice(entry);
    }
    Ok(CombinedTrack {
        track: Track {
            index: first.index,
            timescale: target_scale,
            stsd,
            has_ctts: any_ctts,
            ctts_header: header,
            has_stss: any_stss,
            samples,
            dts,
        },
        starts,
        entries,
    })
}

/// The start of an edit list (`edts` payload): the length of the empty entries
/// at its beginning (movie ticks) and the media time the first real one shows.
fn read_edts(edts: &[u8]) -> Option<(u64, i64)> {
    let mut pos = 0usize;
    let mut elst: Option<&[u8]> = None;
    while pos + 8 <= edts.len() {
        let size = u32_at(edts, pos).ok()? as usize;
        if size < 8 || pos + size > edts.len() {
            return None;
        }
        if &edts[pos + 4..pos + 8] == b"elst" {
            elst = Some(&edts[pos + 8..pos + size]);
            break;
        }
        pos += size;
    }
    let elst = elst?;
    let version = *elst.first()?;
    let count = u32_at(elst, 4).ok()? as usize;
    let entry_len = if version == 1 { 20 } else { 12 };
    let mut empty = 0u64;
    for i in 0..count.min(64) {
        let at = 8 + i * entry_len;
        let (length, time) = if version == 1 {
            (u64_at(elst, at).ok()?, u64_at(elst, at + 8).ok()? as i64)
        } else {
            (u32_at(elst, at).ok()? as u64, u32_at(elst, at + 4).ok()? as i32 as i64)
        };
        if time >= 0 {
            return Some((empty, time));
        }
        empty = empty.saturating_add(length);
    }
    Some((empty, 0))
}

/// An `elst` box that waits for `empty` (left out if 0) and then shows
/// `duration` (both in movie ticks) of the track from `media_time` on.
fn elst_box(empty: u64, duration: u64, media_time: i64) -> Vec<u8> {
    let mut entries = vec![(duration, media_time)];
    if empty > 0 {
        entries.insert(0, (empty, -1));
    }
    let short = entries
        .iter()
        .all(|&(length, time)| length <= u32::MAX as u64 && time <= i32::MAX as i64);
    let mut body: Vec<u8> = vec![if short { 0 } else { 1 }, 0, 0, 0];
    push_u32(&mut body, entries.len() as u32);
    for (length, time) in entries {
        if short {
            push_u32(&mut body, length as u32);
            body.extend_from_slice(&(time as i32).to_be_bytes());
        } else {
            body.extend_from_slice(&length.to_be_bytes());
            body.extend_from_slice(&time.to_be_bytes());
        }
        body.extend_from_slice(&1u16.to_be_bytes()); // normal speed
        body.extend_from_slice(&0u16.to_be_bytes());
    }
    make_box(b"elst", &body)
}

/// A new `edts` (edit list) payload that shows the whole track: the start delay
/// of the original list is kept, empty edits and the old lengths are dropped.
fn rebuilt_edts(old: &[u8], duration: u64) -> Option<Vec<u8>> {
    let (_, media_time) = read_edts(old)?;
    Some(elst_box(0, duration, media_time))
}

/// Overwrite the duration field of an `mvhd`, `tkhd` or `mdhd`; the positions
/// are where it sits in a version 0 and in a version 1 box.
fn set_duration_field(bytes: &mut [u8], v0: usize, v1: usize, value: u64) {
    let version = bytes.first().copied().unwrap_or(0);
    if version == 1 {
        if let Some(field) = bytes.get_mut(v1..v1 + 8) {
            field.copy_from_slice(&value.to_be_bytes());
        }
    } else if let Some(field) = bytes.get_mut(v0..v0 + 4) {
        field.copy_from_slice(&(value.min(u32::MAX as u64) as u32).to_be_bytes());
    }
}

/// The movie header, track headers, media headers and edit lists of the first
/// video still describe that one video; give them the length of the combined
/// movie, or players would stop playing after the first video's length.
fn patch_movie_durations(template: &mut [Mp4Box], tracks: &[Track]) {
    let movie_scale = movie_timescale(template);
    let mut movie_end = 0u64;
    for (position, b) in template.iter_mut().enumerate() {
        if &b.typ != b"trak" {
            continue;
        }
        let track = match tracks.iter().find(|t| t.index == position) {
            Some(track) => track,
            None => continue,
        };
        let total = track.dts.last().copied().unwrap_or(0)
            + track.samples.last().map_or(0, |s| s.dur as u64);
        let in_movie = rescale_u64(total, track.timescale, movie_scale);
        movie_end = movie_end.max(in_movie);
        let kids = match &mut b.body {
            Body::Container(kids) => kids,
            Body::Leaf(_) => continue,
        };
        let mut drop_edts = false;
        for kid in kids.iter_mut() {
            match (&kid.typ, &mut kid.body) {
                (b"tkhd", Body::Leaf(bytes)) => set_duration_field(bytes, 20, 28, in_movie),
                (b"mdia", Body::Container(inner)) => {
                    for item in inner.iter_mut() {
                        if let (b"mdhd", Body::Leaf(bytes)) = (&item.typ, &mut item.body) {
                            set_duration_field(bytes, 16, 24, total);
                        }
                    }
                }
                (b"edts", Body::Leaf(bytes)) => match rebuilt_edts(bytes, in_movie) {
                    Some(new_payload) => *bytes = new_payload,
                    None => drop_edts = true,
                },
                _ => {}
            }
        }
        if drop_edts {
            kids.retain(|kid| &kid.typ != b"edts");
        }
    }
    for b in template.iter_mut() {
        if &b.typ == b"mvhd" {
            if let Body::Leaf(bytes) = &mut b.body {
                set_duration_field(bytes, 16, 24, movie_end);
            }
        }
    }
}

fn describe_sizes(entries: &[Vec<u8>]) -> Option<String> {
    let mut sizes: Vec<(u32, u32)> = Vec::new();
    for entry in entries {
        if let Some(size) = entry_dimensions(entry) {
            if !sizes.contains(&size) {
                sizes.push(size);
            }
        }
    }
    if sizes.len() < 2 {
        return None;
    }
    Some(
        sizes
            .iter()
            .map(|(w, h)| format!("{w}x{h}"))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// The `ftyp` payload, the `moov` template, the tracks (video first) and the
/// number of tracks that were left out, all as from `load_mp4`; then the
/// settings to write into the video stream, if the videos need that.
type CombinedMovie = (
    Option<Vec<u8>>,
    Vec<Mp4Box>,
    Vec<Track>,
    usize,
    Option<ParamSwitch>,
);

/// Videos of the same codec and picture size that only differ in their encoder
/// settings can share one sample description; every video's own settings then go
/// into the stream (see `ParamSwitch`). With a description each, VLC restarts
/// its decoder at every join between them: the picture hangs, sound drops out
/// and pictures that come too late are skipped.
///
/// `None` if the videos are too different for that (or if there is no need).
fn share_description(movies: &[LoadedMovie], entries: &[Vec<u8>]) -> Option<ParamSwitch> {
    if entries.len() < 2 {
        return None;
    }
    let mut shared: Option<(ParamSwitch, Vec<u8>)> = None;
    for movie in movies {
        let own = split_stsd(&movie.tracks[0].stsd).ok()?;
        let entry = match own.as_slice() {
            [entry] => entry,
            _ => return None,
        };
        let (config, hevc) = entry_config(entry)?;
        let length_size = NalLayout::new(config, hevc)?.length_size;
        // Everything that has to be the same: picture size and pixel shape.
        let mut shape = entry.get(32..36)?.to_vec();
        shape.extend(entry_child(entry, b"pasp").filter(|p| p.len() == 8).map_or_else(
            || vec![1, 1],
            |p| if p[..4] == p[4..] { vec![1, 1] } else { p.to_vec() },
        ));
        let (switch, first_shape) = shared.get_or_insert_with(|| {
            let switch = ParamSwitch {
                hevc,
                length_size,
                bases: Vec::new(),
                sets: Vec::new(),
            };
            (switch, shape.clone())
        });
        if switch.hevc != hevc || switch.length_size != length_size || *first_shape != shape {
            return None;
        }
        switch.bases.push(movie.base);
        switch.sets.push(parameter_sets(config, hevc)?);
    }
    shared.map(|(switch, _)| switch)
}

/// Join the videos into one MP4-style movie.
fn combine_movies(
    movies: Vec<LoadedMovie>,
    notes: &mut Vec<String>,
) -> AppResult<CombinedMovie> {
    let wanted = movies[0].tracks.len();
    if movies.iter().any(|m| m.tracks.len() != wanted) {
        let with_sound = |m: &&LoadedMovie| m.tracks.len() > 1;
        let (with, without): (Vec<&LoadedMovie>, Vec<&LoadedMovie>) =
            movies.iter().partition(with_sound);
        let names = |list: &[&LoadedMovie]| {
            list.iter()
                .take(5)
                .map(|m| m.name.clone())
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(format!(
            "Some of these videos have sound and some do not, so they cannot be joined without \
             leaving gaps in the sound. Without sound: {}{}. With sound: {}{}.",
            names(&without),
            if without.len() > 5 { ", ..." } else { "" },
            names(&with),
            if with.len() > 5 { ", ..." } else { "" },
        )
        .into());
    }

    let mut video = combine_slot(&movies, 0, None)?;
    let switch = share_description(&movies, &video.entries);
    if switch.is_some() {
        video.entries.truncate(1);
        video.track.stsd = vec![0u8; 4];
        push_u32(&mut video.track.stsd, 1);
        video.track.stsd.extend_from_slice(&video.entries[0]);
        for sample in video.track.samples.iter_mut() {
            sample.desc = 1;
        }
        notes.push(String::from(SETTINGS_IN_STREAM));
    }
    let mut tracks = vec![video.track];
    let mut audio_entries: Vec<Vec<Vec<u8>>> = Vec::new();
    for slot in 1..wanted {
        let combined = combine_slot(&movies, slot, Some((&video.starts, tracks[0].timescale)))?;
        audio_entries.push(combined.entries);
        tracks.push(combined.track);
    }

    if let Some(sizes) = describe_sizes(&video.entries) {
        notes.push(format!(
            "The videos do not all have the same picture size ({sizes}). They were joined anyway \
             and each keeps its own settings, but a player has to start the picture over every \
             time the size changes (VLC treats it like opening a new video: the file name and \
             the control bar pop up and playback stalls briefly). That cannot be avoided \
             without re-encoding. For smooth playback, only combine videos with the same \
             picture size, or convert them all to one size first."
        ));
    } else if video.entries.len() > 1 {
        notes.push(String::from(
            "Some videos use different video codec settings than the first one. They were joined \
             anyway and each keeps its own settings, but a player may start the picture over \
             where the settings change (VLC treats that like opening a new video). Videos that \
             all use the same codec (for example H.264) avoid this.",
        ));
    }
    if audio_entries.iter().any(|entries| entries.len() > 1) {
        notes.push(String::from(
            "The sound is not the same format in every video (for example a different sample \
             rate). It was joined anyway, but some players may play it wrongly after a change.",
        ));
    }

    let skipped: usize = movies.iter().map(|m| m.skipped).sum();
    let mut movies = movies;
    let mut ftyp: Option<Vec<u8>> = None;
    for movie in movies.iter_mut() {
        if ftyp.is_none() {
            ftyp = movie.ftyp.take();
        }
    }
    let mut template = movies.swap_remove(0).moov;
    patch_movie_durations(&mut template, &tracks);
    Ok((ftyp, template, tracks, skipped, switch))
}

// ----- Combining Matroska files --------------------------------------------------

/// Convert a time between two timecode scales (nanoseconds per unit).
fn convert_timecode(value: i64, from: u64, to: u64) -> i64 {
    if from == to {
        return value;
    }
    let scaled = (value as i128 * from as i128 + to as i128 / 2 * value.signum() as i128)
        / to as i128;
    scaled.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Length of a track in timecode units: first presentation time to the end of
/// the last frame.
fn mkv_length(m: &MkvTrack, scale: u64) -> i64 {
    let mut times: Vec<i64> = m.frames.iter().map(|f| f.pts).collect();
    times.sort_unstable();
    let n = times.len();
    if n == 0 {
        return 0;
    }
    let previous = if n >= 2 { times[n - 1] - times[n - 2] } else { 0 };
    let last = m.frames.last().map_or(0, |f| f.dur as i64);
    let default_ticks = (m.default_duration / scale) as i64;
    let gap = if last > 0 {
        last
    } else if default_ticks > 0 {
        default_ticks
    } else {
        previous.max(1)
    };
    times[n - 1] - times[0] + gap
}

/// One file as the combiner sees it.
struct OpenedVideo {
    name: String,
    path: PathBuf,
    len: u64,
    matroska: bool,
}

/// Join Matroska files into one set of tracks that can be shuffled and written
/// as Matroska again. All audio tracks are kept. This only works if the files
/// have the same layout (the same codecs and codec setup, track for track);
/// otherwise `Ok(Err(reason))` says what differs.
fn combine_matroska(
    opened: &[OpenedVideo],
    bases: &[u64],
) -> AppResult<std::result::Result<(u64, Vec<MkvTrack>, Option<ParamSwitch>), String>> {
    let mut parts: Vec<(u64, Vec<MkvTrack>)> = Vec::new();
    for o in opened.iter() {
        let mut file = File::open(&o.path)
            .map_err(|e| BoxError::from(format!("Could not open {}: {e}", o.path.display())))?;
        let (scale, all) = scan_matroska(&mut file, o.len)
            .map_err(|e| BoxError::from(format!("{}: {e}", o.name)))?;
        let mut video: Option<MkvTrack> = None;
        let mut audio: Vec<MkvTrack> = Vec::new();
        for m in all {
            if m.frames.is_empty() {
                continue;
            }
            match m.kind {
                1 if video.is_none() => video = Some(m),
                2 => audio.push(m),
                _ => {}
            }
        }
        let video = video
            .ok_or_else(|| BoxError::from(format!("No video track was found in {}.", o.name)))?;
        let mut picked = vec![video];
        picked.extend(audio);
        parts.push((scale, picked));
    }

    // Same layout in every file?
    for (i, (_, tracks)) in parts.iter().enumerate().skip(1) {
        let first = &parts[0].1;
        if tracks.len() != first.len() {
            return Ok(Err(format!(
                "{} has {} audio track(s) but {} has {}",
                opened[i].name,
                tracks.len() - 1,
                opened[0].name,
                first.len() - 1
            )));
        }
        for (slot, (a, b)) in first.iter().zip(tracks).enumerate() {
            // Two H.264 (or two H.265) videos of the same picture size may
            // differ in their codec setup: the setup is then sent inside the
            // stream where the clips change (see `ParamSwitch`).
            let in_band = slot == 0
                && a.encoding.is_none()
                && a.kind == 1
                && a.codec == b.codec
                && nal_length_size(a).is_some()
                && nal_length_size(a) == nal_length_size(b)
                && a.width == b.width
                && a.height == b.height
                && a.display_width == b.display_width
                && a.display_height == b.display_height;
            let same = a.codec == b.codec
                && a.encoding == b.encoding
                && (a.private == b.private || in_band)
                && a.width == b.width
                && a.height == b.height
                && a.display_width == b.display_width
                && a.display_height == b.display_height
                && a.channels == b.channels
                && a.bit_depth == b.bit_depth
                && a.rate == b.rate;
            if !same {
                return Ok(Err(format!(
                    "{} uses different {} settings than {}",
                    opened[i].name,
                    if a.kind == 1 { "video" } else { "audio" },
                    opened[0].name
                )));
            }
        }
    }

    // Do the videos differ in their codec setup? Then the setup of each clip
    // is written into the stream where the clips change.
    let mut switch: Option<ParamSwitch> = None;
    if parts.iter().any(|(_, t)| t[0].private != parts[0].1[0].private) {
        let first = &parts[0].1[0];
        let (hevc, length_size) = match (in_band_codec(&first.codec), nal_length_size(first)) {
            (Some(hevc), Some(size)) => (hevc, size),
            _ => return Ok(Err(String::from("the video setups differ"))),
        };
        let mut sets: Vec<Vec<u8>> = Vec::new();
        for (i, (_, tracks)) in parts.iter().enumerate() {
            match parameter_sets(&tracks[0].private, hevc) {
                Some(bytes) => sets.push(bytes),
                None => {
                    return Ok(Err(format!(
                        "the video setup of {} could not be read",
                        opened[i].name
                    )))
                }
            }
        }
        switch = Some(ParamSwitch {
            hevc,
            length_size,
            bases: bases.to_vec(),
            sets,
        });
    }

    let scale0 = parts[0].0;
    let slots = parts[0].1.len();
    let mut frames: Vec<Vec<Frame>> = (0..slots).map(|_| Vec::new()).collect();
    let mut start = 0i64;
    for (i, (scale, tracks)) in parts.iter().enumerate() {
        // Time zero of this file is where its picture starts; sound that starts
        // before the picture, or runs on past its end, is cut off.
        let zero = tracks[0].frames.iter().map(|f| f.pts).min().unwrap_or(0);
        let length = convert_timecode(mkv_length(&tracks[0], *scale), *scale, scale0);
        for (slot, m) in tracks.iter().enumerate() {
            for f in &m.frames {
                let relative = f.pts - zero;
                let local = convert_timecode(relative, *scale, scale0);
                if slot > 0 && (relative < 0 || local >= length) {
                    continue;
                }
                frames[slot].push(Frame {
                    pts: start + local,
                    offset: f.offset + bases[i],
                    size: f.size,
                    key: f.key,
                    dur: convert_timecode(f.dur as i64, *scale, scale0)
                        .clamp(0, u32::MAX as i64) as u32,
                });
            }
        }
        start += length;
    }

    let mut first_file = parts.swap_remove(0).1;
    for (slot, m) in first_file.iter_mut().enumerate() {
        m.frames = std::mem::take(&mut frames[slot]);
        if m.frames.is_empty() {
            return Ok(Err(String::from("an audio track would be empty")));
        }
    }
    Ok(Ok((scale0, first_file, switch)))
}

// ----- Putting small videos into a 1080p frame ------------------------------------

/// The frame size every smaller video of a folder is placed in.
const FULL_HD: (u32, u32) = (1920, 1080);

/// True for a picture that fits inside 1920x1080 without being exactly that.
fn needs_full_hd(size: (u32, u32)) -> bool {
    let (w, h) = size;
    w > 0 && h > 0 && w <= FULL_HD.0 && h <= FULL_HD.1 && size != FULL_HD
}

/// How a picture of `width` x `height` is placed in the 1920x1080 frame: the
/// size it is shown at and where its top left corner goes, so the black bars
/// end up evenly on all sides. A picture that fits in the frame is NOT scaled
/// up: it keeps its own size (only made even if it was odd, as the video format
/// needs). Only a picture bigger than the frame, which does not normally get
/// here, is scaled down to fit. All values are even.
fn letterbox(width: u32, height: u32, frame: (u32, u32)) -> (u32, u32, u32, u32) {
    let (frame_w, frame_h) = frame;
    let (w, h) = (width.max(1) as u64, height.max(1) as u64);
    let (scaled_w, scaled_h) = if w <= frame_w as u64 && h <= frame_h as u64 {
        (w as u32, h as u32)
    } else if w * frame_h as u64 >= h * frame_w as u64 {
        (frame_w, ((frame_w as u64 * h + w / 2) / w) as u32)
    } else {
        (((frame_h as u64 * w + h / 2) / h) as u32, frame_h)
    };
    let scaled_w = scaled_w.clamp(2, frame_w) & !1;
    let scaled_h = scaled_h.clamp(2, frame_h) & !1;
    let x = ((frame_w - scaled_w) / 2) & !1;
    let y = ((frame_h - scaled_h) / 2) & !1;
    (scaled_w, scaled_h, x, y)
}

/// Which videos have to be converted to a 1920x1080 frame (index and the size
/// they are shown at): the ones that are smaller, and the ones a player has to
/// turn, because a joined video can only be turned as a whole. If all of them
/// are turned the same way and are equally big they fit together as they are.
fn videos_to_convert(pictures: &[Option<Picture>]) -> Vec<(usize, (u32, u32))> {
    let alike = pictures.windows(2).all(|pair| pair[0] == pair[1]);
    let turned = |picture: &Picture| !picture.is_upright();
    if alike && pictures.first().and_then(Option::as_ref).map_or(false, turned) {
        return Vec::new();
    }
    pictures
        .iter()
        .enumerate()
        .filter_map(|(i, picture)| {
            let picture = picture.as_ref()?;
            let small = picture.shown.0 <= FULL_HD.0
                && picture.shown.1 <= FULL_HD.1
                && needs_full_hd(picture.coded);
            (turned(picture) || small || needs_full_hd(picture.shown)).then_some((i, picture.shown))
        })
        .collect()
}

#[cfg(windows)]
fn hide_window(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
}

#[cfg(not(windows))]
fn hide_window(_command: &mut Command) {}

/// FFmpeg, from next to this program or from the PATH.
fn find_ffmpeg() -> Option<PathBuf> {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Some(dir) = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let mut probe = Command::new("ffmpeg");
    probe
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_window(&mut probe);
    match probe.status() {
        Ok(status) if status.success() => Some(PathBuf::from("ffmpeg")),
        _ => None,
    }
}

/// Runs a program and returns how it ended and what it wrote to its error
/// output. If the run is cancelled the program is stopped.
///
/// The program is FFmpeg with `-progress pipe:1`; how far it is with a video of
/// `seconds` is shown after `label`.
fn run_until_cancelled(
    command: &mut Command,
    label: &str,
    seconds: f64,
) -> io::Result<(process::ExitStatus, Vec<u8>)> {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // Read on the side, so a program that writes a lot never has to wait.
    let mut pipe = child.stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        if let Some(pipe) = pipe.as_mut() {
            let _ = pipe.read_to_end(&mut text);
        }
        text
    });
    let percent = Arc::new(AtomicU64::new(0));
    let progress = child.stdout.take().map(|pipe| {
        let percent = Arc::clone(&percent);
        std::thread::spawn(move || {
            for line in io::BufReader::new(pipe).lines().map_while(Result::ok) {
                let time = line.strip_prefix("out_time_us=").and_then(|v| v.trim().parse::<f64>().ok());
                if let Some(time) = time.filter(|_| seconds > 0.0) {
                    let done = (time / 1e4 / seconds).clamp(0.0, 100.0);
                    percent.store(done as u64, AtomicOrdering::Relaxed);
                }
            }
        })
    });
    let ended = loop {
        set_progress(format!("{label}: {}%", percent.load(AtomicOrdering::Relaxed)));
        if is_cancelled() {
            break Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(error) => break Err(error),
        }
    };
    if ended.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let text = reader.join().unwrap_or_default();
    if let Some(progress) = progress {
        let _ = progress.join();
    }
    ended.map(|status| (status, text))
}

/// What gets converted before anything is joined.
#[derive(Clone, Copy, PartialEq)]
enum Convert {
    /// Nothing: every video keeps its size.
    Never,
    /// Only the videos that do not fit in with the others (`videos_to_convert`).
    WhenNeeded,
    /// Everything, for smooth joins: all videos get exactly the same format, so
    /// a player notices nothing at a join, and no chunk starts with one of the
    /// recording's own keyframes (see `sharp_cuts`).
    Everything,
}

/// What to do with the sound of a converted video.
#[derive(Clone, Copy)]
enum Sound {
    Copy,
    /// Encode as AAC; `true` also makes it 48 kHz stereo, so that the sound of
    /// all videos is alike.
    Aac(bool),
}

/// How one video is converted.
struct Conversion<'a> {
    /// The size it is shown at, and the frame it is placed in.
    size: (u32, u32),
    frame: (u32, u32),
    /// Where the chunks will start, in seconds.
    cuts: Vec<f64>,
    chunk: f64,
    sound: Sound,
    /// Make the colours the same kind too (limited range BT.709).
    same_colours: bool,
    seconds: f64,
    /// What the progress line says.
    label: &'a str,
}

/// The frame all videos are placed in when everything is converted: their own
/// size if it is the same everywhere, otherwise 1920x1080 or, if there is a
/// bigger landscape video, the size of that one.
fn common_frame(pictures: &[Option<Picture>]) -> (u32, u32) {
    let even = |(w, h): (u32, u32)| (w.max(2) & !1, h.max(2) & !1);
    let sizes: Vec<(u32, u32)> = pictures.iter().flatten().map(|p| p.shown).collect();
    match sizes.first() {
        Some(&first) if sizes.iter().all(|&size| size == first) => even(first),
        _ => sizes
            .into_iter()
            .filter(|&(w, h)| w > FULL_HD.0 && h >= FULL_HD.1 && w > h)
            .max_by_key(|&(w, h)| w as u64 * h as u64)
            .map_or(FULL_HD, even),
    }
}

/// Where to start the chunks of a video that is going to be re-encoded.
///
/// Recorders with a fixed bitrate give a keyframe no more room than any other
/// picture, so it is blurry and the picture only gets sharp again over the next
/// moments. That goes unnoticed while the scene goes on, but not at the start of
/// a chunk. So the cuts keep away from the recording's own keyframes: from a
/// little before to half a second after them.
fn sharp_cuts(keyframes: &[f64], seconds: f64, chunk: f64) -> Vec<f64> {
    const BEFORE: f64 = 0.17;
    const AFTER: f64 = 0.5;
    let mut cuts = Vec::new();
    let mut at = chunk;
    // A sliver at the end stays with the last chunk (as in `video_bounds`).
    while seconds - at >= chunk / 2.0 && cuts.len() < MAX_SAMPLES {
        let near = |time: f64| {
            let next = keyframes.partition_point(|&key| key <= time + BEFORE);
            next.checked_sub(1).map(|i| keyframes[i]).filter(|&key| time < key + AFTER)
        };
        // With keyframes all over the place there is no better spot.
        let cut = match near(at) {
            Some(key) if near(key + AFTER).is_none() => key + AFTER,
            _ => at,
        };
        if seconds - cut < chunk / 2.0 {
            break;
        }
        cuts.push(cut);
        at = cut + chunk;
    }
    cuts
}

/// Re-encode `input` as Matroska with H.264 video. The picture keeps its own
/// size (no upscaling) and sits in the middle of the frame, black fills the
/// rest, and there are keyframes where the chunks are going to start.
fn convert_video(ffmpeg: &Path, input: &Path, output: &Path, how: &Conversion) -> AppResult<()> {
    let (frame_w, frame_h) = how.frame;
    let (scaled_w, scaled_h, x, y) = letterbox(how.size.0, how.size.1, how.frame);
    let (scale, mark) = if how.same_colours {
        (
            ":out_range=tv:out_color_matrix=bt709",
            ",setparams=range=tv:colorspace=bt709:color_trc=bt709:color_primaries=bt709",
        )
    } else {
        ("", "")
    };
    let filter = format!(
        "scale={scaled_w}:{scaled_h}:flags=lanczos{scale},\
         pad={frame_w}:{frame_h}:{x}:{y}:color=black,setsar=1,format=yuv420p{mark}"
    );
    // A command line can only be so long; without the list the keyframes are
    // simply spaced evenly.
    let list = how
        .cuts
        .iter()
        .map(|cut| format!("{cut:.3}"))
        .collect::<Vec<_>>()
        .join(",");
    let keyframes = if list.is_empty() || list.len() > 24_000 {
        format!("expr:gte(t,n_forced*{})", how.chunk)
    } else {
        list
    };
    // Long chunks get keyframes in between, for jumping around in the video.
    let longest_group = if how.chunk <= 10.0 { "100000" } else { "600" };
    let mut command = Command::new(ffmpeg);
    command
        .args(["-y", "-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(["-progress", "pipe:1", "-i"])
        .arg(input)
        .args(["-map", "0:v:0", "-map", "0:a?", "-sn", "-dn", "-vf"])
        .arg(&filter)
        .args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
        .args(["-g", longest_group, "-sc_threshold", "0", "-force_key_frames"])
        .arg(&keyframes);
    match how.sound {
        Sound::Copy => command.args(["-c:a", "copy"]),
        Sound::Aac(false) => command.args(["-c:a", "aac", "-b:a", "256k"]),
        Sound::Aac(true) => {
            command.args(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"])
        }
    };
    command.args(["-f", "matroska"]).arg(output).stdin(Stdio::null());
    hide_window(&mut command);
    set_progress(String::from(how.label));
    let (status, errors) =
        run_until_cancelled(&mut command, how.label, how.seconds).map_err(|e| {
            if is_cancelled() {
                BoxError::from(Cancelled)
            } else {
                BoxError::from(format!("Could not run FFmpeg ({}): {e}", ffmpeg.display()))
            }
        })?;
    if !status.success() {
        let text = String::from_utf8_lossy(&errors);
        let tail: Vec<&str> = text.lines().rev().take(6).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(format!(
            "FFmpeg could not convert {}:\n{}",
            input.display(),
            tail.join("\n")
        )
        .into());
    }
    Ok(())
}

/// Shuffle one video with smooth joins: convert it first, then shuffle that.
fn shuffle_video_smoothly(
    input: &Path,
    chunk: f64,
    output: &Path,
    seed: Option<u64>,
) -> AppResult<PathBuf> {
    if !chunk.is_finite() || chunk <= 0.0 {
        return Err("Chunk duration must be greater than zero.".into());
    }
    let input = absolutize(input)?;
    let output = absolutize(output)?;
    if same_file(&input, &output) {
        return Err("Input and output paths must be different.".into());
    }
    set_progress(String::from("Checking the video"));
    let checked = check_video(&input)?;
    let picture = checked.picture.ok_or("The size of this video's picture is not known.")?;
    let ffmpeg = find_ffmpeg().ok_or(NEED_FFMPEG)?;
    let temp = TempFolder::create(output.parent().unwrap_or(Path::new(".")))?;
    let target = temp.0.join("video.mkv");
    let matroska = output.extension().map_or(false, |e| e.eq_ignore_ascii_case("mkv"));
    convert_video(
        &ffmpeg,
        &input,
        &target,
        &Conversion {
            size: picture.shown,
            frame: common_frame(&[Some(picture)]),
            cuts: sharp_cuts(&checked.keyframes, checked.seconds, chunk),
            chunk,
            // An MKV can hold any sound, an MP4 cannot.
            sound: if matroska { Sound::Copy } else { Sound::Aac(false) },
            same_colours: true,
            seconds: checked.seconds,
            label: "Converting the video",
        },
    )?;
    shuffle_video(&target, chunk, Some(&output), seed)
}

const NEED_FFMPEG: &str = "Smooth joins re-encode the video, and that needs FFmpeg: put ffmpeg.exe \
     in the same folder as this program, or install FFmpeg so it is found on the PATH \
     (https://ffmpeg.org/download.html). You can also switch smooth joins off.";

/// A folder of temporary files that is removed again when this goes away, also
/// when the run stops with an error.
struct TempFolder(PathBuf);

impl TempFolder {
    /// In `parent`, with a name that starts with a dot: such folders are never
    /// searched for videos.
    fn create(parent: &Path) -> AppResult<Self> {
        let path = parent.join(format!(".pureshuffler_tmp_{}", process::id()));
        fs::create_dir_all(&path)
            .map_err(|e| BoxError::from(format!("Could not create {}: {e}", path.display())))?;
        Ok(TempFolder(path))
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ----- The whole thing -----------------------------------------------------------

fn shuffle_folder(
    folder: &Path,
    chunk: f64,
    output: FolderOutput,
    seed: Option<u64>,
    convert: Convert,
) -> AppResult<ShuffleOutcome> {
    let folder = absolutize(folder)?;
    if !folder.is_dir() {
        return Err(format!("Folder not found: {}", folder.display()).into());
    }
    if !chunk.is_finite() || chunk <= 0.0 {
        return Err("Chunk duration must be greater than zero.".into());
    }
    let _ = take_report();
    let found = list_videos(&folder)?;
    if found.videos.is_empty() {
        return Err(format!(
            "No videos (.mp4, .m4v, .mov, .mkv, .webm) were found in {} or in any of the \
             folders inside it.",
            folder.display()
        )
        .into());
    }

    // Read every video far enough to see whether it can be used, and collect
    // *all* the ones that cannot instead of stopping at the first. If there
    // are any, nothing is shuffled: a list of the files to fix is written to
    // the output folder.
    let failures = FailureList::new(output, &folder, found.videos.len(), &found.unreadable)?;
    let (checked, broken) = check_videos(&found.videos);
    check_cancelled()?;
    let _ = take_report();
    if !broken.is_empty() {
        return Err(failures.write("checking that every video can be read", &broken, None));
    }

    let mut notes: Vec<String> = Vec::new();
    if found.subfolders > 0 {
        notes.push(format!(
            "Looked through {} folder(s) inside the chosen folder as well.",
            found.subfolders
        ));
    }
    if found.hidden_folders > 0 {
        notes.push(format!(
            "Skipped {} folder(s) marked Hidden in Windows.",
            found.hidden_folders
        ));
    }
    if !found.unreadable.is_empty() {
        notes.push(format!(
            "Could not look inside: {}.",
            found.unreadable.join(", ")
        ));
    }
    if !found.earlier.is_empty() {
        notes.push(format!(
            "Left out {} (earlier result(s) of this tool).",
            found.earlier.join(", ")
        ));
    }

    let cut_short: Vec<&str> = found
        .videos
        .iter()
        .zip(&checked)
        .filter(|(_, check)| check.cut_short)
        .map(|((name, _), _)| name.as_str())
        .collect();
    if !cut_short.is_empty() {
        notes.push(format!(
            "Cut short, so probably not copied or downloaded completely (the part that is there \
             was used): {}.",
            cut_short.join(", ")
        ));
    }

    // Videos smaller than 1080p are re-encoded into a 1920x1080 black frame (the
    // picture keeps its own size and is not upscaled), so every picture in the
    // result has the same size. A player has to start the
    // picture over (and VLC shows the file name and control bar again) every
    // time the picture size changes, and nothing but re-encoding can avoid that.
    // The same goes for videos that are turned differently (`videos_to_convert`).
    let pictures: Vec<Option<Picture>> = checked.iter().map(|check| check.picture).collect();
    let mut videos: Vec<(String, PathBuf)> = found.videos.clone();
    let mut converted_folder: Option<TempFolder> = None;
    let everything = convert == Convert::Everything;
    let frame = if everything { common_frame(&pictures) } else { FULL_HD };
    if convert != Convert::Never {
        let small: Vec<(usize, (u32, u32))> = if everything {
            let sizes = pictures.iter().enumerate();
            sizes.filter_map(|(i, p)| Some((i, p.as_ref()?.shown))).collect()
        } else {
            videos_to_convert(&pictures)
        };
        // Every video that cannot be converted is collected, so that one list
        // names all of them instead of the run stopping at the first.
        let mut failed: Vec<BrokenVideo> = Vec::new();
        if !small.is_empty() {
            let ffmpeg = find_ffmpeg().ok_or_else(|| {
                if everything {
                    return BoxError::from(NEED_FFMPEG);
                }
                BoxError::from(format!(
                    "{} of the videos are smaller than 1920x1080 or turned (filmed upright). Putting them in a 1080p black \
                     frame (no upscaling) means re-encoding them, and that needs FFmpeg: put ffmpeg.exe in the \
                     same folder as this program, or install FFmpeg so it is found on the PATH \
                     (https://ffmpeg.org/download.html).",
                    small.len()
                ))
            })?;
            let parent = match &output {
                FolderOutput::File(path) => absolutize(path)?
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| folder.clone()),
                FolderOutput::Folder(dir) => absolutize(dir)?,
            };
            let guard = TempFolder::create(&parent)?;
            let temp = guard.0.clone();
            let total = small.len();
            for (n, &(i, size)) in small.iter().enumerate() {
                check_cancelled()?;
                println!(
                    "Converting {} of {total} to {}x{}: {} ({}x{})",
                    n + 1,
                    frame.0,
                    frame.1,
                    videos[i].0,
                    size.0,
                    size.1
                );
                let target = temp.join(format!("{i:05}.mkv"));
                let how = Conversion {
                    size,
                    frame,
                    cuts: sharp_cuts(&checked[i].keyframes, checked[i].seconds, chunk),
                    chunk,
                    sound: if everything { Sound::Aac(true) } else { Sound::Copy },
                    same_colours: everything,
                    seconds: checked[i].seconds,
                    label: &format!("Converting video {} of {total}", n + 1),
                };
                let made = convert_video(&ffmpeg, &videos[i].1, &target, &how).and_then(|_| {
                    check_video_safely(&target).map_err(|e| {
                        BoxError::from(format!("FFmpeg made a copy that cannot be read: {e}"))
                    })
                });
                match made {
                    Ok(_) => videos[i].1 = target,
                    Err(error) => failed.push(BrokenVideo {
                        name: videos[i].0.clone(),
                        path: videos[i].1.clone(),
                        reason: error.to_string(),
                    }),
                }
            }
            let names: Vec<&str> = small.iter().map(|&(i, _)| videos[i].0.as_str()).take(8).collect();
            let more = if total > names.len() {
                format!(" and {} more", total - names.len())
            } else {
                String::new()
            };
            if everything {
                notes.push(format!(
                    "Smooth joins: all {total} videos were re-encoded to the same format \
                     ({}x{}), with the cuts at sharp pictures.",
                    frame.0, frame.1
                ));
            } else {
                notes.push(format!(
                "{total} video(s) smaller than {}x{} or turned were placed upright in a {}x{} \
                 black frame, not upscaled (re-encoded with FFmpeg, sound copied as it was): {}{more}.",
                FULL_HD.0,
                FULL_HD.1,
                FULL_HD.0,
                FULL_HD.1,
                names.join(", ")
                ));
            }
            converted_folder = Some(guard);
        }
        if !failed.is_empty() {
            return Err(failures.write(
                "converting the videos",
                &failed,
                None,
            ));
        }
    }
    let turns = |p: &Option<Picture>| p.map_or(UPRIGHT, |p| p.turn);
    if convert == Convert::Never && pictures.iter().any(|p| turns(p) != turns(&pictures[0])) {
        notes.push(String::from(
            "The videos are not all turned the same way (some were filmed upright, some \
             sideways). They all get the direction of the first one, so some will be shown on \
             their side. Run without --keep-sizes to correct that.",
        ));
    }
    let _keep_until_done = converted_folder;

    // Everything from here on (opening, joining, shuffling, writing) runs in
    // `join_and_shuffle`. If it fails, or panics, the videos are checked once
    // more, and if some of them are to blame they are listed in the output
    // folder as well.
    let late = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        join_and_shuffle(
            &folder,
            chunk,
            output,
            seed,
            &videos,
            &found.videos,
            notes,
            &failures,
            everything,
        )
    }));
    let error: BoxError = match late {
        Ok(Ok(done)) => return Ok(done),
        Ok(Err(error)) => error,
        Err(_) => BoxError::from(
            "The shuffler stopped unexpectedly. One of the videos may use an MP4 or MKV layout \
             this tool does not support.",
        ),
    };
    if is_cancelled() {
        return Err(BoxError::from(Cancelled));
    }
    if error.downcast_ref::<FilesListed>().is_some()
        || error.downcast_ref::<SettingsProblem>().is_some()
    {
        return Err(error);
    }
    let (_, broken) = check_videos(&found.videos);
    let _ = take_report();
    if broken.is_empty() {
        return Err(error);
    }
    Err(failures.write(
        "joining and shuffling the videos",
        &broken,
        Some(&error.to_string()),
    ))
}

/// Everything after the videos have been checked (and the small ones put in a
/// 1080p frame): open them all, join them, shuffle and write the result.
/// `videos` are the files to join (a converted copy for a small video);
/// `originals` are the same videos as they are in the folder, which is what the
/// list of files to fix names.
#[allow(clippy::too_many_arguments)]
fn join_and_shuffle(
    folder: &Path,
    chunk: f64,
    output: FolderOutput,
    seed: Option<u64>,
    videos: &[(String, PathBuf)],
    originals: &[(String, PathBuf)],
    mut notes: Vec<String>,
    failures: &FailureList,
    everything: bool,
) -> AppResult<ShuffleOutcome> {
    let paths: Vec<PathBuf> = originals.iter().map(|(_, path)| path.clone()).collect();

    set_progress(String::from("Joining the videos"));

    // Open everything and see what each file is.
    let mut opened: Vec<OpenedVideo> = Vec::new();
    let mut bases: Vec<u64> = Vec::new();
    let mut next_base = 0u64;
    let mut unopened: Vec<BrokenVideo> = Vec::new();
    for (i, (name, path)) in videos.iter().enumerate() {
        // The file is closed again at the end of this block; it is opened again
        // when it is read, so only one file is open at a time.
        let looked = File::open(path)
            .map_err(|e| format!("Could not open this file: {e}"))
            .and_then(|mut file| {
                let len = file
                    .metadata()
                    .map_err(|e| format!("Could not read the size of this file: {e}"))?
                    .len();
                let matroska = is_matroska(&mut file)
                    .map_err(|e| format!("Could not read this file: {e}"))?;
                Ok((len, matroska))
            });
        match looked {
            Ok((len, matroska)) => {
                bases.push(next_base);
                next_base += len;
                opened.push(OpenedVideo {
                    name: name.clone(),
                    path: path.clone(),
                    len,
                    matroska,
                });
            }
            Err(reason) => unopened.push(BrokenVideo {
                name: name.clone(),
                path: originals[i].1.clone(),
                reason,
            }),
        }
    }
    if !unopened.is_empty() {
        return Err(failures.write("opening the videos", &unopened, None));
    }
    let all_matroska = opened.iter().all(|o| o.matroska);
    // Not the originals: a WebM video that was converted is H.264 by now, which
    // a WebM file cannot hold.
    let all_webm = videos.iter().all(|(_, path)| {
        path.extension()
            .map_or(false, |e| e.to_string_lossy().eq_ignore_ascii_case("webm"))
    });

    // MP4 or Matroska? An output file name decides; for an output folder,
    // Matroska videos stay Matroska (every audio track is kept).
    let requested: Option<String> = match &output {
        FolderOutput::File(path) => Some(
            path.extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default(),
        ),
        FolderOutput::Folder(_) => None,
    };
    let strict = matches!(requested.as_deref(), Some("mkv") | Some("webm"));
    if strict && !all_matroska {
        return Err(settings_problem(
            "MP4/MOV videos can only be written as an MP4 file, so please give the output a .mp4 \
             name (or put only MKV/WebM videos in the folder).",
        ));
    }
    // If everything was converted, the videos all are Matroska by now, but MP4s
    // still become an MP4.
    let were_matroska = originals.iter().all(|(_, path)| {
        path.extension()
            .map_or(false, |e| e.eq_ignore_ascii_case("mkv") || e.eq_ignore_ascii_case("webm"))
    });
    let try_matroska =
        strict || (requested.is_none() && all_matroska && (were_matroska || !everything));

    let folder_stem = folder
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| String::from("videos"));
    let result_path = |extension: &str| -> AppResult<PathBuf> {
        match &output {
            FolderOutput::File(path) => absolutize(path).map_err(BoxError::from),
            FolderOutput::Folder(dir) => Ok(unique_path(
                &absolutize(dir)?,
                &format!("{folder_stem}_shuffled"),
                extension,
            )),
        }
    };
    let check_output = |path: &Path| -> AppResult<()> {
        for p in &paths {
            if same_file(p, path) {
                return Err(settings_problem(
                    "The output file must not be one of the videos being combined.",
                ));
            }
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(())
    };

    println!("{}", "=".repeat(60));
    println!("PURE RUST VIDEO SHUFFLER (no FFmpeg, no re-encoding)");
    println!("{}", "=".repeat(60));
    println!("Folder:   {}", folder.display());
    println!(
        "Videos:   {} (found in the folder and the folders inside it; combined in this order, then shuffled)",
        opened.len()
    );
    for o in &opened {
        println!("          {}", o.name);
    }
    println!("Wanted:   chunks of about {chunk} seconds (cuts land on keyframes)\n");

    let count = opened.len();

    if try_matroska {
        match combine_matroska(&opened, &bases)? {
            Ok((scale, tracks, switch)) => {
                let extension = if all_webm { "webm" } else { "mkv" };
                let target = result_path(extension)?;
                check_output(&target)?;
                let doctype = if target
                    .extension()
                    .map_or(false, |e| e.to_string_lossy().eq_ignore_ascii_case("webm"))
                {
                    "webm"
                } else {
                    "matroska"
                };
                println!("Output:   {}", target.display());
                println!("Format:   Matroska/WebM (all audio tracks are kept)");
                if switch.is_some() {
                    notes.push(String::from(SETTINGS_IN_STREAM));
                }
                let mut source = MultiSource::new();
                for o in opened {
                    source.add(o.path, o.len);
                }
                let path =
                    shuffle_matroska_tracks(
                        &mut source,
                        scale,
                        tracks,
                        &target,
                        chunk,
                        seed,
                        doctype,
                        switch.as_ref(),
                    )?;
                return Ok(ShuffleOutcome {
                    path,
                    videos: count,
                    notes,
                    details: take_report(),
                });
            }
            Err(reason) => {
                if strict {
                    return Err(settings_problem(format!(
                        "These MKV files cannot be joined into one MKV: {reason}. Give the output a \
                         .mp4 name to join them as an MP4 instead (only the first audio track is kept)."
                    )));
                }
                notes.push(format!(
                    "The MKV files are not built the same way ({reason}), so the result is an MP4 \
                     and only the first audio track of each video is kept."
                ));
            }
        }
    }

    // MP4 route: every video is read into the MP4 model and the tracks are
    // appended to each other.
    let mut movies: Vec<LoadedMovie> = Vec::new();
    let mut unreadable: Vec<BrokenVideo> = Vec::new();
    for (i, o) in opened.iter().enumerate() {
        let loaded = File::open(&o.path)
            .map_err(|e| format!("Could not open this file: {e}"))
            .and_then(|mut file| {
                if o.matroska {
                    read_matroska(&mut file, o.len)
                } else {
                    load_mp4(&mut file, o.len)
                }
                .map_err(|e| e.to_string())
            });
        match loaded {
            Ok((ftyp, moov, tracks, skipped)) => movies.push(LoadedMovie {
                name: o.name.clone(),
                ftyp,
                moov,
                tracks,
                skipped,
                base: bases[i],
            }),
            Err(reason) => unreadable.push(BrokenVideo {
                name: o.name.clone(),
                path: originals[i].1.clone(),
                reason,
            }),
        }
    }
    if !unreadable.is_empty() {
        return Err(failures.write("reading the videos for the MP4 result", &unreadable, None));
    }
    // One note covers what reading each MKV had to say about its sound tracks.
    let _ = take_report();
    // (Converted copies are MKV files too; what counts is what they were.)
    let had_matroska = originals.iter().any(|(_, path)| {
        path.extension()
            .map_or(false, |e| e.eq_ignore_ascii_case("mkv") || e.eq_ignore_ascii_case("webm"))
    });
    if had_matroska {
        notes.push(String::from(
            "MKV/WebM videos were converted to MP4: only the first audio track of each is kept, \
             and audio that an MP4 cannot hold is left out.",
        ));
    }
    let mismatched = find_sound_mismatch(&movies, originals);
    if !mismatched.is_empty() {
        return Err(failures.write(
            "joining the videos (some have sound and some do not)",
            &mismatched,
            None,
        ));
    }
    let (ftyp, moov, tracks, skipped, switch) = combine_movies(movies, &mut notes)?;
    if everything {
        // The settings only differ in details like the frame rate by now.
        notes.retain(|note| note != SETTINGS_IN_STREAM);
    }
    let target = result_path("mp4")?;
    check_output(&target)?;
    println!("Output:   {}", target.display());
    let mut source = MultiSource::new();
    for o in opened {
        source.add(o.path, o.len);
    }
    let path = finish_mp4(source, ftyp, moov, tracks, skipped, &target, chunk, seed, switch.as_ref())?;
    Ok(ShuffleOutcome {
        path,
        videos: count,
        notes,
        details: take_report(),
    })
}

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

#[cfg(not(windows))]
struct Options {
    input: Option<PathBuf>,
    chunk: f64,
    output: Option<PathBuf>,
    seed: Option<u64>,
    no_pause: bool,
    keep_sizes: bool,
    smooth: bool,
}

#[cfg(not(windows))]
enum Cli {
    Run(Options),
    Help,
}

#[cfg(not(windows))]
fn next_value(
    args: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> std::result::Result<OsString, String> {
    args.next()
        .ok_or_else(|| format!("Option {flag} needs a value."))
}

#[cfg(not(windows))]
fn parse_args(args: impl Iterator<Item = OsString>) -> std::result::Result<Cli, String> {
    let mut args = args;
    let mut options = Options {
        input: None,
        chunk: 3.0,
        output: None,
        seed: None,
        no_pause: false,
        keep_sizes: false,
        smooth: false,
    };

    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h") | Some("--help") => return Ok(Cli::Help),
            Some("--no-pause") => options.no_pause = true,
            Some("--keep-sizes") => options.keep_sizes = true,
            Some("--smooth") => options.smooth = true,
            Some("-c") | Some("--chunk") => {
                let value = next_value(&mut args, "--chunk")?;
                options.chunk = value
                    .to_str()
                    .and_then(|text| text.trim().parse::<f64>().ok())
                    .ok_or_else(|| {
                        format!("Invalid chunk duration: {}", value.to_string_lossy())
                    })?;
            }
            Some("-o") | Some("--output") => {
                options.output = Some(PathBuf::from(next_value(&mut args, "--output")?));
            }
            Some("-s") | Some("--seed") => {
                let value = next_value(&mut args, "--seed")?;
                options.seed = Some(
                    value
                        .to_str()
                        .and_then(|text| text.trim().parse::<u64>().ok())
                        .ok_or_else(|| format!("Invalid seed: {}", value.to_string_lossy()))?,
                );
            }
            Some(flag) if flag.starts_with('-') && flag.len() > 1 => {
                return Err(format!("Unknown option: {flag}"));
            }
            _ => {
                if options.input.is_some() {
                    return Err("Only one input video can be given.".to_string());
                }
                options.input = Some(PathBuf::from(arg.clone()));
            }
        }
    }
    Ok(Cli::Run(options))
}

#[cfg(not(windows))]
fn pause() {
    print!("\nPress Enter to exit...");
    let _ = io::stdout().flush();
    let mut line = String::new();
    let _ = io::stdin().read_line(&mut line);
}

#[cfg(not(windows))]
fn main() {
    let options = match parse_args(env::args_os().skip(1)) {
        Ok(Cli::Run(options)) => options,
        Ok(Cli::Help) => {
            println!("{USAGE}");
            return;
        }
        Err(message) => {
            eprintln!("ERROR: {message}\n\n{USAGE}");
            process::exit(2);
        }
    };

    // The original script always waited for Enter on Windows so a
    // double-clicked console window stayed open; keep that behaviour.
    let pause_on_exit = cfg!(windows) && !options.no_pause;
    let input = options.input.unwrap_or_else(default_input);

    let outcome = if input.is_dir() {
        let into_folder = match options.output.as_deref() {
            Some(path) => path.is_dir(),
            None => true,
        };
        let default_dir = absolutize(&input)
            .ok()
            .and_then(|dir| dir.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."));
        let convert = if options.smooth {
            Convert::Everything
        } else if options.keep_sizes {
            Convert::Never
        } else {
            Convert::WhenNeeded
        };
        let target = match options.output.as_deref() {
            Some(path) if !into_folder => FolderOutput::File(path),
            Some(path) => FolderOutput::Folder(path),
            None => FolderOutput::Folder(default_dir.as_path()),
        };
        shuffle_folder(&input, options.chunk, target, options.seed, convert).map(|result| {
            for note in &result.notes {
                println!("Note:     {note}");
            }
            result.path
        })
    } else if options.smooth {
        let default = input.with_file_name("1.mp4");
        let output = options.output.as_deref().unwrap_or(&default);
        shuffle_video_smoothly(&input, options.chunk, output, options.seed)
    } else {
        shuffle_video(&input, options.chunk, options.output.as_deref(), options.seed)
    };
    let code = match outcome {
        Ok(_) => 0,
        Err(error) => {
            eprintln!("\nERROR: {error}");
            1
        }
    };

    if pause_on_exit {
        pause();
    }
    process::exit(code);
}

// ---------------------------------------------------------------------------
// Windows application (window, file pickers, background worker)
// ---------------------------------------------------------------------------

/// A small dark-themed window: pick the video (or a whole folder of videos,
/// subfolders included, which are combined first and then shuffled), type the chunk length in
/// seconds, pick the output folder, press Shuffle. Plain Win32 and GDI calls,
/// no external crates. The shuffling itself runs on a background thread, so the
/// window stays usable.
#[cfg(windows)]
#[allow(non_snake_case)]
mod gui {
    use super::{
        find_ffmpeg, set_job, shuffle_folder, shuffle_video, shuffle_video_smoothly, take_report,
        Cancelled, Convert, FolderOutput, Job, ShuffleOutcome,
    };
    use std::cell::{Cell, RefCell};
    use std::ffi::{c_void, OsStr, OsString};
    use std::mem::size_of;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::{Path, PathBuf};
    use std::ptr::{null, null_mut};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const TITLE: &str = "MP4 Shuffler";

    // ----- Win32 types -------------------------------------------------------

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hmenu = *mut c_void;
    type Hfont = *mut c_void;
    type Hbrush = *mut c_void;
    type Hicon = *mut c_void;
    type Hcursor = *mut c_void;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;
    type Bool = i32;
    type WndProc = Option<unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult>;

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: Wparam,
        lparam: Lparam,
        time: u32,
        pt: Point,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: *mut c_void,
        erase: Bool,
        paint: Rect,
        restore: Bool,
        inc_update: Bool,
        reserved: [u8; 32],
    }

    #[repr(C)]
    struct DrawItemStruct {
        ctl_type: u32,
        ctl_id: u32,
        item_id: u32,
        item_action: u32,
        item_state: u32,
        hwnd_item: Hwnd,
        hdc: *mut c_void,
        rect: Rect,
        item_data: usize,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Hicon,
        h_cursor: Hcursor,
        hbr_background: Hbrush,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: Hicon,
    }

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: Hwnd,
        h_instance: Hinstance,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: Lparam,
        lpfn_hook: *mut c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    // ----- Win32 functions ---------------------------------------------------

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(module_name: *const u16) -> Hinstance;
        fn LoadLibraryW(file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(class: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: Hwnd,
            menu: Hmenu,
            instance: Hinstance,
            param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
        fn GetMessageW(msg: *mut Msg, hwnd: Hwnd, filter_min: u32, filter_max: u32) -> Bool;
        fn IsDialogMessageW(dialog: Hwnd, msg: *mut Msg) -> Bool;
        fn TranslateMessage(msg: *const Msg) -> Bool;
        fn DispatchMessageW(msg: *const Msg) -> Lresult;
        fn PostQuitMessage(exit_code: i32);
        fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Bool;
        fn SendMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
        fn ShowWindow(hwnd: Hwnd, command: i32) -> Bool;
        fn UpdateWindow(hwnd: Hwnd) -> Bool;
        fn DestroyWindow(hwnd: Hwnd) -> Bool;
        fn SetWindowTextW(hwnd: Hwnd, text: *const u16) -> Bool;
        fn GetWindowTextW(hwnd: Hwnd, buffer: *mut u16, max_count: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn EnableWindow(hwnd: Hwnd, enable: Bool) -> Bool;
        fn SetFocus(hwnd: Hwnd) -> Hwnd;
        fn GetFocus() -> Hwnd;
        fn GetDlgCtrlID(hwnd: Hwnd) -> i32;
        fn MessageBoxW(hwnd: Hwnd, text: *const u16, caption: *const u16, kind: u32) -> i32;
        fn LoadCursorW(instance: Hinstance, name: *const u16) -> Hcursor;
        fn GetSystemMetrics(index: i32) -> i32;
        fn AdjustWindowRectEx(rect: *mut Rect, style: u32, has_menu: Bool, ex_style: u32) -> Bool;
        fn SetProcessDPIAware() -> Bool;
        fn GetDC(hwnd: Hwnd) -> *mut c_void;
        fn ReleaseDC(hwnd: Hwnd, dc: *mut c_void) -> i32;
        fn SetTimer(hwnd: Hwnd, id: usize, elapse_ms: u32, callback: *mut c_void) -> usize;
        fn KillTimer(hwnd: Hwnd, id: usize) -> Bool;
        fn BeginPaint(hwnd: Hwnd, paint: *mut PaintStruct) -> *mut c_void;
        fn EndPaint(hwnd: Hwnd, paint: *const PaintStruct) -> Bool;
        fn FillRect(dc: *mut c_void, rect: *const Rect, brush: Hbrush) -> i32;
        fn DrawTextW(dc: *mut c_void, text: *const u16, count: i32, rect: *mut Rect, format: u32) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strike_out: u32,
            char_set: u32,
            out_precision: u32,
            clip_precision: u32,
            quality: u32,
            pitch_and_family: u32,
            face_name: *const u16,
        ) -> Hfont;
        fn GetDeviceCaps(dc: *mut c_void, index: i32) -> i32;
        fn CreateSolidBrush(color: u32) -> Hbrush;
        fn CreatePen(style: i32, width: i32, color: u32) -> *mut c_void;
        fn SelectObject(dc: *mut c_void, object: *mut c_void) -> *mut c_void;
        fn DeleteObject(object: *mut c_void) -> Bool;
        fn SetBkMode(dc: *mut c_void, mode: i32) -> i32;
        fn SetBkColor(dc: *mut c_void, color: u32) -> u32;
        fn SetTextColor(dc: *mut c_void, color: u32) -> u32;
        fn RoundRect(dc: *mut c_void, left: i32, top: i32, right: i32, bottom: i32, width: i32, height: i32) -> Bool;
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(info: *mut OpenFileNameW) -> Bool;
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHCreateItemFromParsingName(
            path: *const u16,
            context: *mut c_void,
            interface: *const Guid,
            item: *mut *mut c_void,
        ) -> i32;
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoTaskMemFree(memory: *mut c_void);
        fn CoCreateInstance(
            class: *const Guid,
            outer: *mut c_void,
            context: u32,
            interface: *const Guid,
            object: *mut *mut c_void,
        ) -> i32;
    }

    // ----- Win32 constants ---------------------------------------------------

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000F;
    const WM_CLOSE: u32 = 0x0010;
    const WM_SETFONT: u32 = 0x0030;
    const WM_GETFONT: u32 = 0x0031;
    const WM_DRAWITEM: u32 = 0x002B;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_COMMAND: u32 = 0x0111;
    const WM_TIMER: u32 = 0x0113;
    const WM_CTLCOLOREDIT: u32 = 0x0133;
    const WM_CTLCOLORSTATIC: u32 = 0x0138;
    /// WM_APP + 1: posted by the worker thread when shuffling has finished.
    const WM_SHUFFLE_DONE: u32 = 0x8001;
    const BM_CLICK: u32 = 0x00F5;
    const BM_GETCHECK: u32 = 0x00F0;
    const BM_SETCHECK: u32 = 0x00F1;
    const BS_AUTOCHECKBOX: u32 = 0x0003;
    const VK_RETURN: usize = 0x0D;

    const WS_CHILD: u32 = 0x4000_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_CLIPCHILDREN: u32 = 0x0200_0000;
    const WS_TABSTOP: u32 = 0x0001_0000;
    const WS_CAPTION: u32 = 0x00C0_0000;
    const WS_SYSMENU: u32 = 0x0008_0000;
    const WS_MINIMIZEBOX: u32 = 0x0002_0000;
    /// Show `&` in a label as it is (file names can have one).
    const SS_NOPREFIX: u32 = 0x0080;
    const ES_CENTER: u32 = 0x0001;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_READONLY: u32 = 0x0800;
    const BS_OWNERDRAW: u32 = 0x000B;
    const ODS_SELECTED: u32 = 0x0001;
    const ODS_DISABLED: u32 = 0x0004;
    const ODS_FOCUS: u32 = 0x0010;
    const DT_CENTER: u32 = 0x0001;
    const DT_VCENTER: u32 = 0x0004;
    const DT_SINGLELINE: u32 = 0x0020;
    const TRANSPARENT: i32 = 1;
    const PS_SOLID: i32 = 0;

    const MB_OK: u32 = 0x0000;
    const MB_YESNO: u32 = 0x0004;
    const MB_ICONERROR: u32 = 0x0010;
    const MB_ICONQUESTION: u32 = 0x0020;
    const MB_ICONWARNING: u32 = 0x0030;
    const MB_ICONINFORMATION: u32 = 0x0040;
    const MB_DEFBUTTON2: u32 = 0x0100;
    const IDYES: i32 = 6;

    const SW_SHOW: i32 = 5;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    const IDC_ARROW: usize = 32512;
    const LOGPIXELSX: i32 = 88;
    const COINIT_APARTMENTTHREADED: u32 = 2;

    const OFN_HIDEREADONLY: u32 = 0x0000_0004;
    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
    const OFN_EXPLORER: u32 = 0x0008_0000;

    const CLSCTX_INPROC_SERVER: u32 = 1;
    const FOS_NOCHANGEDIR: u32 = 0x0000_0008;
    const FOS_PICKFOLDERS: u32 = 0x0000_0020;
    const FOS_FORCEFILESYSTEM: u32 = 0x0000_0040;
    const FOS_PATHMUSTEXIST: u32 = 0x0000_0800;
    const SIGDN_FILESYSPATH: u32 = 0x8005_8000;
    /// What the folder dialog returns when it is closed without a choice.
    const DIALOG_CANCELLED: i32 = 0x8007_04C7_u32 as i32;

    const CLSID_FILE_OPEN_DIALOG: Guid =
        Guid(0xDC1C_5A9C, 0xE88A, 0x4DDE, [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7]);
    const IID_FILE_OPEN_DIALOG: Guid =
        Guid(0xD57C_7288, 0xD4AD, 0x4768, [0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60]);
    const IID_SHELL_ITEM: Guid =
        Guid(0x4382_6D1E, 0xE718, 0x42EE, [0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE]);
    /// Made up for this program: Windows remembers the last place separately for
    /// the folder with the videos and the folder to save into.
    const INPUT_FOLDER_DIALOG: Guid =
        Guid(0x6B1F_3C52, 0x8E0D, 0x4A71, [0x9C, 0x3E, 0x52, 0x1D, 0x7A, 0x90, 0x4F, 0x01]);
    const OUTPUT_FOLDER_DIALOG: Guid =
        Guid(0x6B1F_3C52, 0x8E0D, 0x4A71, [0x9C, 0x3E, 0x52, 0x1D, 0x7A, 0x90, 0x4F, 0x02]);

    /// The Shuffle button uses the id of IDOK, so pressing Enter presses it.
    const ID_SHUFFLE: i32 = 1;
    const ID_BROWSE_FILE: i32 = 101;
    const ID_BROWSE_FOLDER: i32 = 102;
    const ID_CHUNK: i32 = 103;
    const ID_BROWSE_INPUT_FOLDER: i32 = 104;
    const ID_TITLE: i32 = 201;
    const ID_MUTED: i32 = 202;
    const ID_STATUS: i32 = 203;
    const ID_FIELD: i32 = 204;
    const ID_SUBTITLE: i32 = 205;
    const ID_SMOOTH: i32 = 105;
    const TIMER_ID: usize = 1;

    // ----- Colours (0x00BBGGRR) ------------------------------------------------

    const fn rgb(r: u32, g: u32, b: u32) -> u32 {
        r | (g << 8) | (b << 16)
    }

    const BG: u32 = rgb(20, 22, 30);
    const HEADER: u32 = rgb(28, 31, 42);
    const PANEL: u32 = rgb(36, 40, 54);
    const PANEL_PRESSED: u32 = rgb(48, 53, 72);
    const BORDER: u32 = rgb(64, 70, 92);
    const ACCENT: u32 = rgb(124, 92, 255);
    const ACCENT_PRESSED: u32 = rgb(98, 70, 220);
    const ACCENT_OFF: u32 = rgb(52, 50, 86);
    const TEXT: u32 = rgb(232, 234, 244);
    const MUTED: u32 = rgb(140, 147, 170);
    const WHITE: u32 = rgb(255, 255, 255);
    const GOOD: u32 = rgb(104, 214, 150);
    const BAD: u32 = rgb(255, 120, 120);

    // ----- Program state -----------------------------------------------------

    #[derive(Clone, Copy)]
    struct Handles {
        input_box: Hwnd,
        folder_box: Hwnd,
        chunk_edit: Hwnd,
        smooth: Hwnd,
        browse_input: Hwnd,
        browse_input_folder: Hwnd,
        browse_folder: Hwnd,
        shuffle: Hwnd,
        status: Hwnd,
    }

    #[derive(Default)]
    struct State {
        input: Option<PathBuf>,
        folder: Option<PathBuf>,
        busy: bool,
        /// True while a whole folder is being combined and shuffled.
        folder_mode: bool,
        started: Option<Instant>,
        /// The run in progress: what it is doing, and the way to stop it.
        job: Arc<Job>,
        /// The window closes as soon as the cancelled run has cleaned up.
        closing: bool,
        /// Colour of the status line: 0 normal, 1 success, 2 error.
        tone: u8,
    }

    /// Brushes and the pen used for painting, created once at start-up.
    #[derive(Clone, Copy)]
    struct Theme {
        background: Hbrush,
        header: Hbrush,
        accent: Hbrush,
        panel: Hbrush,
        border_pen: *mut c_void,
    }

    impl Theme {
        fn empty() -> Theme {
            Theme {
                background: null_mut(),
                header: null_mut(),
                accent: null_mut(),
                panel: null_mut(),
                border_pen: null_mut(),
            }
        }
    }

    /// Pixel positions (already scaled for the screen DPI) used when painting.
    #[derive(Clone, Copy, Default)]
    struct Layout {
        width: i32,
        header_height: i32,
        accent_height: i32,
        radius: i32,
        /// (left, top, right, bottom) of the three rounded input panels.
        panels: [(i32, i32, i32, i32); 3],
    }

    // Everything below runs on the one UI thread, so thread-locals are enough.
    // They are never borrowed across a call that can open a dialog or pump
    // messages (MessageBox, file pickers), which keeps re-entrancy safe.
    thread_local! {
        static HANDLES: Cell<Option<Handles>> = Cell::new(None);
        static STATE: RefCell<State> = RefCell::new(State::default());
        static THEME: Cell<Theme> = Cell::new(Theme::empty());
        static LAYOUT: Cell<Layout> = Cell::new(Layout::default());
    }

    fn handles() -> Option<Handles> {
        HANDLES.with(|cell| cell.get())
    }

    fn is_busy() -> bool {
        STATE.with(|state| state.borrow().busy)
    }

    /// What the worker thread hands back: `None` if it was cancelled.
    type RunResult = Result<Option<ShuffleOutcome>, String>;

    // ----- Small safe wrappers -----------------------------------------------

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn wide_os(text: &OsStr) -> Vec<u16> {
        text.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// Strings separated by NULs and ended by an extra NUL (file dialog filter).
    fn wide_list(parts: &[&str]) -> Vec<u16> {
        let mut out: Vec<u16> = Vec::new();
        for part in parts {
            out.extend(part.encode_utf16());
            out.push(0);
        }
        out.push(0);
        out
    }

    fn path_from_buffer(buffer: &[u16]) -> Option<PathBuf> {
        let length = buffer
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(buffer.len());
        if length == 0 {
            None
        } else {
            Some(PathBuf::from(OsString::from_wide(&buffer[..length])))
        }
    }

    fn module_handle() -> Hinstance {
        unsafe { GetModuleHandleW(null()) }
    }

    fn set_text(hwnd: Hwnd, text: &str) {
        let buffer = wide(text);
        unsafe {
            SetWindowTextW(hwnd, buffer.as_ptr());
        }
    }

    fn set_text_os(hwnd: Hwnd, text: &OsStr) {
        let buffer = wide_os(text);
        unsafe {
            SetWindowTextW(hwnd, buffer.as_ptr());
        }
    }

    /// Show a line in the status area, coloured by `tone` (see `State::tone`).
    fn set_status(ui: Handles, text: &str, tone: u8) {
        STATE.with(|state| state.borrow_mut().tone = tone);
        set_text(ui.status, text);
    }

    fn get_text(hwnd: Hwnd) -> String {
        unsafe {
            let length = GetWindowTextLengthW(hwnd);
            if length <= 0 {
                return String::new();
            }
            let mut buffer = vec![0u16; length as usize + 1];
            let copied = GetWindowTextW(hwnd, buffer.as_mut_ptr(), length + 1);
            let copied = if copied < 0 { 0 } else { copied as usize };
            String::from_utf16_lossy(&buffer[..copied.min(buffer.len())])
        }
    }

    fn message(owner: Hwnd, text: &str, kind: u32) -> i32 {
        let body = wide(text);
        let caption = wide(TITLE);
        unsafe { MessageBoxW(owner, body.as_ptr(), caption.as_ptr(), kind) }
    }

    fn enable(hwnd: Hwnd, on: bool) {
        unsafe {
            EnableWindow(hwnd, if on { 1 } else { 0 });
        }
    }

    fn focus(hwnd: Hwnd) {
        unsafe {
            SetFocus(hwnd);
        }
    }

    fn post_message(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> bool {
        unsafe { PostMessageW(hwnd, msg, wparam, lparam) != 0 }
    }

    fn def_proc(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    fn destroy_window(hwnd: Hwnd) {
        unsafe {
            DestroyWindow(hwnd);
        }
    }

    fn post_quit() {
        unsafe {
            PostQuitMessage(0);
        }
    }

    fn set_busy_ui(ui: Handles, busy: bool) {
        enable(ui.browse_input, !busy);
        enable(ui.browse_input_folder, !busy);
        enable(ui.browse_folder, !busy);
        enable(ui.chunk_edit, !busy);
        enable(ui.smooth, !busy);
        // While a video is being shuffled the same button stops it.
        set_text(ui.shuffle, if busy { "Cancel" } else { "Shuffle" });
    }

    // ----- File and folder pickers ---------------------------------------------

    fn pick_file(owner: Hwnd) -> Option<PathBuf> {
        let filter = wide_list(&[
            "Video files (*.mp4;*.m4v;*.mov;*.mkv;*.webm)",
            "*.mp4;*.m4v;*.mov;*.mkv;*.webm",
            "All files (*.*)",
            "*.*",
        ]);
        let title = wide("Choose the video to shuffle");
        let mut buffer = vec![0u16; 32768];
        let mut info = OpenFileNameW {
            l_struct_size: size_of::<OpenFileNameW>() as u32,
            hwnd_owner: owner,
            h_instance: null_mut(),
            lpstr_filter: filter.as_ptr(),
            lpstr_custom_filter: null_mut(),
            n_max_cust_filter: 0,
            n_filter_index: 1,
            lpstr_file: buffer.as_mut_ptr(),
            n_max_file: buffer.len() as u32,
            lpstr_file_title: null_mut(),
            n_max_file_title: 0,
            lpstr_initial_dir: null(),
            lpstr_title: title.as_ptr(),
            flags: OFN_EXPLORER
                | OFN_FILEMUSTEXIST
                | OFN_PATHMUSTEXIST
                | OFN_HIDEREADONLY
                | OFN_NOCHANGEDIR,
            n_file_offset: 0,
            n_file_extension: 0,
            lpstr_def_ext: null(),
            l_cust_data: 0,
            lpfn_hook: null_mut(),
            lp_template_name: null(),
            pv_reserved: null_mut(),
            dw_reserved: 0,
            flags_ex: 0,
        };
        let accepted = unsafe { GetOpenFileNameW(&mut info) };
        if accepted == 0 {
            return None;
        }
        path_from_buffer(&buffer)
    }

    fn pick_folder(owner: Hwnd, start: Option<&Path>) -> Option<PathBuf> {
        let title = "Choose the folder to save the shuffled video in";
        pick_folder_titled(owner, title, "Save here", &OUTPUT_FOLDER_DIALOG, start)
    }

    fn pick_input_folder(owner: Hwnd, start: Option<&Path>) -> Option<PathBuf> {
        let title = "Choose the folder with the videos to combine and shuffle";
        pick_folder_titled(owner, title, "Use this folder", &INPUT_FOLDER_DIALOG, start)
    }

    /// A COM object, released again when this goes away.
    struct Com(*mut c_void);

    impl Com {
        /// Function number `index` of the object's interface.
        ///
        /// Safety: `F` must be the type of that function.
        unsafe fn method<F: Copy>(&self, index: usize) -> F {
            unsafe {
                let table = *(self.0 as *const *const *const c_void);
                std::mem::transmute_copy(&*table.add(index))
            }
        }
    }

    impl Drop for Com {
        fn drop(&mut self) {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.method(2);
                release(self.0);
            }
        }
    }

    /// The folder picker that looks like the Explorer, opened at `start` (or
    /// where it was last used). `button` is the text of its OK button.
    fn pick_folder_titled(
        owner: Hwnd,
        title: &str,
        button: &str,
        remember: &Guid,
        start: Option<&Path>,
    ) -> Option<PathBuf> {
        match show_folder_dialog(owner, title, button, remember, start) {
            Ok(path) => Some(path),
            Err(DIALOG_CANCELLED) => None,
            Err(code) => {
                message(
                    owner,
                    &format!("The folder could not be chosen (Windows error 0x{code:08X})."),
                    MB_OK | MB_ICONERROR,
                );
                None
            }
        }
    }

    fn show_folder_dialog(
        owner: Hwnd,
        title: &str,
        button: &str,
        remember: &Guid,
        start: Option<&Path>,
    ) -> Result<PathBuf, i32> {
        type SetNumber = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type SetPointer = unsafe extern "system" fn(*mut c_void, *const c_void) -> i32;
        type GetNumber = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
        type GetObject = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
        type GetName = unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32;
        let check = |code: i32| if code < 0 { Err(code) } else { Ok(()) };

        // The numbers are the positions in IFileOpenDialog and IShellItem.
        unsafe {
            let mut raw = null_mut();
            check(CoCreateInstance(
                &CLSID_FILE_OPEN_DIALOG,
                null_mut(),
                CLSCTX_INPROC_SERVER,
                &IID_FILE_OPEN_DIALOG,
                &mut raw,
            ))?;
            let dialog = Com(raw);

            let mut options = 0u32;
            check(dialog.method::<GetNumber>(10)(dialog.0, &mut options))?;
            options |=
                FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR;
            check(dialog.method::<SetNumber>(9)(dialog.0, options))?;

            // Only for looks and comfort, so it does not matter if one fails.
            let title = wide(title);
            let button = wide(button);
            dialog.method::<SetPointer>(24)(dialog.0, remember as *const Guid as *const c_void);
            dialog.method::<SetPointer>(17)(dialog.0, title.as_ptr() as *const c_void);
            dialog.method::<SetPointer>(18)(dialog.0, button.as_ptr() as *const c_void);
            if let Some(start) = start.filter(|path| path.is_dir()) {
                let path = wide_os(start.as_os_str());
                let mut raw = null_mut();
                if SHCreateItemFromParsingName(path.as_ptr(), null_mut(), &IID_SHELL_ITEM, &mut raw) >= 0 {
                    let folder = Com(raw);
                    dialog.method::<SetPointer>(12)(dialog.0, folder.0);
                }
            }

            check(dialog.method::<SetPointer>(3)(dialog.0, owner))?;
            let mut raw = null_mut();
            check(dialog.method::<GetObject>(20)(dialog.0, &mut raw))?;
            let chosen = Com(raw);
            let mut name: *mut u16 = null_mut();
            check(chosen.method::<GetName>(5)(chosen.0, SIGDN_FILESYSPATH, &mut name))?;
            let length = (0..).take_while(|&i| *name.add(i) != 0).count();
            let path = OsString::from_wide(std::slice::from_raw_parts(name, length));
            CoTaskMemFree(name as *mut c_void);
            Ok(PathBuf::from(path))
        }
    }

    /// `<video name>_shuffled.<ext>` in the chosen folder; never overwrites an
    /// existing file (`_shuffled (2)`, `_shuffled (3)`, ...).
    fn unique_output_path(folder: &Path, input: &Path, smooth: bool) -> PathBuf {
        let stem = input
            .file_stem()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "video".to_string());
        // MKV and WebM videos stay MKV and WebM (every audio track is kept).
        let extension = match input
            .extension()
            .map(|name| name.to_string_lossy().into_owned())
        {
            // Smooth joins make H.264 video, which a WebM cannot hold.
            Some(ext) if smooth && ext.eq_ignore_ascii_case("webm") => "mkv".to_string(),
            Some(ext) => ext,
            None => "mp4".to_string(),
        };
        let mut number = 1u32;
        loop {
            let name = if number == 1 {
                format!("{stem}_shuffled.{extension}")
            } else {
                format!("{stem}_shuffled ({number}).{extension}")
            };
            let candidate = folder.join(name);
            if !candidate.exists() {
                return candidate;
            }
            number += 1;
        }
    }

    // ----- Button handlers -----------------------------------------------------

    fn on_browse_file(owner: Hwnd) {
        let ui = match handles() {
            Some(ui) => ui,
            None => return,
        };
        let path = match pick_file(owner) {
            Some(path) => path,
            None => return,
        };
        set_text_os(ui.input_box, path.as_os_str());

        // Until a folder is chosen, suggest the video's own folder.
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .map(Path::to_path_buf);
        let mut folder_to_show: Option<PathBuf> = None;
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.input = Some(path.clone());
            if state.folder.is_none() {
                if let Some(dir) = parent {
                    folder_to_show = Some(dir.clone());
                    state.folder = Some(dir);
                }
            }
        });
        if let Some(dir) = folder_to_show {
            set_text_os(ui.folder_box, dir.as_os_str());
        }
    }

    /// A whole folder of videos as the input. The save folder is not guessed
    /// here: a result saved into the input folder would be mixed into the next
    /// run, so the person picks where the result goes.
    fn on_browse_input_folder(owner: Hwnd) {
        let ui = match handles() {
            Some(ui) => ui,
            None => return,
        };
        // Start at the current choice (for a single video: where it is).
        let start = STATE.with(|state| state.borrow().input.clone()).and_then(|path| {
            if path.is_dir() {
                Some(path)
            } else {
                path.parent().map(Path::to_path_buf)
            }
        });
        let path = match pick_input_folder(owner, start.as_deref()) {
            Some(path) => path,
            None => return,
        };
        set_text_os(ui.input_box, path.as_os_str());
        STATE.with(|state| state.borrow_mut().input = Some(path));
    }

    fn on_browse_folder(owner: Hwnd) {
        let ui = match handles() {
            Some(ui) => ui,
            None => return,
        };
        let start = STATE.with(|state| state.borrow().folder.clone());
        let path = match pick_folder(owner, start.as_deref()) {
            Some(path) => path,
            None => return,
        };
        set_text_os(ui.folder_box, path.as_os_str());
        STATE.with(|state| state.borrow_mut().folder = Some(path));
    }

    /// Ask the run to stop; it cleans up and then reports back as usual.
    fn cancel_run(ui: Handles) {
        STATE.with(|state| state.borrow().job.cancel());
        enable(ui.shuffle, false);
        set_status(ui, "Cancelling and cleaning up…", 0);
    }

    /// The Shuffle button, which is the Cancel button during a run.
    fn on_shuffle(owner: Hwnd) {
        let ui = match handles() {
            Some(ui) => ui,
            None => return,
        };
        let (input, folder, busy) = STATE.with(|state| {
            let state = state.borrow();
            (state.input.clone(), state.folder.clone(), state.busy)
        });
        if busy {
            // Holding Enter to start should not cancel right away.
            let settled = STATE.with(|state| {
                let started = state.borrow().started;
                started.map_or(true, |start| start.elapsed() > Duration::from_secs(1))
            });
            if settled {
                cancel_run(ui);
            }
            return;
        }

        let input = match input {
            Some(path) => path,
            None => {
                message(
                    owner,
                    "Please choose the video (or the folder of videos) you want to shuffle first.",
                    MB_OK | MB_ICONINFORMATION,
                );
                return;
            }
        };

        let chunk_text = get_text(ui.chunk_edit);
        let chunk = match chunk_text.trim().replace(',', ".").parse::<f64>() {
            Ok(value) if value.is_finite() && value > 0.0 => value,
            _ => {
                message(
                    owner,
                    "Please type the chunk length as a number of seconds greater than zero (for example 3).",
                    MB_OK | MB_ICONWARNING,
                );
                focus(ui.chunk_edit);
                return;
            }
        };

        let folder = match folder {
            Some(path) => path,
            None => {
                message(
                    owner,
                    "Please choose the folder where the shuffled video should be saved.",
                    MB_OK | MB_ICONINFORMATION,
                );
                return;
            }
        };

        let folder_mode = input.is_dir();
        if !folder_mode && !input.is_file() {
            message(
                owner,
                &format!("The video could not be found:\n{}", input.display()),
                MB_OK | MB_ICONWARNING,
            );
            return;
        }
        if !folder.is_dir() {
            message(
                owner,
                &format!("The output folder could not be found:\n{}", folder.display()),
                MB_OK | MB_ICONWARNING,
            );
            return;
        }

        let smooth = unsafe { SendMessageW(ui.smooth, BM_GETCHECK, 0, 0) } == 1;
        let output = unique_output_path(&folder, &input, smooth);

        let job = Arc::new(Job::default());
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.busy = true;
            state.job = Arc::clone(&job);
            state.folder_mode = folder_mode;
            state.started = Some(Instant::now());
        });
        set_busy_ui(ui, true);
        set_status(
            ui,
            &format!(
                "{} 0 s\r\nPlease wait. Large videos can take a while.",
                if folder_mode {
                    "Combining and shuffling…"
                } else {
                    "Shuffling…"
                }
            ),
            0,
        );
        unsafe {
            SetTimer(owner, TIMER_ID, 500, null_mut());
        }

        // Raw window handles cannot cross threads, so pass the value as a number.
        let window = owner as usize;
        std::thread::spawn(move || {
            set_job(job);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if folder_mode {
                    // Every video in the folder is joined first, then the
                    // combined video is shuffled.
                    shuffle_folder(input.as_path(), chunk, FolderOutput::Folder(folder.as_path()), None, if smooth { Convert::Everything } else { Convert::WhenNeeded })
                } else {
                    let done = if smooth {
                        shuffle_video_smoothly(input.as_path(), chunk, output.as_path(), None)
                    } else {
                        shuffle_video(input.as_path(), chunk, Some(output.as_path()), None)
                    };
                    done.map(
                        |path| ShuffleOutcome {
                            path,
                            videos: 1,
                            notes: Vec::new(),
                            details: take_report(),
                        },
                    )
                }
            }));
            let result: RunResult = match outcome {
                Ok(Ok(done)) => Ok(Some(done)),
                Ok(Err(error)) if error.downcast_ref::<Cancelled>().is_some() => Ok(None),
                Ok(Err(error)) => Err(error.to_string()),
                Err(_) => Err(String::from(
                    "The shuffler stopped unexpectedly. The video may use an MP4 or MKV layout this tool does not support.",
                )),
            };
            let raw = Box::into_raw(Box::new(result));
            if !post_message(window as Hwnd, WM_SHUFFLE_DONE, 0, raw as Lparam) {
                // The window is already gone: free the result ourselves.
                drop(unsafe { Box::from_raw(raw) });
            }
        });
    }

    fn on_timer() {
        let (busy, folder_mode, seconds, job) = STATE.with(|state| {
            let state = state.borrow();
            let seconds = match state.started {
                Some(start) => start.elapsed().as_secs(),
                None => 0,
            };
            (state.busy, state.folder_mode, seconds, Arc::clone(&state.job))
        });
        if !busy || job.is_cancelled() {
            return;
        }
        if let Some(ui) = handles() {
            let verb = if folder_mode {
                "Combining and shuffling…"
            } else {
                "Shuffling…"
            };
            let mut step = job.progress();
            if step.is_empty() {
                step.push_str("Please wait. Large videos can take a while.");
            }
            set_status(ui, &format!("{verb} {seconds} s\r\n{step}"), 0);
        }
    }

    fn on_done(owner: Hwnd, lparam: Lparam) {
        if lparam == 0 {
            return;
        }
        let boxed = unsafe { Box::from_raw(lparam as *mut RunResult) };
        let result = *boxed;

        unsafe {
            KillTimer(owner, TIMER_ID);
        }
        let closing = STATE.with(|state| {
            let mut state = state.borrow_mut();
            state.busy = false;
            state.started = None;
            state.closing
        });
        if closing {
            destroy_window(owner);
            return;
        }
        let ui = handles();
        if let Some(ui) = ui {
            set_busy_ui(ui, false);
            enable(ui.shuffle, true);
        }

        match result {
            Ok(None) => {
                if let Some(ui) = ui {
                    set_status(ui, "Cancelled. Nothing was saved.", 0);
                }
            }
            Ok(Some(done)) => {
                let path = done.path;
                let summary = if done.videos > 1 {
                    format!("{} videos were combined into one and shuffled.", done.videos)
                } else {
                    String::from("The shuffled video was saved.")
                };
                if let Some(ui) = ui {
                    let heading = if done.videos > 1 {
                        format!("Done! {} videos combined and shuffled.", done.videos)
                    } else {
                        String::from("Done!")
                    };
                    set_status(
                        ui,
                        &format!("{heading} Saved to:\r\n{}", path.display()),
                        1,
                    );
                }
                let mut text = format!("Done!\n\n{summary}\n\nSaved to:\n{}", path.display());
                for note in done.notes.iter().chain(done.details.iter()) {
                    text.push_str("\n\n• ");
                    text.push_str(note);
                }
                message(owner, &text, MB_OK | MB_ICONINFORMATION);
            }
            Err(error) => {
                if let Some(ui) = ui {
                    set_status(
                        ui,
                        &format!("The video could not be shuffled.\r\n{error}"),
                        2,
                    );
                }
                message(
                    owner,
                    &format!("The video could not be shuffled.\n\n{error}"),
                    MB_OK | MB_ICONERROR,
                );
            }
        }
        if let Some(ui) = ui {
            focus(ui.shuffle);
        }
    }

    /// True if the window can close now. During a run it asks first, and then
    /// closes by itself once the run has stopped and removed its files.
    fn confirm_close(owner: Hwnd) -> bool {
        // Closing a second time does not wait for the clean-up.
        if !is_busy() || STATE.with(|state| state.borrow().closing) {
            return true;
        }
        let quit = message(
            owner,
            "A video is still being shuffled.\n\nIf you quit now, nothing is saved.\n\nQuit anyway?",
            MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2,
        ) == IDYES;
        if !quit {
            return false;
        }
        // The run may have finished while the question was open.
        if !is_busy() {
            return true;
        }
        STATE.with(|state| state.borrow_mut().closing = true);
        if let Some(ui) = handles() {
            cancel_run(ui);
        }
        false
    }

    // ----- Painting ------------------------------------------------------------

    /// Header band, accent line and the rounded panels behind the input boxes.
    fn paint(hwnd: Hwnd) {
        let theme = THEME.with(|cell| cell.get());
        let layout = LAYOUT.with(|cell| cell.get());
        let mut ps = PaintStruct {
            hdc: null_mut(),
            erase: 0,
            paint: Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            restore: 0,
            inc_update: 0,
            reserved: [0; 32],
        };
        unsafe {
            let dc = BeginPaint(hwnd, &mut ps);
            if !dc.is_null() {
                let header = Rect {
                    left: 0,
                    top: 0,
                    right: layout.width,
                    bottom: layout.header_height,
                };
                FillRect(dc, &header, theme.header);
                let line = Rect {
                    left: 0,
                    top: layout.header_height,
                    right: layout.width,
                    bottom: layout.header_height + layout.accent_height,
                };
                FillRect(dc, &line, theme.accent);

                let old_pen = SelectObject(dc, theme.border_pen);
                let old_brush = SelectObject(dc, theme.panel);
                for panel in layout.panels.iter() {
                    RoundRect(dc, panel.0, panel.1, panel.2, panel.3, layout.radius, layout.radius);
                }
                SelectObject(dc, old_pen);
                SelectObject(dc, old_brush);
            }
            EndPaint(hwnd, &ps);
        }
    }

    /// Owner-drawn flat button: accent colour for Shuffle, outlined for Browse.
    fn draw_button(lparam: Lparam) {
        if lparam == 0 {
            return;
        }
        let item = unsafe { &*(lparam as *const DrawItemStruct) };
        let theme = THEME.with(|cell| cell.get());
        let layout = LAYOUT.with(|cell| cell.get());

        let selected = (item.item_state & ODS_SELECTED) != 0;
        let disabled = (item.item_state & ODS_DISABLED) != 0;
        let focused = (item.item_state & ODS_FOCUS) != 0;
        let primary = item.ctl_id as i32 == ID_SHUFFLE;

        let (fill, border, text) = if primary {
            if disabled {
                (ACCENT_OFF, ACCENT_OFF, MUTED)
            } else if selected {
                (ACCENT_PRESSED, ACCENT_PRESSED, WHITE)
            } else if focused {
                (ACCENT, WHITE, WHITE)
            } else {
                (ACCENT, ACCENT, WHITE)
            }
        } else if disabled {
            (PANEL, BORDER, MUTED)
        } else if selected {
            (PANEL_PRESSED, ACCENT, TEXT)
        } else if focused {
            (PANEL, ACCENT, TEXT)
        } else {
            (PANEL, BORDER, TEXT)
        };

        unsafe {
            let dc = item.hdc;
            FillRect(dc, &item.rect, theme.background);

            let brush = CreateSolidBrush(fill);
            let pen = CreatePen(PS_SOLID, 1, border);
            let old_brush = SelectObject(dc, brush);
            let old_pen = SelectObject(dc, pen);
            RoundRect(
                dc,
                item.rect.left,
                item.rect.top,
                item.rect.right - 1,
                item.rect.bottom - 1,
                layout.radius,
                layout.radius,
            );
            SelectObject(dc, old_pen);
            SelectObject(dc, old_brush);
            DeleteObject(pen);
            DeleteObject(brush);

            let font = SendMessageW(item.hwnd_item, WM_GETFONT, 0, 0) as *mut c_void;
            let old_font = if font.is_null() {
                null_mut()
            } else {
                SelectObject(dc, font)
            };
            SetBkMode(dc, TRANSPARENT);
            SetTextColor(dc, text);
            let label = wide(&get_text(item.hwnd_item));
            let mut area = item.rect;
            DrawTextW(
                dc,
                label.as_ptr(),
                -1,
                &mut area,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
            if !old_font.is_null() {
                SelectObject(dc, old_font);
            }
        }
    }

    /// Colours for labels, input boxes and the status line (dark theme).
    fn ctl_color(dc: Wparam, control: Lparam) -> Lresult {
        let theme = THEME.with(|cell| cell.get());
        let id = unsafe { GetDlgCtrlID(control as Hwnd) };
        let tone = STATE.with(|state| state.borrow().tone);
        let (text, back, brush) = match id {
            ID_TITLE => (WHITE, HEADER, theme.header),
            ID_SUBTITLE => (MUTED, HEADER, theme.header),
            ID_STATUS => {
                let color = match tone {
                    1 => GOOD,
                    2 => BAD,
                    _ => TEXT,
                };
                (color, BG, theme.background)
            }
            ID_FIELD | ID_CHUNK => (TEXT, PANEL, theme.panel),
            ID_SMOOTH => (TEXT, BG, theme.background),
            _ => (MUTED, BG, theme.background),
        };
        unsafe {
            SetTextColor(dc as *mut c_void, text);
            SetBkColor(dc as *mut c_void, back);
        }
        brush as Lresult
    }

    // ----- Window procedure ----------------------------------------------------

    fn handle_message(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult {
        match msg {
            WM_COMMAND => {
                let id = (wparam & 0xFFFF) as i32;
                let notification = (wparam >> 16) & 0xFFFF;
                // 0 = button clicked (also what Enter sends for the default button).
                if notification == 0 {
                    match id {
                        ID_BROWSE_FILE => on_browse_file(hwnd),
                        ID_BROWSE_INPUT_FOLDER => on_browse_input_folder(hwnd),
                        ID_BROWSE_FOLDER => on_browse_folder(hwnd),
                        ID_SHUFFLE => on_shuffle(hwnd),
                        _ => {}
                    }
                }
                0
            }
            WM_PAINT => {
                paint(hwnd);
                0
            }
            WM_DRAWITEM => {
                draw_button(lparam);
                1
            }
            WM_CTLCOLORSTATIC | WM_CTLCOLOREDIT => ctl_color(wparam, lparam),
            WM_TIMER => {
                on_timer();
                0
            }
            WM_SHUFFLE_DONE => {
                on_done(hwnd, lparam);
                0
            }
            WM_CLOSE => {
                if confirm_close(hwnd) {
                    destroy_window(hwnd);
                }
                0
            }
            WM_DESTROY => {
                post_quit();
                0
            }
            _ => def_proc(hwnd, msg, wparam, lparam),
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        wparam: Wparam,
        lparam: Lparam,
    ) -> Lresult {
        handle_message(hwnd, msg, wparam, lparam)
    }

    // ----- Creating the window -------------------------------------------------

    /// Make the process DPI-aware (crisp text on scaled screens), start COM for
    /// the folder picker and return the screen DPI (96 = 100 %).
    fn prepare_process() -> i32 {
        unsafe {
            SetProcessDPIAware();
            CoInitializeEx(null_mut(), COINIT_APARTMENTTHREADED);
            let dc = GetDC(null_mut());
            if dc.is_null() {
                return 96;
            }
            let dpi = GetDeviceCaps(dc, LOGPIXELSX);
            ReleaseDC(null_mut(), dc);
            if dpi < 96 {
                96
            } else {
                dpi
            }
        }
    }

    /// Segoe UI at `points` size (scaled for the DPI) and the given weight.
    fn make_font(dpi: i32, points: i32, weight: i32) -> Hfont {
        let face = wide("Segoe UI");
        unsafe {
            CreateFontW(
                -(points * dpi / 72),
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                1,
                0,
                0,
                5,
                0,
                face.as_ptr(),
            )
        }
    }

    /// Dark title bar (Windows 10/11); on Windows 11 it also matches the header
    /// colour. Loaded at run time, so older Windows versions just skip it.
    fn style_title_bar(window: Hwnd) {
        unsafe {
            let library = wide("dwmapi.dll");
            let module = LoadLibraryW(library.as_ptr());
            if module.is_null() {
                return;
            }
            let address = GetProcAddress(module, b"DwmSetWindowAttribute\0".as_ptr());
            if address.is_null() {
                return;
            }
            let set_attribute: unsafe extern "system" fn(Hwnd, u32, *const c_void, u32) -> i32 =
                std::mem::transmute(address);
            let dark: i32 = 1;
            let caption: u32 = HEADER;
            let text: u32 = TEXT;
            set_attribute(window, 20, &dark as *const i32 as *const c_void, 4);
            set_attribute(window, 35, &caption as *const u32 as *const c_void, 4);
            set_attribute(window, 36, &text as *const u32 as *const c_void, 4);
        }
    }

    fn make_control(
        parent: Hwnd,
        class: &str,
        text: &str,
        style: u32,
        area: (i32, i32, i32, i32),
        id: i32,
        font: Hfont,
    ) -> Hwnd {
        let class_name = wide(class);
        let caption = wide(text);
        unsafe {
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                caption.as_ptr(),
                WS_CHILD | WS_VISIBLE | style,
                area.0,
                area.1,
                area.2,
                area.3,
                parent,
                id as isize as Hmenu,
                module_handle(),
                null_mut(),
            );
            if !hwnd.is_null() {
                SendMessageW(hwnd, WM_SETFONT, font as Wparam, 1);
            }
            hwnd
        }
    }

    pub fn run() {
        let dpi = prepare_process();
        let px = |value: i32| value * dpi / 96;
        let instance = module_handle();
        let class_name = wide("Mp4ShufflerWindow");

        // Brushes and pen for the dark theme.
        let theme = unsafe {
            Theme {
                background: CreateSolidBrush(BG),
                header: CreateSolidBrush(HEADER),
                accent: CreateSolidBrush(ACCENT),
                panel: CreateSolidBrush(PANEL),
                border_pen: CreatePen(PS_SOLID, 1, BORDER),
            }
        };
        THEME.with(|cell| cell.set(theme));

        let class = WndClassExW {
            cb_size: size_of::<WndClassExW>() as u32,
            style: 0,
            lpfn_wnd_proc: Some(wnd_proc),
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: instance,
            h_icon: null_mut(),
            h_cursor: unsafe { LoadCursorW(null_mut(), IDC_ARROW as *const u16) },
            hbr_background: theme.background,
            lpsz_menu_name: null(),
            lpsz_class_name: class_name.as_ptr(),
            h_icon_sm: null_mut(),
        };
        if unsafe { RegisterClassExW(&class) } == 0 {
            message(
                null_mut(),
                "The window could not be created.",
                MB_OK | MB_ICONERROR,
            );
            return;
        }

        // Fixed-size window (no resizing / maximising), centred on the screen.
        let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
        let client_width = px(580);
        let mut frame = Rect {
            left: 0,
            top: 0,
            right: client_width,
            bottom: px(506),
        };
        unsafe {
            AdjustWindowRectEx(&mut frame, style, 0, 0);
        }
        let width = frame.right - frame.left;
        let height = frame.bottom - frame.top;
        let (screen_w, screen_h) =
            unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        let left = ((screen_w - width) / 2).max(0);
        let top = ((screen_h - height) / 3).max(0);
        let title = wide(TITLE);
        let window = unsafe {
            CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                style,
                left,
                top,
                width,
                height,
                null_mut(),
                null_mut(),
                instance,
                null_mut(),
            )
        };
        if window.is_null() {
            message(
                null_mut(),
                "The window could not be created.",
                MB_OK | MB_ICONERROR,
            );
            return;
        }

        let font = make_font(dpi, 10, 400);
        let font_small = make_font(dpi, 9, 400);
        let font_title = make_font(dpi, 20, 700);
        let font_button = make_font(dpi, 11, 700);

        // Positions are written for 96 DPI and scaled here.
        let at = |x: i32, y: i32, w: i32, h: i32| (px(x), px(y), px(w), px(h));

        // Rounded panels behind the three input boxes (painted in WM_PAINT).
        let panels = [(24, 120, 360, 160), (24, 198, 134, 238), (24, 276, 444, 316)];
        let scaled_panels = panels.map(|p| (px(p.0), px(p.1), px(p.2), px(p.3)));
        LAYOUT.with(|cell| {
            cell.set(Layout {
                width: client_width,
                header_height: px(76),
                accent_height: px(3),
                radius: px(10),
                panels: scaled_panels,
            });
        });

        make_control(window, "STATIC", "MP4 Shuffler", 0, at(24, 12, 532, 34), ID_TITLE, font_title);
        make_control(
            window,
            "STATIC",
            "Cut into chunks, shuffle, stitch back together.",
            0,
            at(24, 48, 532, 20),
            ID_SUBTITLE,
            font_small,
        );

        make_control(
            window,
            "STATIC",
            "VIDEO, OR A FOLDER OF VIDEOS TO COMBINE FIRST",
            0,
            at(24, 98, 532, 18),
            ID_MUTED,
            font_small,
        );
        let input_box = make_control(
            window,
            "EDIT",
            "No video or folder chosen yet",
            ES_AUTOHSCROLL | ES_READONLY,
            at(36, 130, 312, 20),
            ID_FIELD,
            font,
        );
        let browse_input = make_control(
            window,
            "BUTTON",
            "Video…",
            WS_TABSTOP | BS_OWNERDRAW,
            at(368, 120, 90, 40),
            ID_BROWSE_FILE,
            font,
        );
        let browse_input_folder = make_control(
            window,
            "BUTTON",
            "Folder…",
            WS_TABSTOP | BS_OWNERDRAW,
            at(466, 120, 90, 40),
            ID_BROWSE_INPUT_FOLDER,
            font,
        );

        make_control(
            window,
            "STATIC",
            "CHUNK LENGTH",
            0,
            at(24, 176, 300, 18),
            ID_MUTED,
            font_small,
        );
        let chunk_edit = make_control(
            window,
            "EDIT",
            "3",
            WS_TABSTOP | ES_AUTOHSCROLL | ES_CENTER,
            at(36, 208, 86, 20),
            ID_CHUNK,
            font,
        );
        make_control(
            window,
            "STATIC",
            "seconds (cuts land on keyframes, so real chunks may differ)",
            0,
            at(148, 209, 408, 20),
            ID_MUTED,
            font_small,
        );

        make_control(
            window,
            "STATIC",
            "SAVE INTO FOLDER",
            0,
            at(24, 254, 300, 18),
            ID_MUTED,
            font_small,
        );
        let folder_box = make_control(
            window,
            "EDIT",
            "No folder chosen yet",
            ES_AUTOHSCROLL | ES_READONLY,
            at(36, 286, 396, 20),
            ID_FIELD,
            font,
        );
        let browse_folder = make_control(
            window,
            "BUTTON",
            "Browse…",
            WS_TABSTOP | BS_OWNERDRAW,
            at(452, 276, 104, 40),
            ID_BROWSE_FOLDER,
            font,
        );

        let smooth = make_control(
            window,
            "BUTTON",
            "Smooth joins: sharp cuts, no hiccups (re-encodes everything, slower)",
            WS_TABSTOP | BS_AUTOCHECKBOX,
            at(24, 330, 532, 26),
            ID_SMOOTH,
            font,
        );
        if find_ffmpeg().is_some() {
            unsafe {
                SendMessageW(smooth, BM_SETCHECK, 1, 0);
            }
        }

        let shuffle = make_control(
            window,
            "BUTTON",
            "Shuffle",
            WS_TABSTOP | BS_OWNERDRAW,
            at(24, 372, 532, 52),
            ID_SHUFFLE,
            font_button,
        );
        let status = make_control(
            window,
            "STATIC",
            "Ready. Choose a video (or a whole folder of videos, subfolders included) and a save folder, set the chunk length, then press Shuffle.",
            SS_NOPREFIX,
            at(24, 438, 532, 52),
            ID_STATUS,
            font,
        );

        HANDLES.with(|cell| {
            cell.set(Some(Handles {
                input_box,
                folder_box,
                chunk_edit,
                smooth,
                browse_input,
                browse_input_folder,
                browse_folder,
                shuffle,
                status,
            }));
        });

        style_title_bar(window);
        unsafe {
            ShowWindow(window, SW_SHOW);
            UpdateWindow(window);
        }

        let mut msg = Msg {
            hwnd: null_mut(),
            message: 0,
            wparam: 0,
            lparam: 0,
            time: 0,
            pt: Point { x: 0, y: 0 },
        };
        unsafe {
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                // Enter on a Browse button should press that button (the dialog
                // manager would otherwise treat Enter as "press Shuffle").
                if msg.message == WM_KEYDOWN && msg.wparam == VK_RETURN {
                    if let Some(ui) = handles() {
                        let focused = GetFocus();
                        if focused == ui.browse_input
                            || focused == ui.browse_input_folder
                            || focused == ui.browse_folder
                        {
                            SendMessageW(focused, BM_CLICK, 0, 0);
                            continue;
                        }
                    }
                }
                // IsDialogMessage gives Tab / Shift+Tab / Enter keyboard handling.
                if IsDialogMessageW(window, &mut msg) == 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
    }
}

#[cfg(windows)]
fn main() {
    gui::run();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_box(typ: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, 8 + body.len() as u32);
        bytes.extend_from_slice(typ);
        bytes.extend_from_slice(body);
        bytes
    }

    fn audio_track(timescale: u32, dts: Vec<u64>) -> Track {
        Track {
            index: 0,
            timescale,
            stsd: Vec::new(),
            has_ctts: false,
            ctts_header: [0; 4],
            has_stss: false,
            samples: Vec::new(),
            dts,
        }
    }

    #[test]
    fn no_item_stays_in_place() {
        for seed in 0..200u64 {
            let original: Vec<usize> = (0..8).collect();
            let shuffled = shuffle_segments(original.clone(), Some(seed)).unwrap();
            assert_eq!(shuffled.len(), original.len());
            assert!(shuffled.iter().zip(&original).all(|(a, b)| a != b));
        }
    }

    #[test]
    fn clashing_neighbours_are_separated() {
        for seed in 0..200u64 {
            let mut order = shuffle_segments((0..12).collect(), Some(seed)).unwrap();
            // Two pairs that must not follow each other.
            let clash = |a: usize, b: usize| (a, b) == (0, 11) || (a, b) == (3, 7);
            trade_places(&mut order, clash);
            assert!(order.windows(2).all(|w| !clash(w[0], w[1])), "{order:?}");
            assert!(order.iter().enumerate().all(|(i, &item)| i != item), "{order:?}");
            order.sort_unstable();
            assert_eq!(order, (0..12).collect::<Vec<usize>>());
        }
    }

    #[test]
    fn same_seed_gives_same_order() {
        let a = shuffle_segments((0..20).collect::<Vec<u32>>(), Some(42)).unwrap();
        let b = shuffle_segments((0..20).collect::<Vec<u32>>(), Some(42)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn rejects_fewer_than_two_items() {
        assert!(shuffle_segments(vec![1], None).is_err());
        assert!(shuffle_segments(Vec::<i32>::new(), None).is_err());
    }

    #[test]
    fn box_tree_round_trips() {
        let inner = raw_box(b"free", &[1, 2, 3]);
        let trak = raw_box(b"trak", &inner);
        let boxes = parse_boxes(&trak, 0).unwrap();
        let mut rewritten = Vec::new();
        for b in &boxes {
            write_box(&mut rewritten, b).unwrap();
        }
        assert_eq!(rewritten, trak);
    }

    #[test]
    fn truncated_box_is_rejected() {
        let mut data = raw_box(b"free", &[1, 2, 3, 4]);
        data.truncate(data.len() - 1);
        assert!(parse_boxes(&data, 0).is_err());
    }

    #[test]
    fn run_lengths_merge_equal_neighbours() {
        assert_eq!(
            run_lengths(&[1, 1, 2, 2, 2, 3]),
            vec![(2, 1), (3, 2), (1, 3)]
        );
        assert!(run_lengths(&[]).is_empty());
    }

    #[test]
    fn cut_index_picks_the_nearest_sample() {
        let track = audio_track(1000, vec![0, 100, 200, 300]);
        assert_eq!(cut_index(&track, 1000, 140), 1);
        assert_eq!(cut_index(&track, 1000, 160), 2);
        assert_eq!(cut_index(&track, 1000, 0), 0);
        assert_eq!(cut_index(&track, 1000, 10_000), 4);
    }

    #[test]
    fn ebml_integers_are_decoded() {
        // Element IDs keep their length marker, sizes lose it.
        assert_eq!(read_vint(&[0x1A, 0x45, 0xDF, 0xA3], true), Some((0x1A45_DFA3, 4)));
        assert_eq!(read_vint(&[0x81], false), Some((1, 1)));
        assert_eq!(read_vint(&[0x40, 0x02], false), Some((2, 2)));
        assert_eq!(read_vint(&[0x00, 0x01], false), None);
        assert_eq!(read_vint(&[0x40], false), None);
    }

    /// Write one SimpleBlock element (track 1, timecode 5) to a temporary file
    /// and read it back with the real parser.
    fn read_test_block(name: &str, flags: u8, body: &[u8]) -> RawBlock {
        let payload = 4 + body.len();
        let mut bytes = vec![
            0xA3,
            0x40 | (payload >> 8) as u8,
            payload as u8,
            0x81,
            0x00,
            0x05,
            flags,
        ];
        bytes.extend_from_slice(body);
        let path = env::temp_dir().join(format!("shuffler_{}_{}.bin", name, process::id()));
        fs::write(&path, &bytes).unwrap();
        let mut file = File::open(&path).unwrap();
        let len = bytes.len() as u64;
        let el = read_element(&mut file, 0, len).unwrap().unwrap();
        let block = read_block(&mut file, &el, 100, len).unwrap().unwrap();
        drop(file);
        let _ = fs::remove_file(&path);
        block
    }

    fn sizes_of(block: &RawBlock) -> Vec<u32> {
        // The frames must also follow each other without gaps.
        for pair in block.frames.windows(2) {
            assert_eq!(pair[0].0 + pair[0].1 as u64, pair[1].0);
        }
        block.frames.iter().map(|f| f.1).collect()
    }

    #[test]
    fn unlaced_block_is_one_frame() {
        let block = read_test_block("plain", 0x80, &[9u8; 10]);
        assert_eq!((block.track, block.timecode, block.key_flag), (1, 105, true));
        assert_eq!(sizes_of(&block), vec![10]);
    }

    #[test]
    fn xiph_lacing_is_split() {
        let mut body = vec![2, 2, 255, 45];
        body.extend_from_slice(&vec![0u8; 2 + 300 + 3]);
        assert_eq!(sizes_of(&read_test_block("xiph", 0x02, &body)), vec![2, 300, 3]);
    }

    #[test]
    fn ebml_lacing_is_split() {
        // Sizes 2, then 2 + 3 = 5 (signed difference), the rest is the last frame.
        let mut body = vec![2, 0x82, 0xC2];
        body.extend_from_slice(&vec![0u8; 2 + 5 + 4]);
        assert_eq!(sizes_of(&read_test_block("ebml", 0x06, &body)), vec![2, 5, 4]);
    }

    #[test]
    fn fixed_lacing_is_split() {
        let mut body = vec![2];
        body.extend_from_slice(&vec![0u8; 12]);
        assert_eq!(sizes_of(&read_test_block("fixed", 0x04, &body)), vec![4, 4, 4]);
    }

    #[test]
    fn ac3_setup_comes_from_the_frame_header() {
        // 48 kHz, 640 kbit/s code, bsid 8, 3/2 channels with LFE.
        let frame = [0x0B, 0x77, 0, 0, 0x54, 0x40, 0xE1, 0x00];
        assert_eq!(ac3_config(&frame), Some([0x50, 0x3D, 0x40]));
        assert_eq!(ac3_config(&[0u8; 8]), None);
    }

    #[test]
    fn opus_setup_is_converted_to_big_endian() {
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, 2]); // version, channels
        head.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        head.extend_from_slice(&48000u32.to_le_bytes());
        head.extend_from_slice(&0i16.to_le_bytes());
        head.push(0); // mapping family
        let config = opus_config(&head).unwrap();
        assert_eq!(config, vec![0, 2, 0x01, 0x38, 0, 0, 0xBB, 0x80, 0, 0, 0]);
    }

    #[test]
    fn mkv_decode_order_times_become_dts_and_ctts() {
        // Presentation times in decode order for I P B B: 0, 3, 1, 2 (x40 ms).
        let frame = |pts: i64, key: bool| Frame {
            pts: pts * 40,
            offset: 0,
            size: 1,
            key,
            dur: 0,
        };
        let m = MkvTrack {
            number: 1,
            kind: 1,
            codec: String::from("V_MPEG4/ISO/AVC"),
            private: Vec::new(),
            default_duration: 40_000_000,
            width: 16,
            height: 16,
            display_width: 0,
            display_height: 0,
            rate: 0.0,
            channels: 0,
            bit_depth: 0,
            language: String::from("und"),
            encoding: None,
            raw: Vec::new(),
            frames: vec![frame(0, true), frame(3, false), frame(1, false), frame(2, false)],
        };
        let (track, _, _) = mkv_track(&m, Vec::new(), 1, 1, 1000, 1_000_000, 0).unwrap();
        assert_eq!(track.dts, vec![0, 40, 80, 120]);
        assert!(track.has_ctts && track.has_stss);
        let ctts: Vec<u32> = track.samples.iter().map(|s| s.cts).collect();
        // dts + cts - delay (one frame = 40 ms) must give back the presentation time.
        assert_eq!(ctts, vec![40, 120, 0, 0]);
        let durations: Vec<u32> = track.samples.iter().map(|s| s.dur).collect();
        assert_eq!(durations, vec![40, 40, 40, 40]);
    }

    #[test]
    fn ebml_sizes_and_ids_are_written_as_the_format_wants() {
        assert_eq!(ebml_size(0), vec![0x80]);
        assert_eq!(ebml_size(126), vec![0xFE]);
        // 127 would be the reserved "unknown size" pattern in one byte.
        assert_eq!(ebml_size(127), vec![0x40, 0x7F]);
        assert_eq!(ebml_size(16382), vec![0x7F, 0xFE]);
        assert_eq!(ebml_size(16383), vec![0x20, 0x3F, 0xFF]);
        assert_eq!(ebml_size_len(0, 8), vec![1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(ebml_size_len(5, 2), vec![0x40, 5]);
        assert_eq!(ebml_id(0xAE), vec![0xAE]);
        assert_eq!(ebml_id(ID_TIMECODE_SCALE), vec![0x2A, 0xD7, 0xB1]);
        assert_eq!(ebml_id(ID_SEGMENT), vec![0x18, 0x53, 0x80, 0x67]);
        assert_eq!(ebml_uint_element(ID_CLUSTER_TIME, 0), vec![0xE7, 0x81, 0x00]);
        assert_eq!(ebml_uint_element(ID_CLUSTER_TIME, 256), vec![0xE7, 0x82, 0x01, 0x00]);
    }

    #[test]
    fn matroska_seek_head_keeps_its_size_when_filled_in() {
        assert_eq!(
            mkv_seek_head(0, 0, 0).len(),
            mkv_seek_head(1 << 40, 1 << 33, 7).len()
        );
    }

    // ----- Combining a folder -------------------------------------------------

    #[test]
    fn folder_names_sort_the_way_people_expect() {
        let mut names = vec!["clip10.mp4", "Clip2.mp4", "clip1.mp4", "clip02b.mp4", "a.mkv"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            vec!["a.mkv", "clip1.mp4", "Clip2.mp4", "clip02b.mp4", "clip10.mp4"]
        );
    }

    #[test]
    fn own_results_are_recognised_by_name() {
        assert!(is_shuffler_output("holiday_shuffled"));
        assert!(is_shuffler_output("Holiday_Shuffled (12)"));
        assert!(!is_shuffler_output("holiday"));
        assert!(!is_shuffler_output("shuffled_holiday"));
        assert!(!is_shuffler_output("clip (2)"));
    }

    #[test]
    fn several_files_read_as_one() {
        let dir = env::temp_dir();
        let a = dir.join(format!("shuffler_multi_a_{}.bin", process::id()));
        let b = dir.join(format!("shuffler_multi_b_{}.bin", process::id()));
        fs::write(&a, [1u8, 2, 3, 4, 5]).unwrap();
        fs::write(&b, [6u8, 7, 8]).unwrap();
        let mut source = MultiSource::new();
        source.add(a.clone(), 5);
        source.add(b.clone(), 3);
        // A read that crosses from the first file into the second.
        source.seek(SeekFrom::Start(3)).unwrap();
        let mut buffer = [0u8; 4];
        source.read_exact(&mut buffer).unwrap();
        assert_eq!(buffer, [4, 5, 6, 7]);
        // Back to the start, and from the end.
        source.seek(SeekFrom::Start(0)).unwrap();
        let mut all = Vec::new();
        source.read_to_end(&mut all).unwrap();
        assert_eq!(all, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(source.seek(SeekFrom::End(-1)).unwrap(), 7);
        drop(source);
        let _ = fs::remove_file(&a);
        let _ = fs::remove_file(&b);
    }

    /// A video sample entry: the fixed header, an `avcC` box and a `btrt` box.
    fn video_entry(avcc: &[u8], bitrate: u32) -> Vec<u8> {
        let mut body = vec![0u8; 78];
        let mut kids = make_box(b"avcC", avcc);
        let mut btrt = vec![0u8; 8];
        btrt.extend_from_slice(&bitrate.to_be_bytes());
        kids.extend_from_slice(&make_box(b"btrt", &btrt));
        body.extend_from_slice(&kids);
        make_box(b"avc1", &body)
    }

    #[test]
    fn bitrate_boxes_do_not_make_two_video_setups_different() {
        let a = video_entry(&[1, 2, 3], 1000);
        let b = video_entry(&[1, 2, 3], 5000);
        let c = video_entry(&[9, 9, 9], 1000);
        assert_ne!(a, b);
        assert_eq!(canonical_entry(&a, true), canonical_entry(&b, true));
        assert_ne!(canonical_entry(&a, true), canonical_entry(&c, true));
    }

    /// An `mp4a` entry with an `esds` box that carries the given bitrate.
    fn audio_entry_with_bitrate(config: &[u8], bitrate: u32) -> Vec<u8> {
        let mut decoder = vec![0x40, 0x15, 0, 0, 0];
        decoder.extend_from_slice(&bitrate.to_be_bytes());
        decoder.extend_from_slice(&bitrate.to_be_bytes());
        decoder.push(0x05);
        decoder.push(config.len() as u8);
        decoder.extend_from_slice(config);
        let mut es = vec![0, 1, 0];
        es.push(0x04);
        es.push(decoder.len() as u8);
        es.extend_from_slice(&decoder);
        let mut esds = vec![0u8; 4];
        esds.push(0x03);
        esds.push(es.len() as u8);
        esds.extend_from_slice(&es);
        let mut body = vec![0u8; 28];
        body.extend_from_slice(&make_box(b"esds", &esds));
        make_box(b"mp4a", &body)
    }

    #[test]
    fn audio_bitrates_do_not_make_two_audio_setups_different() {
        let a = audio_entry_with_bitrate(&[0x12, 0x10], 64_000);
        let b = audio_entry_with_bitrate(&[0x12, 0x10], 128_000);
        let c = audio_entry_with_bitrate(&[0x11, 0x90], 64_000);
        assert_ne!(a, b);
        assert_eq!(canonical_entry(&a, false), canonical_entry(&b, false));
        assert_ne!(canonical_entry(&a, false), canonical_entry(&c, false));
    }

    #[test]
    fn edit_list_is_rebuilt_for_the_combined_length() {
        // Two entries: an empty edit, then the real one that skips 80 ticks.
        let mut elst = vec![0u8; 4];
        push_u32(&mut elst, 2);
        for (duration, media_time) in [(500u32, -1i32), (9000, 80)] {
            push_u32(&mut elst, duration);
            elst.extend_from_slice(&media_time.to_be_bytes());
            elst.extend_from_slice(&[0, 1, 0, 0]);
        }
        let rebuilt = rebuilt_edts(&make_box(b"elst", &elst), 123_456).unwrap();
        // 8 byte box header, version/flags, count, one 12 byte entry.
        assert_eq!(rebuilt.len(), 8 + 4 + 4 + 12);
        assert_eq!(u32_at(&rebuilt, 12).unwrap(), 1);
        assert_eq!(u32_at(&rebuilt, 16).unwrap(), 123_456);
        assert_eq!(u32_at(&rebuilt, 20).unwrap(), 80);
        assert!(rebuilt_edts(&[1, 2, 3], 10).is_none());
    }

    #[test]
    fn durations_are_patched_in_both_header_versions() {
        let mut v0 = vec![0u8; 20];
        set_duration_field(&mut v0, 16, 24, 7000);
        assert_eq!(u32_at(&v0, 16).unwrap(), 7000);
        let mut v1 = vec![0u8; 32];
        v1[0] = 1;
        set_duration_field(&mut v1, 16, 24, 1 << 40);
        assert_eq!(u64_at(&v1, 24).unwrap(), 1 << 40);
    }

    fn sample(offset: u64, dur: u32, cts: u32, sync: bool) -> Sample {
        Sample {
            offset,
            size: 10,
            dur,
            cts,
            sync,
            desc: 1,
        }
    }

    fn movie(name: &str, timescale: u32, base: u64, delay: u32, frames: usize, dur: u32) -> LoadedMovie {
        let samples: Vec<Sample> = (0..frames)
            .map(|i| sample(i as u64 * 10, dur, delay, i % 2 == 0))
            .collect();
        let dts = (0..frames).map(|i| i as u64 * dur as u64).collect();
        let mut stsd = vec![0u8; 4];
        push_u32(&mut stsd, 1);
        stsd.extend_from_slice(&video_entry(&[1, 2, 3], 1000 + base as u32));
        LoadedMovie {
            name: name.to_string(),
            ftyp: None,
            moov: Vec::new(),
            tracks: vec![Track {
                index: 1,
                timescale,
                stsd,
                has_ctts: true,
                ctts_header: [0; 4],
                has_stss: true,
                samples,
                dts,
            }],
            skipped: 0,
            base,
        }
    }

    #[test]
    fn videos_are_appended_on_one_timeline() {
        // 25 fps at timescale 1000 (40 per frame, delay 80), then 50 fps at
        // timescale 2000 (40 per frame again, but delay 40 ticks = 20 ms).
        let movies = vec![movie("a", 1000, 0, 80, 4, 40), movie("b", 2000, 1000, 40, 4, 40)];
        let combined = combine_slot(&movies, 0, None).unwrap();
        let track = &combined.track;
        assert_eq!(track.timescale, 1000);
        assert_eq!(track.samples.len(), 8);
        // The second video's 40 ticks of 1/2000 s become 20 ticks of 1/1000 s.
        let durations: Vec<u32> = track.samples.iter().map(|s| s.dur).collect();
        assert_eq!(durations, vec![40, 40, 40, 40, 20, 20, 20, 20]);
        assert_eq!(combined.starts, vec![0, 160, 240]);
        // Sample positions are shifted by where each file starts.
        assert_eq!(track.samples[0].offset, 0);
        assert_eq!(track.samples[4].offset, 1000);
        // Same bitrate-free setup: one shared sample description.
        assert_eq!(combined.entries.len(), 1);
        // Both videos now show their first picture 80 ticks after decoding it.
        assert_eq!(track.samples[0].cts, 80);
        assert_eq!(track.samples[4].cts, 80);
    }

    #[test]
    fn sound_is_cut_or_stretched_to_the_picture() {
        let mut movies = vec![movie("a", 1000, 0, 0, 4, 40), movie("b", 1000, 1000, 0, 4, 40)];
        // Give each movie a sound track in a 1000 tick timescale. The first runs
        // 30 ticks too long, the second 25 ticks too short.
        for (movie, total) in movies.iter_mut().zip([190u32, 135]) {
            let mut stsd = vec![0u8; 4];
            push_u32(&mut stsd, 1);
            stsd.extend_from_slice(&audio_entry_with_bitrate(&[0x12, 0x10], 64_000));
            // Four sound frames that add up to `total` (the second movie's
            // sound is shorter than 150, so its frames are shorter too).
            let parts = if total >= 160 {
                [50u32, 50, 50, total - 150]
            } else {
                [50u32, 40, 30, total - 120]
            };
            let mut at = 0u64;
            let mut samples = Vec::new();
            let mut dts = Vec::new();
            for (i, dur) in parts.iter().enumerate() {
                samples.push(sample(500 + i as u64 * 10, *dur, 0, true));
                dts.push(at);
                at += *dur as u64;
            }
            movie.tracks.push(Track {
                index: 2,
                timescale: 1000,
                stsd,
                has_ctts: false,
                ctts_header: [0; 4],
                has_stss: false,
                samples,
                dts,
            });
        }
        let video = combine_slot(&movies, 0, None).unwrap();
        let audio = combine_slot(&movies, 1, Some((&video.starts, 1000))).unwrap();
        // Each video's sound adds up to exactly the length of its picture (160).
        assert_eq!(audio.starts, vec![0, 160, 320]);
        assert_eq!(audio.track.dts, vec![0, 50, 100, 150, 160, 210, 250, 280]);
        // The frames themselves keep their length: less than one is no gap.
        let durations: Vec<u32> = audio.track.samples.iter().map(|s| s.dur).collect();
        assert_eq!(durations, vec![50, 50, 50, 40, 50, 40, 30, 15 + 25]);
    }

    #[test]
    fn matroska_times_are_converted_between_scales() {
        assert_eq!(convert_timecode(1000, 1_000_000, 1_000_000), 1000);
        assert_eq!(convert_timecode(1000, 1_000_000, 500_000), 2000);
        // Halves round away from zero, the same way for negative times.
        assert_eq!(convert_timecode(-3, 1_000_000, 2_000_000), -2);
        assert_eq!(convert_timecode(3, 1_000_000, 2_000_000), 2);
        assert_eq!(rescale_u64(1001, 30000, 90000), 3003);
        assert_eq!(rescale_i64(-100, 1000, 2000), -200);
    }

    /// A video track with a keyframe every `gop` frames, `frames` frames of
    /// 40 ms each (25 fps).
    fn keyframe_track(frames: usize, gop: usize) -> Track {
        let samples: Vec<Sample> = (0..frames)
            .map(|i| sample(i as u64 * 10, 40, 0, i % gop == 0))
            .collect();
        let dts = (0..frames).map(|i| i as u64 * 40).collect();
        Track {
            index: 1,
            timescale: 1000,
            stsd: Vec::new(),
            has_ctts: false,
            ctts_header: [0; 4],
            has_stss: true,
            samples,
            dts,
        }
    }

    fn chunk_seconds(track: &Track, bounds: &[usize]) -> Vec<f64> {
        let mut starts = vec![0usize];
        starts.extend_from_slice(bounds);
        starts.push(track.samples.len());
        starts
            .windows(2)
            .map(|w| (track.dts_at(w[1]) - track.dts_at(w[0])) as f64 / 1000.0)
            .collect()
    }

    impl Track {
        fn dts_at(&self, i: usize) -> u64 {
            if i < self.dts.len() {
                self.dts[i]
            } else {
                self.dts.last().copied().unwrap_or(0) + self.samples.last().map_or(0, |s| s.dur as u64)
            }
        }
    }

    #[test]
    fn chunks_follow_the_asked_length_as_closely_as_keyframes_allow() {
        // Keyframes every 2 s (50 frames), 60 s long, 3 s asked for: every cut
        // is either 2 s or 4 s away, equally far from 3 s, and the later one
        // wins, so all chunks are the same length instead of alternating.
        let track = keyframe_track(1500, 50);
        let lengths = chunk_seconds(&track, &video_bounds(&track, 3.0, None));
        assert!(lengths.len() >= 10);
        // Every chunk is 4 s; the last 4 s may be split into two 2 s chunks.
        let (body, tail) = lengths.split_at(lengths.len() - 2);
        assert!(body.iter().all(|&l| (l - 4.0).abs() < 1e-9), "{lengths:?}");
        assert!((tail.iter().sum::<f64>() - 4.0).abs() < 1e-9, "{lengths:?}");

        // Keyframes every 1 s: chunks are exactly 3 s.
        let track = keyframe_track(1500, 25);
        let lengths = chunk_seconds(&track, &video_bounds(&track, 3.0, None));
        assert!(lengths.iter().all(|&l| (l - 3.0).abs() < 1e-9), "{lengths:?}");

        // Keyframes every 10 s cannot give 3 s chunks; the nearest is 10 s.
        let track = keyframe_track(2250, 250);
        let lengths = chunk_seconds(&track, &video_bounds(&track, 3.0, None));
        assert_eq!(lengths.len(), 9);
        assert!(lengths.iter().all(|&l| (l - 10.0).abs() < 1e-9), "{lengths:?}");

        // A closer keyframe before the target beats a farther one after it.
        let track = keyframe_track(1500, 70); // every 2.8 s
        let lengths = chunk_seconds(&track, &video_bounds(&track, 3.0, None));
        assert!(lengths[..lengths.len() - 1].iter().all(|&l| (l - 2.8).abs() < 1e-9), "{lengths:?}");
    }

    #[test]
    fn no_tiny_chunk_is_left_at_the_end() {
        // 10.2 s long, keyframes every second, 3 s asked for.
        let track = keyframe_track(255, 25);
        let lengths = chunk_seconds(&track, &video_bounds(&track, 3.0, None));
        assert!(lengths.iter().all(|&l| l >= 1.5), "{lengths:?}");
        assert!((lengths.iter().sum::<f64>() - 10.2).abs() < 1e-9);
    }

    #[test]
    fn cuts_can_be_limited_to_allowed_keyframes() {
        let track = keyframe_track(1500, 25);
        // Only every third keyframe (every 3 s) is a clean starting point.
        let allowed: Vec<bool> = (0..1500).map(|i| i % 75 == 0).collect();
        let bounds = video_bounds(&track, 4.0, Some(&allowed));
        assert!(bounds.iter().all(|&b| b % 75 == 0), "{bounds:?}");
        let lengths = chunk_seconds(&track, &bounds);
        assert!(lengths[..lengths.len() - 1].iter().all(|&l| (l - 3.0).abs() < 1e-9), "{lengths:?}");
    }

    #[test]
    fn idr_pictures_are_told_from_other_keyframes() {
        // H.264 with 4 byte lengths: SEI (6), then an IDR slice (5) ...
        let idr = [0, 0, 0, 3, 0x06, 1, 2, 0, 0, 0, 2, 0x65, 0x88];
        assert_eq!(starts_cleanly(&idr, 4, false), Start::Clean);
        // ... or a plain slice (1) as the first picture of an open GOP.
        let open = [0, 0, 0, 2, 0x09, 0xF0, 0, 0, 0, 2, 0x41, 0x9A];
        assert_eq!(starts_cleanly(&open, 4, false), Start::Open);
        // H.265: IDR_W_RADL (19) is clean, CRA (21) is not, parameter sets are skipped.
        let hevc_idr = [0, 0, 0, 2, 0x40, 1, 0, 0, 0, 2, 19 << 1, 1];
        let hevc_cra = [0, 0, 0, 2, 0x40, 1, 0, 0, 0, 2, 21 << 1, 1];
        assert_eq!(starts_cleanly(&hevc_idr, 4, true), Start::Clean);
        assert_eq!(starts_cleanly(&hevc_cra, 4, true), Start::Cra);
        // A CRA picture is relabelled as BLA_N_LP (18); nothing else changes.
        let mut frame = hevc_cra.to_vec();
        cra_to_bla(&mut frame, 4);
        assert_eq!(frame[10], 18 << 1);
        assert_eq!(frame[..10], hevc_cra[..10]);
        assert_eq!(frame[11], hevc_cra[11]);
        let mut frame = hevc_idr.to_vec();
        cra_to_bla(&mut frame, 4);
        assert_eq!(frame, hevc_idr.to_vec());
        // Nothing decisive in what was read: do not rule the keyframe out.
        assert_eq!(starts_cleanly(&[0, 0, 0, 1, 0x06], 4, false), Start::Clean);
    }

    #[test]
    fn folders_inside_folders_are_searched_all_the_way_down() {
        let root = env::temp_dir().join(format!("shuffler_tree_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let make = |relative: &str| {
            let path = root.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, b"x").unwrap();
        };
        make("b.mkv");
        make("a.mp4");
        make("notes.txt");
        make("Season 2/ep10.mkv");
        make("Season 2/ep2.mkv");
        make("Season 1/ep1.mkv");
        make("Season 1/extras/deep/deeper/bonus.webm");
        make("Season 1/extras/clip_shuffled.mkv");
        make(".hidden/secret.mkv");
        make("Season 1/.cache/thumb.mkv");
        fs::create_dir_all(root.join("empty/also empty")).unwrap();

        let found = list_videos(&root).unwrap();
        let names: Vec<String> = found
            .videos
            .iter()
            .map(|(name, _)| name.replace('\\', "/"))
            .collect();
        assert_eq!(
            names,
            vec![
                "a.mp4",
                "b.mkv",
                "Season 1/ep1.mkv",
                "Season 1/extras/deep/deeper/bonus.webm",
                "Season 2/ep2.mkv",
                "Season 2/ep10.mkv",
            ]
        );
        assert_eq!(found.earlier.len(), 1);
        assert!(found.earlier[0].replace('\\', "/").ends_with("extras/clip_shuffled.mkv"));
        // Season 1, extras, deep, deeper, Season 2, empty, also empty.
        assert_eq!(found.subfolders, 7);
        assert!(found.unreadable.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn folders_marked_hidden_in_windows_are_not_searched() {
        let root = env::temp_dir().join(format!("shuffler_winhidden_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("Shown/inner")).unwrap();
        fs::create_dir_all(root.join("Secret/inner")).unwrap();
        fs::write(root.join("Shown/a.mkv"), b"x").unwrap();
        fs::write(root.join("Secret/b.mkv"), b"x").unwrap();
        fs::write(root.join("Secret/inner/c.mkv"), b"x").unwrap();
        let status = Command::new("attrib")
            .arg("+h")
            .arg(root.join("Secret"))
            .status()
            .unwrap();
        assert!(status.success());

        let found = list_videos(&root).unwrap();
        let names: Vec<String> = found
            .videos
            .iter()
            .map(|(name, _)| name.replace('\\', "/"))
            .collect();
        assert_eq!(names, vec!["Shown/a.mkv"]);
        assert_eq!(found.hidden_folders, 1);
        // Only folders inside the chosen one are skipped: a hidden folder can
        // still be the one that is picked.
        let inside = list_videos(&root.join("Secret")).unwrap();
        assert_eq!(inside.videos.len(), 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn every_unreadable_video_is_listed_in_a_text_file() {
        let root = env::temp_dir().join(format!("shuffler_broken_{}", process::id()));
        let out = env::temp_dir().join(format!("shuffler_broken_out_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&out);
        fs::create_dir_all(root.join("Season 1")).unwrap();
        fs::write(root.join("a.mp4"), b"this is not a video at all").unwrap();
        fs::write(root.join("Season 1/b.mkv"), b"neither is this one....").unwrap();
        fs::write(root.join("Season 1/c.mp4"), b"x").unwrap();

        let error = shuffle_folder(root.as_path(), 3.0, FolderOutput::Folder(out.as_path()), Some(1), Convert::Never)
            .err()
            .expect("junk files cannot be shuffled")
            .to_string();
        // All three are named, not just the first one that failed.
        assert!(error.contains("3 of 3"), "{error}");

        let listing: Vec<PathBuf> = fs::read_dir(&out)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .collect();
        // Nothing but the list is written to the output folder.
        assert_eq!(listing.len(), 1);
        assert_eq!(listing[0].extension().and_then(|e| e.to_str()), Some("txt"));
        assert!(error.contains(&listing[0].display().to_string()), "{error}");
        let text = fs::read_to_string(&listing[0]).unwrap().replace("\r\n", "\n");
        assert!(text.contains("a.mp4"));
        assert!(text.contains("b.mkv"));
        assert!(text.contains("c.mp4"));
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn the_list_of_files_to_fix_names_the_stage_and_every_reason() {
        let root = env::temp_dir().join(format!("shuffler_list_{}", process::id()));
        let out = root.join("out");
        let _ = fs::remove_dir_all(&root);
        let folder = root.join("My Videos");
        let broken: Vec<BrokenVideo> = (0..7)
            .map(|i| BrokenVideo {
                name: format!("clip{i}.mp4"),
                path: folder.join(format!("clip{i}.mp4")),
                reason: String::from("line one\nline two"),
            })
            .collect();
        let skipped = vec![String::from("Private (access denied)")];
        let list =
            FailureList::new(FolderOutput::Folder(out.as_path()), folder.as_path(), 10, &skipped)
                .unwrap();

        let error = list.write("converting", &broken, Some("it broke"));
        assert!(error.downcast_ref::<FilesListed>().is_some());
        let error = error.to_string();
        assert!(error.contains("7 of 10"), "{error}");
        // The window shows five, each on one line; the file has all of them.
        assert!(error.contains("line one line two"), "{error}");
        assert!(error.contains("... and 2 more"), "{error}");

        let files: Vec<PathBuf> = fs::read_dir(&out).unwrap().flatten().map(|e| e.path()).collect();
        assert_eq!(files.len(), 1);
        assert_eq!(
            files[0].file_name().and_then(|n| n.to_str()),
            Some("My Videos_files_to_fix.txt")
        );
        let text = fs::read_to_string(&files[0]).unwrap().replace("\r\n", "\n");
        for i in 0..7 {
            assert!(text.contains(&format!("clip{i}.mp4")), "{text}");
        }
        assert!(text.contains("Stopped: converting"), "{text}");
        assert!(text.contains("Error:   it broke"), "{text}");
        assert!(text.contains("line one\n              line two"), "{text}");
        assert!(text.contains("Private (access denied)"), "{text}");

        // A second failure never replaces the first list.
        list.write("converting", &broken, None);
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_list_goes_next_to_a_chosen_output_file() {
        let root = env::temp_dir().join(format!("shuffler_list_file_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        let target = root.join("results").join("mix.mp4");
        let folder = root.join("videos");
        let list = FailureList::new(FolderOutput::File(target.as_path()), folder.as_path(), 1, &[])
            .unwrap();
        assert_eq!(list.dir, root.join("results"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn videos_with_and_without_sound_are_all_listed() {
        let with_sound = |name: &str| {
            let mut m = movie(name, 1000, 0, 0, 4, 40);
            m.tracks.push(audio_track(1000, vec![0, 40]));
            m
        };
        let silent = |name: &str| movie(name, 1000, 0, 0, 4, 40);
        let originals: Vec<(String, PathBuf)> = (0..14)
            .map(|i| (format!("v{i}.mp4"), PathBuf::from(format!("/x/v{i}.mp4"))))
            .collect();

        // All alike: nothing to report.
        let same = vec![with_sound("v0.mp4"), with_sound("v1.mp4")];
        assert!(find_sound_mismatch(&same, &originals).is_empty());
        let same = vec![silent("v0.mp4"), silent("v1.mp4")];
        assert!(find_sound_mismatch(&same, &originals).is_empty());

        // Most have sound: every silent one is listed, however many there are
        // (the old message named five at most).
        let movies: Vec<LoadedMovie> = (0..14)
            .map(|i| {
                if i < 8 {
                    with_sound(&format!("v{i}.mp4"))
                } else {
                    silent(&format!("v{i}.mp4"))
                }
            })
            .collect();
        let found = find_sound_mismatch(&movies, &originals);
        let names: Vec<&str> = found.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, vec!["v8.mp4", "v9.mp4", "v10.mp4", "v11.mp4", "v12.mp4", "v13.mp4"]);
        assert_eq!(found[0].path, PathBuf::from("/x/v8.mp4"));
        assert!(found[0].reason.contains("no sound"), "{}", found[0].reason);
        assert!(found[0].reason.contains("8 of the 14"), "{}", found[0].reason);

        // Most are silent: the ones with sound are listed.
        let movies = vec![silent("v0.mp4"), with_sound("v1.mp4"), silent("v2.mp4")];
        let found = find_sound_mismatch(&movies, &originals);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "v1.mp4");
        assert!(found[0].reason.contains("has sound"), "{}", found[0].reason);

        // Equal groups: the silent ones are the ones to fix.
        let movies = vec![with_sound("v0.mp4"), silent("v1.mp4"), with_sound("v2.mp4"), silent("v3.mp4")];
        let names: Vec<String> = find_sound_mismatch(&movies, &originals)
            .into_iter()
            .map(|b| b.name)
            .collect();
        assert_eq!(names, vec!["v1.mp4", "v3.mp4"]);
    }

    #[test]
    fn data_that_runs_past_the_end_of_the_file_is_noticed() {
        assert!(check_data_fits([10u64, 99, 100].into_iter(), 3, 100).is_ok());
        let error = check_data_fits([10u64, 101, 500].into_iter(), 3, 100)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 of 3"), "{error}");
        assert!(error.contains("cut short"), "{error}");
        assert!(check_data_fits(std::iter::empty(), 0, 100).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_back_up_the_tree_does_not_loop_forever() {
        let root = env::temp_dir().join(format!("shuffler_loop_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("inner")).unwrap();
        fs::write(root.join("inner/clip.mkv"), b"x").unwrap();
        std::os::unix::fs::symlink(&root, root.join("inner/back")).unwrap();
        let found = list_videos(&root).unwrap();
        assert_eq!(found.videos.len(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parameter_sets_are_read_from_the_codec_setup() {
        // avcC: version, 3 profile bytes, 4 byte lengths, 1 SPS, 2 PPS.
        let mut avcc = vec![1, 0x64, 0, 0x1F, 0xFF, 0xE1, 0, 3, 0x67, 1, 2, 2];
        avcc.extend_from_slice(&[0, 2, 0x68, 9, 0, 1, 0x68]);
        let mut track = test_mkv_track("V_MPEG4/ISO/AVC", avcc);
        let sets = parameter_sets(&track.private, in_band_codec(&track.codec).unwrap()).unwrap();
        assert_eq!(
            sets,
            vec![0, 0, 0, 3, 0x67, 1, 2, 0, 0, 0, 2, 0x68, 9, 0, 0, 0, 1, 0x68]
        );
        assert_eq!(nal_length_size(&track), Some(4));
        // hvcC: 22 header bytes, 2 arrays (VPS, SPS), 2 byte lengths.
        let mut hvcc = vec![0u8; 22];
        hvcc[21] = 0x03;
        hvcc.push(2);
        hvcc.extend_from_slice(&[0xA0, 0, 1, 0, 2, 0x40, 1]);
        hvcc.extend_from_slice(&[0xA1, 0, 1, 0, 3, 0x42, 1, 7]);
        track = test_mkv_track("V_MPEGH/ISO/HEVC", hvcc);
        assert_eq!(
            parameter_sets(&track.private, in_band_codec(&track.codec).unwrap()).unwrap(),
            vec![0, 0, 0, 2, 0x40, 1, 0, 0, 0, 3, 0x42, 1, 7]
        );
        // Other codecs and damaged setups give nothing.
        assert!(in_band_codec("V_VP9").is_none());
        assert!(parameter_sets(&[1, 0, 0], false).is_none());
    }

    fn test_mkv_track(codec: &str, private: Vec<u8>) -> MkvTrack {
        MkvTrack {
            number: 1,
            kind: 1,
            codec: codec.to_string(),
            private,
            default_duration: 0,
            width: 640,
            height: 360,
            display_width: 640,
            display_height: 360,
            rate: 0.0,
            channels: 0,
            bit_depth: 0,
            language: String::from("und"),
            encoding: None,
            raw: Vec::new(),
            frames: Vec::new(),
        }
    }

    #[test]
    fn parameter_sets_go_after_a_leading_delimiter() {
        let switch = ParamSwitch {
            hevc: false,
            length_size: 4,
            bases: vec![0, 1000],
            sets: vec![vec![1], vec![2]],
        };
        // Access unit delimiter (type 9) first: insert after it.
        assert_eq!(switch.insert_at(&[0, 0, 0, 2, 0x09, 0xF0, 0, 0, 0, 2, 0x65, 0x88]), 6);
        // Otherwise at the very start.
        assert_eq!(switch.insert_at(&[0, 0, 0, 2, 0x65, 0x88]), 0);
        assert_eq!(switch.clip_of(0), 0);
        assert_eq!(switch.clip_of(999), 0);
        assert_eq!(switch.clip_of(1000), 1);
        assert_eq!(switch.clip_of(5000), 1);
    }

    #[test]
    fn only_pictures_that_fit_inside_1080p_are_put_in_the_frame() {
        assert!(needs_full_hd((640, 360)));
        assert!(needs_full_hd((1280, 720)));
        assert!(needs_full_hd((1920, 800))); // a wide film: height is below 1080
        assert!(needs_full_hd((1440, 1080)));
        assert!(!needs_full_hd((1920, 1080)));
        assert!(!needs_full_hd((3840, 2160)));
        assert!(!needs_full_hd((2560, 1080)));
        assert!(!needs_full_hd((0, 0)));
    }

    #[test]
    fn turned_and_stretched_pictures_are_measured_as_they_are_shown() {
        let turned = [0, 0x0001_0000, -0x0001_0000, 0];
        let phone = Picture::new((1920, 1080), (1920, 1080), turned);
        assert_eq!(phone.shown, (1080, 1920));
        assert!(!phone.is_upright());
        let full = Picture::new((1920, 1080), (1920, 1080), UPRIGHT);
        // Mixed: only the turned one is converted. All alike: none.
        assert_eq!(videos_to_convert(&[Some(full), Some(phone)]), vec![(1, (1080, 1920))]);
        assert!(videos_to_convert(&[Some(phone), Some(phone)]).is_empty());
        assert!(videos_to_convert(&[Some(full), Some(full), None]).is_empty());
        // A widescreen DVD, once with its size and once with only its shape.
        assert_eq!(Picture::new((720, 576), (1024, 576), UPRIGHT).shown, (1024, 576));
        assert_eq!(Picture::new((720, 576), (16, 9), UPRIGHT).shown, (1024, 576));
        assert_eq!(Picture::new((640, 360), (0, 0), UPRIGHT).shown, (640, 360));
        // Shown at 1920x1080 but stored smaller: does not join with real 1080p.
        let wide = Picture::new((1440, 1080), (1920, 1080), UPRIGHT);
        assert_eq!(videos_to_convert(&[Some(wide), Some(full)]), vec![(0, (1920, 1080))]);
    }

    #[test]
    fn cuts_keep_away_from_blurry_keyframes() {
        // Keyframes every 2 s, 20 s, 3 s chunks.
        let keys: Vec<f64> = (0..10).map(|i| i as f64 * 2.0).collect();
        let cuts = sharp_cuts(&keys, 20.0, 3.0);
        assert_eq!(cuts, vec![3.0, 6.5, 9.5, 12.5, 15.5, 18.5]);
        // Just before one counts too, and a sliver at the end is not cut off.
        assert_eq!(sharp_cuts(&[0.0, 3.1], 4.5, 3.0), Vec::<f64>::new());
        assert_eq!(sharp_cuts(&[0.0, 3.1], 6.0, 3.0), vec![3.6]);
        // Keyframes everywhere: just cut.
        let keys: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        assert_eq!(sharp_cuts(&keys, 6.0, 3.0), vec![3.0]);
    }

    #[test]
    fn the_last_picture_does_not_wait_for_missing_ones() {
        // I P B B, then a P that would have had two B-frames before it.
        let mut track = keyframe_track(5, 100);
        track.has_ctts = true;
        for (sample, cts) in track.samples.iter_mut().zip([80, 160, 40, 40, 160]) {
            sample.cts = cts;
        }
        track.samples[2].cts = 40;
        close_end_gap(&mut track);
        let shown: Vec<u64> = track.samples.iter().zip(&track.dts).map(|(s, t)| t + s.cts as u64).collect();
        let mut sorted = shown.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![80, 120, 160, 200, 240], "{shown:?}");
    }

    #[test]
    fn a_cancelled_run_stops_and_writes_no_list() {
        let root = env::temp_dir().join(format!("shuffler_cancel_{}", process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("in")).unwrap();
        fs::create_dir_all(root.join("out")).unwrap();
        fs::write(root.join("in/a.mp4"), b"not a video").unwrap();
        let job = Arc::new(Job::default());
        job.cancel();
        set_job(job);
        let error = shuffle_folder(&root.join("in"), 3.0, FolderOutput::Folder(&root.join("out")), None, Convert::WhenNeeded)
            .err()
            .unwrap();
        set_job(Arc::default());
        assert!(error.downcast_ref::<Cancelled>().is_some());
        assert_eq!(fs::read_dir(root.join("out")).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn small_pictures_keep_their_size_and_are_centred_in_the_1080p_frame() {
        // No upscaling: the picture keeps its own size, black fills the rest.
        assert_eq!(letterbox(640, 360, FULL_HD), (640, 360, 640, 360));
        assert_eq!(letterbox(1280, 720, FULL_HD), (1280, 720, 320, 180));
        // 4:3 gets bars on all four sides.
        assert_eq!(letterbox(640, 480, FULL_HD), (640, 480, 640, 300));
        // A wide film gets bars above and below only.
        assert_eq!(letterbox(1920, 800, FULL_HD), (1920, 800, 0, 140));
        // A picture that is already full height gets bars left and right only.
        assert_eq!(letterbox(1440, 1080, FULL_HD), (1440, 1080, 240, 0));
        // Always even numbers, always inside the frame, never bigger than the input.
        for (w, h) in [(853, 480), (1000, 333), (320, 241), (1919, 1079), (7, 5)] {
            let (sw, sh, x, y) = letterbox(w, h, FULL_HD);
            assert!(sw % 2 == 0 && sh % 2 == 0 && x % 2 == 0 && y % 2 == 0, "{w}x{h}");
            assert!(x + sw <= 1920 && y + sh <= 1080, "{w}x{h}");
            assert!(sw <= w && sh <= h, "{w}x{h}");
        }
        // A picture bigger than the frame (not normally sent here) is scaled down to fit.
        assert_eq!(letterbox(3840, 2160, FULL_HD), (1920, 1080, 0, 0));
        assert_eq!(letterbox(2560, 1080, FULL_HD), (1920, 810, 0, 134));
    }
}

#[cfg(test)]
mod e2e_tests;
