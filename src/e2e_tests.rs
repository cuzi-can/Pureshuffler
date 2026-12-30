//! Complete runs, from real input files to a finished output file. They need
//! FFmpeg and ffprobe on the PATH, so they only run when asked for:
//!
//!     cargo test -- --ignored

use super::*;
use std::collections::HashMap;

/// A fresh folder for one test, removed again when the test passes or fails.
fn work_folder(name: &str) -> TempFolder {
    let dir = env::temp_dir().join(format!("shuffler_e2e_{name}_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("in")).unwrap();
    fs::create_dir_all(dir.join("out")).unwrap();
    TempFolder(dir)
}

/// Runs FFmpeg with space separated arguments, then the output path.
fn ffmpeg(args: &str, output: &Path) {
    let result = Command::new("ffmpeg")
        .args(["-y", "-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(args.split_whitespace())
        .arg(output)
        .output()
        .expect("FFmpeg is needed for this test");
    let errors = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "ffmpeg {args}: {errors}");
}

/// Everything FFmpeg complains about while decoding the file.
fn decode_errors(path: &Path, seek: Option<f64>) -> String {
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-hide_banner", "-loglevel", "error"]);
    if let Some(seconds) = seek {
        command.args(["-ss", &seconds.to_string()]);
    }
    let result = command
        .arg("-i")
        .arg(path)
        // Every picture at exactly its own time, also if the frame rate changes.
        .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-enc_time_base", "1:90000"])
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    String::from_utf8_lossy(&result.stderr).into_owned()
}

/// One ffprobe value of the first video stream.
fn probe(path: &Path, entry: &str) -> String {
    let result = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", &format!("stream={entry}"), "-of", "csv=p=0"])
        .arg(path)
        .output()
        .unwrap();
    String::from_utf8_lossy(&result.stdout).trim().trim_end_matches(',').to_string()
}

fn frame_count(path: &Path) -> usize {
    probe(path, "nb_read_frames").parse().unwrap()
}

/// Width and height of the part of the picture that is not black, `at` seconds in.
fn lit_area(path: &Path, at: f64) -> (usize, usize) {
    let size = probe(path, "width,height");
    let (w, h) = size.split_once(',').unwrap();
    let (w, h): (usize, usize) = (w.parse().unwrap(), h.parse().unwrap());
    let result = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-ss", &at.to_string(), "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .output()
        .unwrap();
    let data = result.stdout;
    assert_eq!(data.len(), w * h, "{}", String::from_utf8_lossy(&result.stderr));
    let columns = (0..w).filter(|&x| (0..h).any(|y| data[y * w + x] > 100)).count();
    let rows = (0..h).filter(|&y| (0..w).any(|x| data[y * w + x] > 100)).count();
    (columns, rows)
}

fn load(path: &Path) -> (File, Vec<Track>) {
    let mut file = File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    let (_, _, tracks, _) = load_mp4(&mut file, len).unwrap();
    (file, tracks)
}

/// How long the sound waits before it starts (the empty edit), in seconds.
fn sound_delay(path: &Path) -> f64 {
    let mut file = File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    let (_, moov, tracks, _) = load_mp4(&mut file, len).unwrap();
    let kids = match &moov[tracks[1].index].body {
        Body::Container(kids) => kids,
        Body::Leaf(_) => panic!("empty track"),
    };
    let empty = find_leaf(kids, b"edts").and_then(read_edts).map_or(0, |edit| edit.0);
    empty as f64 / movie_timescale(&moov) as f64
}

fn seconds(track: &Track) -> f64 {
    track.samples.iter().map(|s| s.dur as f64).sum::<f64>() / track.timescale as f64
}

/// Finds every sample of the shuffled MP4 back in the source by its bytes and
/// returns the biggest difference in seconds between where sound and picture
/// that play at the same moment came from.
fn worst_drift(source: &Path, output: &Path) -> f64 {
    let read = |file: &mut File, s: &Sample| {
        let mut bytes = vec![0u8; s.size as usize];
        file.seek(SeekFrom::Start(s.offset)).unwrap();
        file.read_exact(&mut bytes).unwrap();
        bytes
    };
    let (mut in_file, in_tracks) = load(source);
    let (mut out_file, out_tracks) = load(output);
    // For each track: (time in the output, time in the source minus that).
    let mut shifts: Vec<Vec<(f64, f64)>> = Vec::new();
    for (ti, (a, b)) in in_tracks.iter().zip(&out_tracks).enumerate() {
        let delay = if ti == 1 { sound_delay(output) } else { 0.0 };
        let mut known: HashMap<Vec<u8>, f64> = HashMap::new();
        for (s, &t) in a.samples.iter().zip(&a.dts) {
            known.insert(read(&mut in_file, s), t as f64 / a.timescale as f64);
        }
        let mut list = Vec::new();
        for (s, &t) in b.samples.iter().zip(&b.dts) {
            let at = delay + t as f64 / b.timescale as f64;
            if let Some(from) = known.get(&read(&mut out_file, s)) {
                list.push((at, from - at));
            }
        }
        assert!(list.len() > 10);
        shifts.push(list);
    }
    let mut worst = 0f64;
    for &(at, shift) in &shifts[1] {
        let i = shifts[0].partition_point(|v| v.0 <= at).saturating_sub(1);
        // Next to a join the sound may belong to the chunk on the other side.
        let near = [i.saturating_sub(2), i, (i + 2).min(shifts[0].len() - 1)];
        let best = near
            .iter()
            .map(|&k| (shifts[0][k].1 - shift).abs())
            .fold(f64::MAX, f64::min);
        worst = worst.max(best);
    }
    worst
}

const PICTURE: &str = "-f lavfi -i testsrc2=s=320x240:r=25";
const NOISE: &str = "-f lavfi -i anoisesrc=r=48000";

#[test]
#[ignore = "needs FFmpeg"]
fn a_combined_mp4_plays_to_the_end_when_the_first_video_is_an_mkv() {
    let dir = work_folder("mkvfirst");
    let codec = "-t 4 -c:v libx264 -bf 2 -g 25 -c:a aac";
    ffmpeg(&format!("{PICTURE} {NOISE} {codec}"), &dir.0.join("in/a.mkv"));
    ffmpeg(&format!("{PICTURE} {NOISE} {codec}"), &dir.0.join("in/b.mp4"));
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&dir.0.join("out")), Some(1), Convert::Never).unwrap();
    assert_eq!(frame_count(&done.path), 200);
}

#[test]
#[ignore = "needs FFmpeg"]
fn sound_stays_in_step_when_it_is_not_as_long_as_the_picture() {
    let dir = work_folder("drift");
    for (name, video, audio) in [("short", 12.0, 9.4), ("bit", 12.0, 11.7), ("long", 12.0, 14.5)] {
        let input = dir.0.join(format!("in/{name}.mp4"));
        ffmpeg(
            &format!(
                "-f lavfi -t {video} -i testsrc2=s=320x240:r=25 -f lavfi -t {audio} -i anoisesrc=r=48000 \
                 -c:v libx264 -bf 0 -g 25 -sc_threshold 0 -c:a aac"
            ),
            &input,
        );
        for seed in 0..6 {
            let output = dir.0.join(format!("out/{name}{seed}.mp4"));
            shuffle_video(&input, 1.0, Some(&output), Some(seed)).unwrap();
            let drift = worst_drift(&input, &output);
            assert!(drift < 0.1, "{name}, seed {seed}: {drift} s");
            let (_, tracks) = load(&output);
            let gap = seconds(&tracks[0]) - seconds(&tracks[1]) - sound_delay(&output);
            assert!(gap.abs() < 0.1, "{name}, seed {seed}: lengths differ by {gap} s");
        }
    }
}

#[test]
#[ignore = "needs FFmpeg"]
fn rotated_clips_keep_their_shape_and_stand_upright() {
    let dir = work_folder("rotate");
    let codec = "-t 3 -c:v libx264 -g 25 -pix_fmt yuv420p";
    let plain = dir.0.join("plain.mp4");
    ffmpeg(&format!("-f lavfi -i color=white:s=640x360:r=25 {codec}"), &plain);
    ffmpeg(
        &format!("-display_rotation 90 -i {} -c copy", plain.display()),
        &dir.0.join("in/b.mp4"),
    );
    ffmpeg(&format!("-f lavfi -i color=white:s=1280x720:r=25 {codec}"), &dir.0.join("in/a.mp4"));
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&dir.0.join("out")), Some(1), Convert::WhenNeeded).unwrap();
    assert_eq!(probe(&done.path, "width,height"), "1920,1080");
    let mut seen: Vec<(usize, usize)> = (0..6).map(|i| lit_area(&done.path, i as f64 + 0.5)).collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, vec![(360, 640), (1280, 720)]);
}

#[test]
#[ignore = "needs FFmpeg"]
fn clips_that_are_all_rotated_alike_are_not_converted() {
    let dir = work_folder("allrotated");
    let plain = dir.0.join("plain.mp4");
    ffmpeg("-f lavfi -i color=white:s=640x360:r=25 -t 3 -c:v libx264 -g 25 -pix_fmt yuv420p", &plain);
    for name in ["a", "b"] {
        ffmpeg(
            &format!("-display_rotation 90 -i {} -c copy", plain.display()),
            &dir.0.join(format!("in/{name}.mp4")),
        );
    }
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&dir.0.join("out")), Some(1), Convert::WhenNeeded).unwrap();
    assert_eq!(probe(&done.path, "width,height"), "640,360");
    assert_eq!(frame_count(&done.path), 150);
}

#[test]
#[ignore = "needs FFmpeg"]
fn pixels_that_are_not_square_are_shown_at_the_right_shape() {
    let dir = work_folder("sar");
    // 720x576 shown as 1024x576 (a widescreen DVD).
    for name in ["a", "b"] {
        ffmpeg(
            "-f lavfi -i color=white:s=720x576:r=25 -t 3 -vf setsar=64/45 -c:v libx264 -g 25 -pix_fmt yuv420p",
            &dir.0.join(format!("in/{name}.mp4")),
        );
    }
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&dir.0.join("out")), Some(1), Convert::WhenNeeded).unwrap();
    assert_eq!(lit_area(&done.path, 0.5), (1024, 576));
}

#[test]
#[ignore = "needs FFmpeg"]
fn open_gop_h265_in_an_mp4_joins_cleanly() {
    let dir = work_folder("opengop");
    let input = dir.0.join("in/a.mp4");
    ffmpeg(
        &format!(
            "{PICTURE} {NOISE} -t 12 -c:v libx265 -tag:v hvc1 -x265-params \
             log-level=none:open-gop=1:keyint=25:min-keyint=25:scenecut=0:bframes=4 -c:a aac"
        ),
        &input,
    );
    assert_eq!(decode_errors(&input, None), "");
    let mkv = dir.0.join("in/a.mkv");
    ffmpeg(&format!("-i {} -c copy", input.display()), &mkv);
    // Some seeds put a chunk right after one that used the same picture numbers.
    for seed in 0..25 {
        let output = dir.0.join(format!("out/{seed}.mkv"));
        shuffle_video(&mkv, 1.0, Some(&output), Some(seed)).unwrap();
        assert_eq!(decode_errors(&output, None), "", "mkv, seed {seed}");
        // No two pictures at the same moment, and none missing in between.
        let mut file = File::open(&output).unwrap();
        let len = file.metadata().unwrap().len();
        let (_, found) = scan_matroska(&mut file, len).unwrap();
        let mut shown: Vec<i64> = found[0].frames.iter().map(|f| f.pts).collect();
        shown.sort_unstable();
        assert!(shown.windows(2).all(|w| (w[1] - w[0] - 40).abs() <= 1), "mkv, seed {seed}: {shown:?}");
        let output = dir.0.join(format!("out/{seed}.mp4"));
        shuffle_video(&input, 1.0, Some(&output), Some(seed)).unwrap();
        assert_eq!(decode_errors(&output, None), "", "seed {seed}");
        let drift = worst_drift(&input, &output);
        assert!(drift < 0.25, "seed {seed}: {drift} s");
        // Every picture is shown at its own moment, evenly spaced.
        let (_, tracks) = load(&output);
        let mut shown: Vec<i64> = tracks[0]
            .samples
            .iter()
            .zip(&tracks[0].dts)
            .map(|(s, &t)| t as i64 + s.cts as i32 as i64)
            .collect();
        shown.sort_unstable();
        let step = tracks[0].timescale as i64 / 25;
        assert!(shown.windows(2).all(|w| w[1] - w[0] == step), "seed {seed}: {shown:?}");
        assert_eq!(frame_count(&output), tracks[0].samples.len());
    }
}

#[test]
#[ignore = "needs FFmpeg"]
fn a_combined_mkv_can_be_played_from_anywhere() {
    let dir = work_folder("seek");
    ffmpeg(&format!("{PICTURE} -t 8 -c:v libx264 -g 25 -bf 2"), &dir.0.join("in/a.mkv"));
    ffmpeg(
        &format!("{PICTURE} -t 8 -c:v libx264 -g 25 -profile:v baseline -refs 1"),
        &dir.0.join("in/b.mkv"),
    );
    let done = shuffle_folder(&dir.0.join("in"), 3.0, FolderOutput::Folder(&dir.0.join("out")), Some(1), Convert::Never).unwrap();
    assert_eq!(done.path.extension().unwrap(), "mkv");
    assert_eq!(decode_errors(&done.path, None), "");
    for second in 1..15 {
        assert_eq!(decode_errors(&done.path, Some(second as f64 + 0.02)), "", "from {second} s");
    }
}

#[test]
#[ignore = "needs FFmpeg"]
fn cancelling_stops_ffmpeg_and_leaves_nothing_behind() {
    let dir = work_folder("cancel");
    ffmpeg(&format!("{PICTURE} -t 600 -c:v libx264 -preset ultrafast"), &dir.0.join("in/a.mp4"));
    let job = Arc::new(Job::default());
    let (input, out) = (dir.0.join("in"), dir.0.join("out"));
    let worker = {
        let (job, out) = (Arc::clone(&job), out.clone());
        std::thread::spawn(move || {
            set_job(job);
            shuffle_folder(&input, 1.0, FolderOutput::Folder(&out), Some(1), Convert::WhenNeeded)
                .err()
                .map_or(false, |error| error.downcast_ref::<Cancelled>().is_some())
        })
    };
    while !job.progress().starts_with("Converting video 1 of 1") {
        assert!(!worker.is_finished());
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1); // the temporary folder
    let asked = std::time::Instant::now();
    job.cancel();
    assert!(worker.join().unwrap());
    assert!(asked.elapsed() < Duration::from_secs(3));
    assert_eq!(fs::read_dir(&out).unwrap().count(), 0);
}

/// Clips with different encoder settings make one MP4 video track with one set
/// of codec settings in its header, so a player never restarts its decoder.
#[test]
#[ignore = "needs FFmpeg"]
fn mp4_clips_with_other_settings_play_as_one_video() {
    let dir = work_folder("onetrack");
    let codec = "-t 8 -c:v libx264 -g 25 -c:a aac";
    ffmpeg(&format!("{PICTURE} {NOISE} {codec} -bf 2"), &dir.0.join("in/a.mp4"));
    ffmpeg(
        &format!("{PICTURE} {NOISE} {codec} -profile:v baseline -refs 1"),
        &dir.0.join("in/b.mp4"),
    );
    let out = dir.0.join("out");
    let done = shuffle_folder(&dir.0.join("in"), 1.7, FolderOutput::Folder(&out), Some(1), Convert::Never).unwrap();
    assert_eq!(done.path.extension().unwrap(), "mp4");
    let (_, tracks) = load(&done.path);
    assert_eq!(split_stsd(&tracks[0].stsd).unwrap().len(), 1);
    assert_eq!(frame_count(&done.path), 400);
    assert_eq!(decode_errors(&done.path, None), "");
    for second in 1..15 {
        assert_eq!(decode_errors(&done.path, Some(second as f64 + 0.02)), "", "from {second} s");
    }
    // The sound runs through: every frame keeps its full length.
    let inside = &tracks[1].samples[..tracks[1].samples.len() - 1];
    assert!(inside.iter().all(|s| s.dur == 1024 || s.dur == 0), "a gap in the sound");
}

#[test]
#[ignore = "needs FFmpeg"]
fn converted_webm_videos_are_not_called_webm() {
    let dir = work_folder("webm");
    for name in ["a", "b"] {
        ffmpeg(
            &format!("{PICTURE} -t 3 -c:v libvpx-vp9 -deadline realtime -cpu-used 8 -g 25"),
            &dir.0.join(format!("in/{name}.webm")),
        );
    }
    let out = dir.0.join("out");
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&out), Some(1), Convert::WhenNeeded).unwrap();
    assert_eq!(probe(&done.path, "codec_name"), "h264");
    assert_eq!(done.path.extension().unwrap(), "mkv");
    // Left at their own size they are still WebM.
    let done = shuffle_folder(&dir.0.join("in"), 1.0, FolderOutput::Folder(&out), Some(1), Convert::Never).unwrap();
    assert_eq!(done.path.extension().unwrap(), "webm");
}

/// Two recordings with nothing in common: codec, size, frame rate, colour
/// range, sound. With smooth joins they become one even stream.
#[test]
#[ignore = "needs FFmpeg"]
fn smooth_joins_make_one_even_video_out_of_unlike_ones() {
    let dir = work_folder("smooth");
    ffmpeg(
        "-f lavfi -i testsrc2=s=1920x1080:r=60 -f lavfi -i sine=r=48000 -t 8 -vf scale=out_range=full,format=yuvj420p \
         -c:v libx264 -preset ultrafast -bf 0 -g 120 -c:a aac",
        &dir.0.join("in/a.mp4"),
    );
    ffmpeg(
        "-f lavfi -i testsrc2=s=512x512:r=30 -f lavfi -i sine=r=44100 -t 8 -c:v libx265 -preset ultrafast \
         -x265-params log-level=none -tag:v hvc1 -c:a aac -ac 1",
        &dir.0.join("in/b.mp4"),
    );
    let out = dir.0.join("out");
    let done = shuffle_folder(&dir.0.join("in"), 2.0, FolderOutput::Folder(&out), Some(1), Convert::Everything).unwrap();
    assert_eq!(done.path.extension().unwrap(), "mp4");
    assert_eq!(decode_errors(&done.path, None), "");
    assert_eq!(probe(&done.path, "width,height,color_range"), "1920,1080,tv");
    assert_eq!(frame_count(&done.path), 8 * 60 + 8 * 30);
    let (_, tracks) = load(&done.path);
    let mut shown: Vec<i64> = tracks[0]
        .samples
        .iter()
        .zip(&tracks[0].dts)
        .map(|(s, &t)| t as i64 + s.cts as i32 as i64)
        .collect();
    shown.sort_unstable();
    // No two pictures at once and no hole, whatever the frame rate.
    let ms = |ticks: i64| ticks * 1000 / tracks[0].timescale as i64;
    assert!(shown.windows(2).all(|w| (15..=51).contains(&ms(w[1] - w[0]))), "{shown:?}");
    assert_eq!(split_stsd(&tracks[0].stsd).unwrap().len(), 1);
    assert_eq!(split_stsd(&tracks[1].stsd).unwrap().len(), 1);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    assert_eq!(done.notes.len(), 1, "{:?}", done.notes);

    // A single video works the same way.
    let output = out.join("one.mp4");
    shuffle_video_smoothly(&dir.0.join("in/b.mp4"), 2.0, &output, Some(1)).unwrap();
    assert_eq!(decode_errors(&output, None), "");
    assert_eq!(probe(&output, "width,height"), "512,512");
    assert_eq!(frame_count(&output), 240);
}
