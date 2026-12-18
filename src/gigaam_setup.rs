//! Offline provisioning for the self-contained Mac bundle only. Leave existing
//! preferences, including an explicit opt-out from MLX, completely alone.
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use color_eyre::eyre::{Result, ensure, eyre};
use sha2::{Digest, Sha256};

use crate::app_settings::{AppSettings, HotkeyBinding, HotkeyModifiers, ModifierSide};
use crate::transcription::custom_models;
use crate::transcription::models::{self, TranscriptionModelId, TranscriptionSelection};

const GGUF: &str = "058bf20a7e3ad2184b25178aa4ec00fcaf6f7622d4563641521d0e98f6b7448b";
const PACKED: &str = "b37b8e21ee58f1747dd537c8e4dcf8f94571797eee091bae769e6fa2752c5b94";
const DELTA: &str = "e3486a8c69d903e780b02e2be8f28978c487c017d9c387050e9ab47ed1f29930";

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub(crate) fn prepare() -> Result<()> {
    if !crate::app_paths::is_gigaam_build() {
        return Ok(());
    }
    let settings = crate::app_settings::path()?;
    if settings.symlink_metadata().is_ok() || settings.try_exists()? {
        return Ok(());
    }
    let exe = std::env::current_exe()?;
    let resources = exe
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| eyre!("missing bundle directory"))?
        .join("Resources");
    let delta = resources.join("GigaAM.delta");
    if !delta.try_exists()? {
        return Ok(()); // A regular developer build.
    }
    let started = std::time::Instant::now();
    let weights = resources.join("GigaAM.q8");
    ensure!(
        models::sha256_hex(&weights, None)? == PACKED,
        "invalid GigaAM.q8"
    );
    let data = fs::read(delta)?;
    ensure!(digest(&data) == DELTA, "invalid GigaAM.delta");

    let directory = crate::app_paths::models_dir()?;
    crate::app_paths::create_private_dir(&directory)?;
    let detector = models::speech_detector_path()?;
    if !detector.try_exists()? {
        let vad = fs::read(resources.join(models::SPEECH_DETECTOR_ARTIFACT.filename.as_ref()))?;
        ensure!(
            digest(&vad) == models::SPEECH_DETECTOR_ARTIFACT.sha256,
            "invalid Silero model"
        );
        crate::durable::write_private(&detector, &vad)?;
    }
    let staging = directory.join(format!(".gigaam-{}", std::process::id()));
    fs::create_dir(&staging)?;
    let source = staging.join("GigaAM-Dev-Q8_0.gguf");
    let result = restore(&weights, &data, &source)
        .and_then(|()| custom_models::import(&source, Some("GigaAM-Dev"), &AtomicBool::new(false)));
    let _ = fs::remove_file(&source);
    let _ = fs::remove_dir(staging);
    let selection = TranscriptionSelection {
        model: TranscriptionModelId::Custom(result?),
        language: "ru".into(),
    };
    ensure!(
        custom_models::fallback_reason(&selection).is_none()
            && crate::desktop::onboarding::model_ready(&selection),
        "GigaAM import is not ready"
    );
    // Save last, through Hex's normal policy, onboarding and persistence path.
    if !settings.try_exists()? {
        let base = AppSettings::load_from(&settings)?;
        let mut candidate = base.clone();
        candidate.transcription = selection;
        candidate.labs.gigaam_mlx = true;
        candidate.dictation_hotkey = HotkeyBinding {
            modifiers: HotkeyModifiers {
                command: Some(ModifierSide::Right),
                ..Default::default()
            },
            key: None,
        };
        base.update(&candidate)?;
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis(),
            "installed bundled GigaAM-Dev"
        );
    }
    Ok(())
}

fn read_at(file: &mut File, offset: usize, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset as u64))?;
    let mut bytes = vec![0; len];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

// Invert pack_metal.py one matrix at a time. Preserve every byte, including
// FP16 scales. All dimensions and offsets come from the pinned delta above.
fn restore(weights: &Path, data: &[u8], destination: &Path) -> Result<()> {
    let mut packed = File::open(weights)?;
    let mut delta = Cursor::new(data);
    let mut out = File::create_new(destination)?;
    for _ in 0..133 {
        let mut fields = [0usize; 5];
        for field in &mut fields {
            let mut word = [0; 4];
            delta.read_exact(&mut word)?;
            *field = u32::from_le_bytes(word) as usize;
        }
        let [gap, rows, blocks, q_offset, s_offset] = fields;
        std::io::copy(&mut delta.by_ref().take(gap as u64), &mut out)?;
        let q = read_at(&mut packed, q_offset, rows * blocks * 32)?;
        let scales = read_at(&mut packed, s_offset, rows * blocks * 2)?;
        let mut original = vec![0; rows * blocks * 34];
        for (index, block) in original.chunks_exact_mut(34).enumerate() {
            let row = index / blocks;
            let k = index % blocks;
            let scale = (k * rows + row) * 2;
            block[..2].copy_from_slice(&scales[scale..scale + 2]);
            // Packed order: K block, row tile, lane, row pair, subtile, parity.
            let tile = (k * (rows / 8) + row / 8) * 256;
            let pair = (row % 8) / 2;
            for (i, byte) in block[2..].iter_mut().enumerate() {
                *byte = q[tile + (i % 8) * 32 + pair * 8 + (i / 8) * 2 + row % 2];
            }
        }
        out.write_all(&original)?;
    }
    std::io::copy(&mut delta, &mut out)?;
    drop(out);
    ensure!(
        models::sha256_hex(destination, None)? == GGUF,
        "invalid restored GigaAM GGUF"
    );
    Ok(())
}
