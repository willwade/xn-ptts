//! Attention-tap research harness: synthesizes a sentence and dumps the
//! decode-step attention rows of one transformer layer.
//!
//! ```text
//! PTTS_TAP_LAYER=0 cargo run --release -p ptts --example tap --features hf \
//!     -- ~/.cache/rust-tts-wrapper/phonon-31m-en "the quick brown fox jumps over the lazy dog"
//! ```
//!
//! Writes `/tmp/opencode/tap-rows.bin` (u32 count; per row u32 len + f32
//! data) plus a `/tmp/opencode/tap-meta.txt` line with the row lengths,
//! the tokenized text ids and the PCM sample count. Rows are
//! [num_heads * kv_len] each, one per decode step of the tapped layer.

use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::{Lang, Normalize};
use ptts::synth::{DeviceKind, Quant};
use ptts::tok::Tok;
use ptts::transformer::TAP_ROWS;
use ptts::Tokenizer;

fn main() -> ptts::Result<()> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "phonon-31m-en".into());
    let text = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "the quick brown fox jumps over the lazy dog".into());

    let checkpoint =
        Checkpoint::resolve(&dir, ResolveOptions { quant: Quant::Q80, weights: None })?;
    let mut synth = checkpoint
        .builder(Normalize::for_lang(Lang::En))
        .device(DeviceKind::Cpu)
        .build()?;
    checkpoint.register_voices(&mut synth);

    let tok = Tok::open(&std::path::Path::new(&dir).join("tokenizer.json"))?;
    let ids = tok.encode(&text)?;
    // Per-token strings for the layout dump.
    let hf = tokenizers::Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json"))
        .map_err(xn::Error::wrap)?;
    let token_strs: Vec<String> = ids
        .iter()
        .map(|id| hf.decode(&[*id], false).unwrap_or_default())
        .collect();

    TAP_ROWS.lock().map(|mut r| r.clear()).ok();
    let pcm = synth.say(&text)?;
    let rows = TAP_ROWS
        .lock()
        .map(|r| r.clone())
        .map_err(|_| xn::Error::msg("tap lock"))?;

    let lens: Vec<usize> = rows.iter().map(Vec::len).collect();
    let meta = format!(
        "text_tokens={} ids={:?}\ntext_token_strs={:?}\npcm_samples={} rows={} row_lens={:?}\n",
        ids.len(),
        ids,
        token_strs,
        pcm.len(),
        rows.len(),
        lens
    );
    std::fs::write("/tmp/opencode/tap-meta.txt", &meta)?;
    println!("{meta}");

    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(rows.len()).unwrap().to_le_bytes());
    for r in &rows {
        out.extend_from_slice(&u32::try_from(r.len()).unwrap().to_le_bytes());
        for v in r {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write("/tmp/opencode/tap-rows.bin", out)?;
    // The synthesized audio, as a 24 kHz PCM16 WAV (for cross-checking
    // the tap timings against a forced aligner on the SAME audio).
    let rate = u32::try_from(synth.sample_rate()).unwrap();
    let pcm16: Vec<i16> = pcm
        .iter()
        .map(|v| (v.clamp(-1.0, 1.0) * 32_767.0) as i16)
        .collect();
    let mut wav = Vec::with_capacity(44 + pcm16.len() * 2);
    let data_len = u32::try_from(pcm16.len() * 2).unwrap();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in &pcm16 {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write("/tmp/opencode/tap-audio.wav", wav)?;
    println!("wrote /tmp/opencode/tap-rows.bin + tap-audio.wav");
    Ok(())
}
