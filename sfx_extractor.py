import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from scipy.signal import butter, sosfiltfilt


@dataclass
class MixConfig:
    """Parameters that control how stems and DSP filters are combined."""
    other_gain: float = 1.0
    vocals_bleed: float = 0.0        # Negative suppresses residual vocal phase; positive restores
    drums_bleed: float = 0.0         # >0 recovers punchy SFX impacts/footsteps caught in drums
    music_bleed: float = 0.0         # Controls bass/guitar/piano bleed
    harmonic_suppression: float = 0.35  # 0.0 = off, 1.0 = aggressively strip sustained musical tones
    highpass_hz: float = 40.0        # Cuts low-end rumble/bass bleed
    lowpass_hz: float = 18000.0      # Cuts high-frequency hiss
    gate_threshold_db: float = -55.0 # Quiets faint background bleed


class SFXExtractorAI:
    def __init__(self, model_name: str = "htdemucs_6s", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading separation model '{model_name}' on {self.device}...")
        self.model = get_model(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.sample_rate = self.model.samplerate
        self.stems: dict[str, np.ndarray] = {}
        self.history: list[dict] = []

    def load_and_separate(self, audio_path: str) -> dict[str, np.ndarray]:
        """Loads an audio file and separates it into stems once."""
        data, sr = sf.read(audio_path, always_2d=True)
        audio = data.T.astype(np.float32)  # (channels, samples)

        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        elif audio.shape[0] > 2:
            audio = audio[:2]

        if sr != self.sample_rate:
            audio = np.stack(
                [librosa.resample(ch, orig_sr=sr, target_sr=self.sample_rate) for ch in audio]
            )

        wav_tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        ref = wav_tensor.mean(dim=(1, 2), keepdim=True)
        std = wav_tensor.std(dim=(1, 2), keepdim=True) + 1e-8
        norm_wav = (wav_tensor - ref) / std

        print("Separating vocals, music, and SFX stems...")
        with torch.no_grad():
            sources = apply_model(self.model, norm_wav, device=self.device, split=True, overlap=0.25)

        sources = (sources * std + ref).squeeze(0).cpu().numpy()
        self.stems = {name: sources[i] for i, name in enumerate(self.model.sources)}
        return self.stems

    def render_sfx(self, cfg: MixConfig) -> np.ndarray:
        """Applies current MixConfig to cached stems to produce the SFX track."""
        if not self.stems:
            raise RuntimeError("No stems loaded. Call load_and_separate() first.")

        mix = cfg.other_gain * self.stems["other"].copy()

        if "drums" in self.stems and cfg.drums_bleed != 0.0:
            mix += cfg.drums_bleed * self.stems["drums"]

        if "vocals" in self.stems and cfg.vocals_bleed != 0.0:
            mix += cfg.vocals_bleed * self.stems["vocals"]

        for music_stem in ("bass", "guitar", "piano"):
            if music_stem in self.stems and cfg.music_bleed != 0.0:
                mix += cfg.music_bleed * self.stems[music_stem]

        # Harmonic-Percussive Source Separation (HPSS) to suppress sustained musical notes
        if cfg.harmonic_suppression > 0.0:
            processed_channels = []
            for ch in mix:
                harmonic, percussive = librosa.effects.hpss(ch, margin=2.0)
                kept_harmonic = harmonic * max(0.0, 1.0 - cfg.harmonic_suppression)
                processed_channels.append(percussive + kept_harmonic)
            mix = np.stack(processed_channels)

        # Zero-phase EQ filtering
        nyquist = self.sample_rate / 2.0
        if cfg.highpass_hz > 20.0:
            sos = butter(4, min(cfg.highpass_hz / nyquist, 0.99), btype="highpass", output="sos")
            mix = sosfiltfilt(sos, mix, axis=1)
        if cfg.lowpass_hz < nyquist - 500:
            sos = butter(4, min(cfg.lowpass_hz / nyquist, 0.99), btype="lowpass", output="sos")
            mix = sosfiltfilt(sos, mix, axis=1)

        # Soft noise gate to clean faint residual bleed
        if cfg.gate_threshold_db > -80.0:
            thresh = 10 ** (cfg.gate_threshold_db / 20.0)
            env = np.sqrt(np.mean(mix ** 2, axis=0, keepdims=True))
            gain = np.clip(env / (thresh + 1e-8), 0.0, 1.0)
            mix = mix * gain

        peak = np.max(np.abs(mix))
        if peak > 0.99:
            mix = mix * (0.99 / peak)

        return mix.astype(np.float32)

    def apply_feedback(self, feedback: str, cfg: MixConfig) -> tuple[MixConfig, str]:
        """Updates MixConfig from user feedback using Gemini API (if configured) or local rules."""
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                return self._interpret_with_gemini(feedback, cfg, api_key)
            except Exception as e:
                print(f"[Fallback to local parser: {e}]")

        return self._interpret_locally(feedback, cfg)

    def _interpret_with_gemini(
        self, feedback: str, cfg: MixConfig, api_key: str
    ) -> tuple[MixConfig, str]:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = f"""You are an audio engineering AI tuning an SFX extraction pipeline.
Current config JSON: {json.dumps(asdict(cfg))}
User feedback on the latest output: "{feedback}"

Adjust the numeric fields conservatively to fix the user's issue:
- other_gain (0.5 to 1.5)
- vocals_bleed (-0.3 to 0.3; negative cancels vocal bleed)
- drums_bleed (0.0 to 0.6; increase to restore lost impacts, footsteps, or hits)
- music_bleed (-0.2 to 0.2)
- harmonic_suppression (0.0 to 0.95; increase to strip lingering synths/strings/melody)
- highpass_hz (20.0 to 500.0; increase to remove bass/rumble)
- lowpass_hz (3000.0 to 20000.0; decrease to remove hiss/cymbals)
- gate_threshold_db (-80.0 to -25.0; raise closer to -30 to silence quiet background bleed)

Return ONLY valid JSON with keys: "config" (matching the exact fields) and "explanation" (1 short sentence)."""

        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        raw = resp.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        new_cfg = MixConfig(**parsed["config"])
        return new_cfg, parsed.get("explanation", "Updated mix parameters.")

    def _interpret_locally(self, feedback: str, cfg: MixConfig) -> tuple[MixConfig, str]:
        text = feedback.lower()
        new_cfg = MixConfig(**asdict(cfg))
        notes = []

        if any(w in text for w in ("vocal", "voice", "sing", "speech", "talk")):
            new_cfg.vocals_bleed = max(-0.25, new_cfg.vocals_bleed - 0.1)
            new_cfg.gate_threshold_db = min(-30.0, new_cfg.gate_threshold_db + 6.0)
            notes.append("suppressed vocal bleed and raised noise gate")

        if any(w in text for w in ("music", "synth", "guitar", "piano", "melody", "song")):
            new_cfg.harmonic_suppression = min(0.95, new_cfg.harmonic_suppression + 0.2)
            new_cfg.highpass_hz = min(300.0, new_cfg.highpass_hz + 40.0)
            notes.append("increased harmonic music suppression")

        if any(w in text for w in ("impact", "hit", "footstep", "punch", "explosion", "quiet", "lost", "sfx")):
            new_cfg.drums_bleed = min(0.5, new_cfg.drums_bleed + 0.15)
            new_cfg.other_gain = min(1.4, new_cfg.other_gain + 0.1)
            notes.append("recovered transient impacts from drums stem and boosted SFX gain")

        if any(w in text for w in ("bass", "rumble", "muddy", "low")):
            new_cfg.highpass_hz = min(400.0, new_cfg.highpass_hz + 60.0)
            notes.append(f"raised high-pass filter to {new_cfg.highpass_hz:.0f} Hz")

        if any(w in text for w in ("hiss", "harsh", "tinny", "bright", "high")):
            new_cfg.lowpass_hz = max(4000.0, new_cfg.lowpass_hz - 3000.0)
            notes.append(f"lowered low-pass filter to {new_cfg.lowpass_hz:.0f} Hz")

        if any(w in text for w in ("noise", "background", "bleed", "clean")):
            new_cfg.gate_threshold_db = min(-28.0, new_cfg.gate_threshold_db + 8.0)
            notes.append(f"tightened noise gate to {new_cfg.gate_threshold_db:.0f} dB")

        if not notes:
            new_cfg.harmonic_suppression = min(0.9, new_cfg.harmonic_suppression + 0.1)
            notes.append("slightly increased harmonic suppression")

        return new_cfg, "Applied adjustments: " + "; ".join(notes) + "."


def main():
    if len(sys.argv) < 2:
        print("Usage: python sfx_extractor.py <input_audio_file> [output_dir]")
        sys.exit(1)

    input_path = sys.argv[1]
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    ai = SFXExtractorAI()
    ai.load_and_separate(input_path)

    cfg = MixConfig()
    version = 1

    while True:
        out_file = out_dir / f"{Path(input_path).stem}_sfx_v{version}.wav"
        rendered = ai.render_sfx(cfg)
        sf.write(out_file, rendered.T, ai.sample_rate)
        print(f"\nSaved v{version} -> {out_file}")

        feedback = input(
            "Listen to the file and enter feedback to improve it (or 'done' to finish): "
        ).strip()
        if not feedback or feedback.lower() in {"done", "exit", "quit", "q"}:
            break

        cfg, explanation = ai.apply_feedback(feedback, cfg)
        ai.history.append({"version": version, "feedback": feedback, "applied": explanation, "config": asdict(cfg)})
        (out_dir / "feedback_history.json").write_text(json.dumps(ai.history, indent=2))
        print(f"AI: {explanation}")
        version += 1


if __name__ == "__main__":
    main()
