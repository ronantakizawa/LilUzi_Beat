# Lil Uzi Vert Type Beat

Melodic trap beat generator in the style of Lil Uzi Vert. C minor, 140 BPM, 64 bars (~1:50).

## Structure

- **Intro** (bars 0-7): 808 + crash only — sets up a harder drop
- **Hook A** (bars 8-23): Full arrangement with all 7 layers
- **Verse** (bars 24-39): Stripped — no brass, simpler hi-hats
- **Bridge** (bars 40-47): Pad + piano + bell, half-time drums
- **Hook B** (bars 48-63): Full arrangement

## Sound Layers

| Layer | Description | FAUST DSP |
|-------|-------------|-----------|
| Drums | Clap backbeat (2/4), hi-hats with bounce + triplet rolls, crash, rim | Sample-based |
| 808 | Punchy, short release, cut-itself pattern | Sample-based (pitch-shifted) |
| Pad | Sustained chords (Cm-Ab-Eb-Bb) | 5x detuned saw, slow attack |
| Pluck | Fast repetitive 1/8th note arpeggios (main melody) | Triangle + sine, fast decay |
| Brass | Stuttering stab topline (key "glow" element) | Bright saw, fast ADSR |
| Piano | Echo-style arp following chord tones | Triangle + sine, short envelope |
| Bell | Sparse tubular bell accents (4 per cycle) | FM synthesis |

## Chord Progression

i - VI - III - VII in C minor:
- Cm (C3, Eb3, G3) - Ab (Ab2, C3, Eb3) - Eb (Eb3, G3, Bb3) - Bb (Bb2, D3, F3)

## Kit

- **Drums**: rap2 kit (Kick Top, Clap Tab, Snare Space, HH Classic, OH Frida, Rim Blow)
- **808**: rap2 808 Storm
- **Crash**: Lex Luger TRAP Crash

## Usage

```bash
pip install -r requirements.txt
python compose_uzi.py    # generates MIDI files
python render_uzi.py     # renders to WAV/MP3
```

Samples must be placed at:
- `~/Documents/instruments/rap2/`
- `~/Documents/instruments/lex_luger_drum_kit/`

## Compare

Score your beat against a reference track using Essentia's MusicExtractor:

```bash
python compare_beats.py your_beat.wav reference.wav
```

## Mix

- Kick + 808 loudest
- Clap -2dB from kick
- All melodies -6dB
- LUFS normalized to -14
- Sidechain compression on all synth layers
- Room IR convolution on drums (150ms tight trap room)
