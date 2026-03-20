"""
Lil Uzi Vert Type Beat — Render Script
C minor | 140 BPM | 64 bars

Kit: rap2 + Lex Luger crash

MIDI track indices in LilUzi_FULL.mid:
  0: tempo/metadata  1: drums  2: 808 bass
  3: pad             4: pluck  5: brass
  6: piano           7: bell
"""

import os
import sys
import subprocess
import json
import numpy as np
from collections import defaultdict
from math import gcd
from scipy import signal
from scipy.signal import fftconvolve
from scipy.io import wavfile
import soundfile as sf
from pydub import AudioSegment
import mido
import pedalboard as pb
import dawdreamer as daw
import pyroomacoustics as pra
import glob as _glob
import pyloudnorm as pyln


OUTPUT   = '/Users/ronantakizawa/Documents/LilUzi_Beat'
FULL_MID = os.path.join(OUTPUT, 'LilUzi_FULL.mid')
FIXED_MID= os.path.join(OUTPUT, 'LilUzi_FIXED.mid')

_existing = _glob.glob(os.path.join(OUTPUT, 'LilUzi_v*.mp3'))
_version  = max([int(os.path.basename(p).split('_v')[1].split('.')[0])
                 for p in _existing], default=0) + 1
_vstr    = f'v{_version}'
OUT_WAV  = os.path.join(OUTPUT, f'LilUzi_{_vstr}.wav')
OUT_MP3  = os.path.join(OUTPUT, f'LilUzi_{_vstr}.mp3')
print(f'Output: {OUT_MP3}')

SR    = 44100
BPM   = 140
BEAT  = 60.0 / BPM
BAR   = BEAT * 4
NBARS = 64
SONG  = NBARS * BAR
NSAMP = int((SONG + 4.0) * SR)

INTRO_S,  INTRO_E  =  0,  8
HOOKA_S,  HOOKA_E  =  8, 24
VERSE_S,  VERSE_E  = 24, 40
BRIDGE_S, BRIDGE_E = 40, 48
HOOKB_S,  HOOKB_E  = 48, 64

rng = np.random.RandomState(42)


# --- Helpers ---------------------------------------------------------------

def load_sample(path):
    data, orig_sr = sf.read(path, dtype='float32', always_2d=True)
    mono = data.mean(axis=1)
    if orig_sr != SR:
        g    = gcd(SR, orig_sr)
        mono = signal.resample_poly(mono, SR // g, orig_sr // g)
    return mono.astype(np.float32)


def place(buf_L, buf_R, snd, start_s, gain_L=1.0, gain_R=1.0):
    e = min(start_s + len(snd), NSAMP)
    if e <= start_s:
        return
    chunk = snd[:e - start_s]
    buf_L[start_s:e] += chunk * gain_L
    buf_R[start_s:e] += chunk * gain_R


def apply_pb(arr2ch, board):
    out = board(arr2ch.T.astype(np.float32), SR)
    return out.T.astype(np.float32)


def midi_to_hz(n):
    return 440.0 * (2 ** ((n - 69) / 12.0))


def parse_track(mid_path, track_idx):
    mid       = mido.MidiFile(mid_path)
    tpb       = mid.ticks_per_beat
    tempo_val = 500000
    for msg in mid.tracks[0]:
        if msg.type == 'set_tempo':
            tempo_val = msg.tempo
            break
    active, result = {}, []
    ticks = 0
    for msg in mid.tracks[track_idx]:
        ticks += msg.time
        t = mido.tick2second(ticks, tpb, tempo_val)
        if msg.type == 'note_on' and msg.velocity > 0:
            active[msg.note] = (t, msg.velocity)
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            if msg.note in active:
                s, v = active.pop(msg.note)
                if t - s > 0:
                    result.append((s, msg.note, v, t - s))
    return result


def make_automation(notes, release_gap=0.015):
    gap      = int(release_gap * SR)
    freq_arr = np.zeros(NSAMP, dtype=np.float32)
    gate_arr = np.zeros(NSAMP, dtype=np.float32)
    gain_arr = np.ones(NSAMP,  dtype=np.float32)
    for start_sec, note_num, vel, dur_sec in notes:
        s = int(start_sec * SR)
        e = min(int((start_sec + dur_sec) * SR), NSAMP)
        hz = midi_to_hz(note_num)
        freq_arr[max(0, s - gap):e] = hz
        gate_arr[s:e] = 1.0
        gain_arr[s:e] = vel / 127.0
    last = midi_to_hz(60)
    for i in range(NSAMP):
        if freq_arr[i] > 0:
            last = freq_arr[i]
        else:
            freq_arr[i] = last
    return freq_arr, gate_arr, gain_arr


def humanize_notes(notes, timing_ms=8, vel_range=5):
    result = []
    jitter_samp = timing_ms / 1000.0
    for start, note_num, vel, dur in notes:
        t_jitter = rng.uniform(-jitter_samp, jitter_samp)
        v_jitter = rng.randint(-vel_range, vel_range + 1)
        result.append((max(0, start + t_jitter), note_num,
                        int(np.clip(vel + v_jitter, 1, 127)), dur))
    return result


def faust_render(dsp_string, freq_arr, gate_arr, gain_arr, vol=1.0):
    engine = daw.RenderEngine(SR, 512)
    synth  = engine.make_faust_processor('s')
    synth.set_dsp_string(dsp_string)
    if not synth.compile():
        raise RuntimeError('FAUST compile failed')
    synth.set_automation('/dawdreamer/freq', freq_arr)
    synth.set_automation('/dawdreamer/gate', gate_arr)
    synth.set_automation('/dawdreamer/gain', gain_arr)
    engine.load_graph([(synth, [])])
    engine.render(NSAMP / SR)
    audio = synth.get_audio()
    return (audio.T * vol).astype(np.float32)


def separate_voices(notes):
    groups = defaultdict(list)
    for n in notes:
        key = round(n[0] * 20) / 20
        groups[key].append(n)
    voices = [[], [], [], []]
    for key in sorted(groups):
        ch = sorted(groups[key], key=lambda x: x[1])
        for i, n in enumerate(ch[:4]):
            voices[i].append(n)
    return voices


def bar_to_s(bar, beat=0.0):
    return (bar + beat / 4.0) * BAR


def pan_stereo(buf, position):
    angle = (position + 1) * np.pi / 4
    result = buf.copy()
    result[:, 0] *= np.cos(angle)
    result[:, 1] *= np.sin(angle)
    return result


def stereo_widen(buf, delay_ms=12):
    d = int(delay_ms / 1000.0 * SR)
    if d <= 0 or d >= len(buf):
        return buf.copy()
    result = buf.copy()
    result[d:, 1] = buf[:-d, 1]
    result[:d, 1] *= 0.3
    return result


# --- FAUST DSP -------------------------------------------------------------

# PAD: 5x detuned saw, slow attack, long release — warm bed
PAD_DSP = """
import("stdfaust.lib");
freq = hslider("freq[unit:Hz]", 440, 0.001, 20000, 0.001);
gain = hslider("gain", 1, 0, 1, 0.01);
gate = button("gate");
osc  = (os.sawtooth(freq)
      + os.sawtooth(freq * 1.009)
      + os.sawtooth(freq * 0.991)
      + os.sawtooth(freq * 1.018)
      + os.sawtooth(freq * 0.982)) * 0.2;
env  = en.adsr(0.50, 0.60, 0.68, 3.0, gate);
lfo  = os.osc(0.03) * 0.5 + 0.5;
cutoff = 200.0 + lfo * 600.0;
process = osc * env * gain * 0.40 : fi.lowpass(2, cutoff) <: _, _;
"""

# PLUCK TIMBRE RULE: triangle+sine, VERY fast decay for short plucked tone.
# vel 38-50, never louder than drums. Do NOT increase sustain above 0.08.
PLUCK_DSP = """
import("stdfaust.lib");
freq = hslider("freq[unit:Hz]", 440, 0.001, 20000, 0.001);
gain = hslider("gain", 1, 0, 1, 0.01);
gate = button("gate");
osc  = os.triangle(freq) * 0.55 + os.osc(freq * 2.0) * 0.25 + os.osc(freq * 3.0) * 0.10;
env  = en.adsr(0.002, 0.08, 0.05, 0.10, gate);
process = osc * env * gain * 0.50 : fi.lowpass(2, 6000) <: _, _;
"""

# BRASS TIMBRE RULE: bright saw stab, fast ADSR for stuttering effect.
# vel 40-48, never louder than drums. Do NOT increase mix coeff above 0.30.
BRASS_DSP = """
import("stdfaust.lib");
freq = hslider("freq[unit:Hz]", 440, 0.001, 20000, 0.001);
gain = hslider("gain", 1, 0, 1, 0.01);
gate = button("gate");
osc  = (os.sawtooth(freq) + os.sawtooth(freq * 1.005) + os.square(freq * 0.998)) * 0.33;
env  = en.adsr(0.001, 0.06, 0.30, 0.08, gate);
process = osc * env * gain * 0.55 : fi.lowpass(2, 5000) <: _, _;
"""

# PIANO TIMBRE RULE: bright attack, fast decay — NOT a pad sound.
# Triangle + sine with short envelope for plucked/bell-like piano tone.
PIANO_DSP = """
import("stdfaust.lib");
freq = hslider("freq[unit:Hz]", 440, 0.001, 20000, 0.001);
gain = hslider("gain", 1, 0, 1, 0.01);
gate = button("gate");
osc  = os.triangle(freq) * 0.6 + os.osc(freq * 2.0) * 0.15 + os.osc(freq * 3.0) * 0.05;
env  = en.adsr(0.005, 0.35, 0.15, 0.8, gate);
process = osc * env * gain * 0.50 : fi.lowpass(2, 4000) <: _, _;
"""

# BELL TIMBRE RULE: FM bell, vel 36-44, cap gain at 0.28 in mix.
# Do NOT raise mix coefficient above 0.28.
BELL_DSP = """
import("stdfaust.lib");
freq = hslider("freq[unit:Hz]", 440, 0.001, 20000, 0.001);
gain = hslider("gain", 1, 0, 1, 0.01);
gate = button("gate");
mod  = os.osc(freq * 2.01) * freq * 0.3;
osc  = os.osc(freq + mod) + os.osc(freq * 0.5) * 0.3;
env  = en.adsr(0.002, 0.30, 0.12, 1.0, gate);
process = osc * env * gain * 0.45 : fi.lowpass(2, 2500) <: _, _;
"""


# ===========================================================================
# STEP 0 — Fix MIDI
# ===========================================================================
print('\nStep 0: Fixing MIDI ...')
mid = mido.MidiFile(FULL_MID)
new_t0     = mido.MidiTrack()
seen_tempo = False
for msg in mid.tracks[0]:
    if msg.type == 'set_tempo':
        if not seen_tempo:
            new_t0.append(mido.MetaMessage('set_tempo', tempo=msg.tempo, time=0))
            seen_tempo = True
    else:
        new_t0.append(msg)
mid.tracks[0] = new_t0
mid.save(FIXED_MID)
print(f'  FIXED_MID  ({len(mid.tracks)} tracks)')


# ===========================================================================
# STEP 1 — Load samples (rap2 + Lex Luger crash)
# ===========================================================================
print('\nStep 1: Loading rap2 + Lex Luger samples ...')
RAP2 = '/Users/ronantakizawa/Documents/instruments/rap2'
LEX  = '/Users/ronantakizawa/Documents/instruments/lex_luger_drum_kit/lex_luger_drum_kit'

KICK     = load_sample(f'{RAP2}/Kicks/(Kick) - Top.wav')
CLAP     = load_sample(f'{RAP2}/Claps/(Clap) - Tab.wav')
SNARE    = load_sample(f'{RAP2}/Snares/(Snare) - Space.wav')
HH_CL   = load_sample(f'{RAP2}/HiHats/(HH) - Classic.wav')
HH_OP   = load_sample(f'{RAP2}/Open Hats/(OH) - Frida.wav')
BASS_808 = load_sample(f'{RAP2}/808s/(808) - Storm.wav')
RIM      = load_sample(f'{RAP2}/Percs_Rims/(Rim) - Blow.wav')
CRASH    = load_sample(f'{LEX}/LEX TRAP Crash(1).wav')

print(f'  Kick={len(KICK)/SR:.2f}s  Clap={len(CLAP)/SR:.2f}s  808={len(BASS_808)/SR:.2f}s')
print(f'  Snare={len(SNARE)/SR:.2f}s  HH_CL={len(HH_CL)/SR:.2f}s  Crash={len(CRASH)/SR:.2f}s')
print(f'  Rim={len(RIM)/SR:.2f}s  OH={len(HH_OP)/SR:.2f}s')


# ===========================================================================
# STEP 2 — Drums
# ===========================================================================
print('\nStep 2: Building drum track ...')

room = pra.ShoeBox([3.0, 2.5, 2.4], fs=SR,
                   materials=pra.Material(0.50), max_order=2)
room.add_source([1.5, 1.2, 1.2])
room.add_microphone(np.array([[1.8, 1.6, 1.4]]).T)
room.compute_rir()
room_ir = np.array(room.rir[0][0], dtype=np.float32)
room_ir = room_ir[:int(SR * 0.15)]   # tight trap room (150ms)
room_ir /= (np.abs(room_ir).max() + 1e-9)
print(f'  Room IR: {len(room_ir)/SR*1000:.0f} ms')

kick_L   = np.zeros(NSAMP, dtype=np.float32)
kick_R   = np.zeros(NSAMP, dtype=np.float32)
nk_L     = np.zeros(NSAMP, dtype=np.float32)
nk_R     = np.zeros(NSAMP, dtype=np.float32)
kick_env = np.zeros(NSAMP, dtype=np.float32)

drum_events = parse_track(FIXED_MID, 1)

# Intro section boundary in seconds
intro_end_s = bar_to_s(INTRO_E)

MAX_JITTER  = int(0.006 * SR)
pan_toggle  = False

for sec, note_num, vel, _ in drum_events:
    bs = int(sec * SR)
    if bs >= NSAMP:
        continue
    g = vel / 127.0

    # Intro: only crash (note 49), skip all other drums
    if sec < intro_end_s and note_num != 49:
        continue

    if note_num == 36:   # Kick
        snd   = KICK * g * 1.05
        chunk = snd[:min(len(snd), NSAMP - bs)]
        e     = bs + len(chunk)
        kick_env[bs:e] += np.abs(chunk)
        kick_L[bs:e]   += chunk * 0.96
        kick_R[bs:e]   += chunk * 0.96

    elif note_num == 38:   # Snare accent
        jitter = rng.randint(-MAX_JITTER, MAX_JITTER + 1)
        s      = int(np.clip(bs + jitter, 0, NSAMP - 1))
        snd    = SNARE * g * rng.uniform(0.93, 1.07)
        e      = min(s + len(snd), NSAMP)
        nk_L[s:e] += snd[:e - s] * 0.65
        nk_R[s:e] += snd[:e - s] * 0.65

    elif note_num == 39:   # Clap (main backbeat)
        jitter = rng.randint(-MAX_JITTER, MAX_JITTER + 1)
        s      = int(np.clip(bs + jitter, 0, NSAMP - 1))
        snd    = CLAP * g * rng.uniform(0.90, 1.05)
        e      = min(s + len(snd), NSAMP)
        nk_L[s:e] += snd[:e - s] * 0.80   # clap -2dB from kick
        nk_R[s:e] += snd[:e - s] * 0.80

    elif note_num == 42:   # Closed HH
        pan_toggle = not pan_toggle
        jitter = rng.randint(-MAX_JITTER, MAX_JITTER + 1)
        s      = int(np.clip(bs + jitter, 0, NSAMP - 1))
        v      = g * rng.uniform(0.68, 1.00)
        snd    = HH_CL * v * 0.48
        pr     = 0.62 if pan_toggle else 0.38
        e      = min(s + len(snd), NSAMP)
        ch     = snd[:e - s]
        nk_L[s:e] += ch * (1 - pr) * 2
        nk_R[s:e] += ch * pr * 2

    elif note_num == 46:   # Open HH
        jitter = rng.randint(-MAX_JITTER // 2, MAX_JITTER // 2 + 1)
        s      = int(np.clip(bs + jitter, 0, NSAMP - 1))
        snd    = HH_OP * g * rng.uniform(0.65, 0.90)
        place(nk_L, nk_R, snd, s, 0.48, 0.52)

    elif note_num == 49:   # Crash
        snd = CRASH * g * 0.58
        place(nk_L, nk_R, snd, bs, 0.44, 0.56)

    elif note_num == 37:   # Rim
        jitter = rng.randint(-MAX_JITTER, MAX_JITTER + 1)
        s      = int(np.clip(bs + jitter, 0, NSAMP - 1))
        snd    = RIM * g * rng.uniform(0.85, 1.00)
        e      = min(s + len(snd), NSAMP)
        nk_L[s:e] += snd[:e - s] * 0.45
        nk_R[s:e] += snd[:e - s] * 0.45

# Combine kick + non-kick, apply room IR
drum_L = kick_L + nk_L
drum_R = kick_R + nk_R

dl_room = fftconvolve(drum_L, room_ir, mode='full')[:NSAMP]
dr_room = fftconvolve(drum_R, room_ir, mode='full')[:NSAMP]
drum_L  = drum_L * 0.92 + dl_room * 0.06   # 6% wet — dry for trap
drum_R  = drum_R * 0.92 + dr_room * 0.06

drum_stereo = np.stack([drum_L, drum_R], axis=1)
drum_board  = pb.Pedalboard([
    pb.Compressor(threshold_db=-10, ratio=4.0, attack_ms=2, release_ms=80),
    pb.Gain(gain_db=2.5),
    pb.Limiter(threshold_db=-0.8),
])
drum_stereo = apply_pb(drum_stereo, drum_board)
print(f'  {len(drum_events)} drum events')


# ===========================================================================
# STEP 3 — Sidechain
# ===========================================================================
print('\nStep 3: Sidechain ...')
smooth  = int(SR * 0.010)
sc_env  = np.convolve(kick_env, np.ones(smooth) / smooth, mode='same')
sc_env /= sc_env.max() + 1e-9
sc_gain = np.clip(1.0 - sc_env * 0.55, 0.45, 1.0)
print('  Sidechain ready')


# ===========================================================================
# STEP 4 — 808 Bass (pitch-shifted to chord roots)
# ===========================================================================
print('\nStep 4: Building 808 bass ...')

# Detect 808 root pitch via FFT
_fft_808  = np.abs(np.fft.rfft(BASS_808 * np.hanning(len(BASS_808))))
_freq_808 = np.fft.rfftfreq(len(BASS_808), 1 / SR)
_mask_808 = (_freq_808 > 20) & (_freq_808 < 500)
_peak_808 = _freq_808[_mask_808][np.argmax(_fft_808[_mask_808])]
BASS_ROOT_MIDI = int(round(12 * np.log2(_peak_808 / 440) + 69))
print(f'  808 root detected: MIDI {BASS_ROOT_MIDI}  ({_peak_808:.1f} Hz)')

# Chord roots: C2=36, Ab1=32, Eb2=39, Bb1=34
BASS_TARGETS = {36: 'C2', 32: 'Ab1', 39: 'Eb2', 34: 'Bb1'}

pitched_808 = {}
for target_midi in BASS_TARGETS:
    st = target_midi - BASS_ROOT_MIDI
    if st == 0:
        pitched_808[target_midi] = BASS_808.copy()
    else:
        board_p = pb.Pedalboard([pb.PitchShift(semitones=st)])
        pitched_808[target_midi] = board_p(BASS_808[np.newaxis, :], SR)[0].astype(np.float32)
    print(f'  808 -> {BASS_TARGETS[target_midi]} ({st:+d}st): {len(pitched_808[target_midi])/SR:.2f}s')

bass_notes = parse_track(FIXED_MID, 2)
bass_L = np.zeros(NSAMP, dtype=np.float32)
bass_R = np.zeros(NSAMP, dtype=np.float32)

def closest_808_target(midi_note):
    return min(BASS_TARGETS.keys(), key=lambda t: abs(t - midi_note))

for sec, midi_note, vel, dur_sec in bass_notes:
    s = int(sec * SR)
    if s >= NSAMP:
        continue
    target = closest_808_target(midi_note)
    snd    = pitched_808[target]
    g      = (vel / 127.0) * rng.uniform(0.92, 1.08)
    # Punchy: trim to duration (cut-itself behavior)
    trim   = min(int(dur_sec * SR), len(snd))
    chunk  = snd[:trim].copy() * g
    # Quick fade-out for clean cut
    fade_n = max(1, int(SR * 0.015))
    if trim > fade_n:
        chunk[-fade_n:] *= np.linspace(1, 0, fade_n)
    e = min(s + len(chunk), NSAMP)
    bass_L[s:e] += chunk[:e - s] * 0.75
    bass_R[s:e] += chunk[:e - s] * 0.75

bass_buf = np.stack([bass_L, bass_R], axis=1)
bass_buf[:, 0] *= (sc_gain * 0.70 + 0.30)
bass_buf[:, 1] *= (sc_gain * 0.70 + 0.30)

bass_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=30),
    pb.LowpassFilter(cutoff_frequency_hz=1200),
    pb.Distortion(drive_db=2.5),
    pb.Compressor(threshold_db=-10, ratio=3.5, attack_ms=4, release_ms=130),
    pb.Gain(gain_db=1.5),
    pb.Limiter(threshold_db=-2.0),
])
bass_buf = apply_pb(bass_buf, bass_board)
print(f'  808 bass  events={len(bass_notes)}  max={np.abs(bass_buf).max():.3f}')


# ===========================================================================
# STEP 5 — PAD (FAUST synth)
# ===========================================================================
print('\nStep 5: Synthesizing PAD ...')
pad_notes = parse_track(FIXED_MID, 3)
voices    = separate_voices(pad_notes)
pad_buf   = np.zeros((NSAMP, 2), dtype=np.float32)
for vi, voice in enumerate(voices):
    if not voice:
        continue
    freq_a, gate_a, gain_a = make_automation(voice)
    audio = faust_render(PAD_DSP, freq_a, gate_a, gain_a, vol=0.70)
    pad_buf += audio[:NSAMP]
    print(f'  Voice {vi+1}: {len(voice)} notes')

pad_buf[:, 0] *= (sc_gain * 0.20 + 0.80)
pad_buf[:, 1] *= (sc_gain * 0.20 + 0.80)
pad_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=150),
    pb.LowpassFilter(cutoff_frequency_hz=8000),
    pb.Reverb(room_size=0.85, damping=0.40, wet_level=0.42, dry_level=0.80, width=0.98),
    pb.Compressor(threshold_db=-18, ratio=2.5, attack_ms=40, release_ms=500),
    pb.Gain(gain_db=0.5),
])
pad_buf = apply_pb(pad_buf, pad_board)
print(f'  Pad  max={np.abs(pad_buf).max():.3f}')


# ===========================================================================
# STEP 6 — PLUCK (FAUST synth — fast repetitive melody)
# ===========================================================================
print('\nStep 6: Synthesizing Pluck ...')
pluck_notes = parse_track(FIXED_MID, 4)
pluck_notes = humanize_notes(pluck_notes, timing_ms=6, vel_range=3)
print(f'  Pluck events: {len(pluck_notes)}')

freq_a, gate_a, gain_a = make_automation(pluck_notes)
pluck_buf = faust_render(PLUCK_DSP, freq_a, gate_a, gain_a, vol=0.65)
pluck_buf = pluck_buf[:NSAMP]

pluck_buf[:, 0] *= (sc_gain * 0.15 + 0.85)
pluck_buf[:, 1] *= (sc_gain * 0.15 + 0.85)

pluck_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=200),
    pb.LowpassFilter(cutoff_frequency_hz=1800),
    pb.Reverb(room_size=0.55, damping=0.50, wet_level=0.30, dry_level=0.85, width=0.80),
    pb.Compressor(threshold_db=-14, ratio=2.5, attack_ms=4, release_ms=150),
    pb.Gain(gain_db=-2.0),
    pb.Limiter(threshold_db=-3.0),
])
pluck_buf = apply_pb(pluck_buf, pluck_board)
print(f'  Pluck  notes={len(pluck_notes)}  max={np.abs(pluck_buf).max():.3f}')


# ===========================================================================
# STEP 7 — BRASS (FAUST synth — stuttering stabs)
# ===========================================================================
print('\nStep 7: Synthesizing Brass stabs ...')
brass_notes = parse_track(FIXED_MID, 5)
brass_notes = humanize_notes(brass_notes, timing_ms=4, vel_range=2)
print(f'  Brass events: {len(brass_notes)}')

freq_a, gate_a, gain_a = make_automation(brass_notes)
brass_buf = faust_render(BRASS_DSP, freq_a, gate_a, gain_a, vol=0.60)
brass_buf = brass_buf[:NSAMP]

brass_buf[:, 0] *= (sc_gain * 0.15 + 0.85)
brass_buf[:, 1] *= (sc_gain * 0.15 + 0.85)

brass_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=250),
    pb.LowpassFilter(cutoff_frequency_hz=1600),
    pb.Reverb(room_size=0.45, damping=0.55, wet_level=0.22, dry_level=0.88, width=0.75),
    pb.Compressor(threshold_db=-14, ratio=3.0, attack_ms=2, release_ms=100),
    pb.Gain(gain_db=-2.0),
    pb.Limiter(threshold_db=-3.0),
])
brass_buf = apply_pb(brass_buf, brass_board)
print(f'  Brass  notes={len(brass_notes)}  max={np.abs(brass_buf).max():.3f}')


# ===========================================================================
# STEP 8 — PIANO (FAUST synth — echo arp)
# ===========================================================================
print('\nStep 8: Synthesizing Piano ...')
piano_notes = parse_track(FIXED_MID, 6)
piano_notes = humanize_notes(piano_notes, timing_ms=10, vel_range=4)
print(f'  Piano events: {len(piano_notes)}')

freq_a, gate_a, gain_a = make_automation(piano_notes)
piano_buf = faust_render(PIANO_DSP, freq_a, gate_a, gain_a, vol=0.60)
piano_buf = piano_buf[:NSAMP]

piano_buf[:, 0] *= (sc_gain * 0.15 + 0.85)
piano_buf[:, 1] *= (sc_gain * 0.15 + 0.85)

piano_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=180),
    pb.LowpassFilter(cutoff_frequency_hz=1500),
    pb.Reverb(room_size=0.65, damping=0.50, wet_level=0.35, dry_level=0.80, width=0.85),
    pb.Compressor(threshold_db=-14, ratio=2.5, attack_ms=8, release_ms=180),
    pb.Gain(gain_db=-2.0),
    pb.Limiter(threshold_db=-3.0),
])
piano_buf = apply_pb(piano_buf, piano_board)
print(f'  Piano  notes={len(piano_notes)}  max={np.abs(piano_buf).max():.3f}')


# ===========================================================================
# STEP 9 — BELL (FAUST FM synth — sparse accents)
# ===========================================================================
print('\nStep 9: Synthesizing Bell ...')
bell_notes = parse_track(FIXED_MID, 7)
bell_notes = humanize_notes(bell_notes, timing_ms=6, vel_range=3)
print(f'  Bell events: {len(bell_notes)}')

freq_a, gate_a, gain_a = make_automation(bell_notes)
bell_buf = faust_render(BELL_DSP, freq_a, gate_a, gain_a, vol=0.55)
bell_buf = bell_buf[:NSAMP]

bell_buf[:, 0] *= (sc_gain * 0.10 + 0.90)
bell_buf[:, 1] *= (sc_gain * 0.10 + 0.90)

bell_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=300),
    pb.LowpassFilter(cutoff_frequency_hz=1800),
    pb.Reverb(room_size=0.80, damping=0.45, wet_level=0.45, dry_level=0.70, width=0.92),
    pb.Compressor(threshold_db=-16, ratio=2.0, attack_ms=6, release_ms=200),
    pb.Gain(gain_db=-2.0),
    pb.Limiter(threshold_db=-3.0),
])
bell_buf = apply_pb(bell_buf, bell_board)
print(f'  Bell  notes={len(bell_notes)}  max={np.abs(bell_buf).max():.3f}')


# ===========================================================================
# STEP 10 — Transition FX
# ===========================================================================
print('\nStep 10: Transition FX ...')
fx_L = np.zeros(NSAMP, dtype=np.float32)
fx_R = np.zeros(NSAMP, dtype=np.float32)


def snare_roll(target_bar, bars_build=1.0):
    n_beats = int(bars_build * 4)
    densities = [2, 3, 4, 6, 8]
    for beat_i in range(n_beats):
        progress = beat_i / n_beats
        d_idx    = min(int(progress * len(densities)), len(densities) - 1)
        n_hits   = densities[d_idx]
        for h in range(n_hits):
            t   = bar_to_s(target_bar - bars_build, beat_i + h / n_hits)
            vel = (0.25 + 0.65 * progress) * rng.uniform(0.90, 1.10)
            s   = int(t * SR)
            if 0 <= s < NSAMP:
                place(fx_L, fx_R, SNARE * vel * 0.55, s, 0.50, 0.50)


def reverse_tail(target_bar, length_beats=3):
    tail_len = int(length_beats * BEAT * SR)
    padded   = np.zeros(tail_len, dtype=np.float32)
    sn_len   = min(len(SNARE), tail_len)
    padded[:sn_len] = SNARE[:sn_len] * 0.5
    tail_verb = pb.Pedalboard([
        pb.Reverb(room_size=0.92, damping=0.25, wet_level=0.95, dry_level=0.0, width=1.0),
    ])
    wet  = tail_verb(padded[np.newaxis, :], SR)[0]
    rev  = wet[::-1].copy()
    fade = int(0.04 * SR)
    rev[:fade] *= np.linspace(0, 1, fade)
    end_s   = int(bar_to_s(target_bar) * SR)
    start_s = max(0, end_s - len(rev))
    chunk   = rev[:end_s - start_s]
    place(fx_L, fx_R, chunk, start_s, 0.48, 0.52)


# Intro -> Hook A (bar 8)
snare_roll(HOOKA_S, bars_build=1.0)
reverse_tail(HOOKA_S, length_beats=3)
place(fx_L, fx_R, CRASH * 0.72, int(bar_to_s(HOOKA_S) * SR), 0.44, 0.56)

# Hook A -> Verse (bar 24)
place(fx_L, fx_R, CRASH * 0.45, int(bar_to_s(HOOKA_E) * SR), 0.44, 0.56)

# Verse -> Bridge (bar 40)
reverse_tail(BRIDGE_S, length_beats=2)

# Bridge -> Hook B (bar 48)
snare_roll(HOOKB_S, bars_build=2.0)
reverse_tail(HOOKB_S, length_beats=3)
place(fx_L, fx_R, CRASH * 0.72, int(bar_to_s(HOOKB_S) * SR), 0.44, 0.56)

fx_buf = np.stack([fx_L, fx_R], axis=1)
fx_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=120),
    pb.Reverb(room_size=0.55, damping=0.60, wet_level=0.18, dry_level=0.92, width=0.85),
    pb.Compressor(threshold_db=-14, ratio=3.0, attack_ms=4, release_ms=120),
    pb.Gain(gain_db=1.5),
])
fx_buf = apply_pb(fx_buf, fx_board)
print('  Snare builds + reverse tails + crash hits')


# ===========================================================================
# STEP 11 — Stereo panning + final mix
# ===========================================================================
print('\nStep 11: Stereo panning + final mix ...')

drum_panned  = pan_stereo(drum_stereo, 0.0)
bass_panned  = pan_stereo(bass_buf, 0.0)
pad_panned   = stereo_widen(pad_buf, 20)
pluck_panned = stereo_widen(pluck_buf, 14)
brass_panned = stereo_widen(brass_buf, 10)
piano_panned = stereo_widen(piano_buf, 16)
bell_panned  = stereo_widen(bell_buf, 18)
fx_panned    = pan_stereo(fx_buf, 0.0)

# Mix levels: kick+808 loudest, clap -2dB, melodies -6dB
mix = (drum_panned  * 0.90 +
       bass_panned  * 0.72 +
       pad_panned   * 0.50 +
       pluck_panned * 0.22 +    # PLUCK MIX: muffled + quiet
       brass_panned * 0.18 +    # BRASS MIX: muffled + quiet
       piano_panned * 0.20 +    # PIANO MIX: muffled + quiet
       bell_panned  * 0.16 +    # BELL MIX: muffled + quiet
       fx_panned    * 0.50)


# ===========================================================================
# STEP 12 — Master chain (NO limiter — limiter comes after LUFS norm)
# ===========================================================================
print('Step 12: Master chain ...')
master_board = pb.Pedalboard([
    pb.HighpassFilter(cutoff_frequency_hz=28),
    pb.LowpassFilter(cutoff_frequency_hz=18000),
    pb.Compressor(threshold_db=-12, ratio=2.5, attack_ms=15, release_ms=200),
    pb.Distortion(drive_db=1.5),
    pb.Gain(gain_db=1.0),
    # NO limiter here — applied AFTER LUFS normalization so they don't fight
])
mix  = apply_pb(mix, master_board)
trim = int((SONG + 2.0) * SR)
mix  = mix[:trim]

# Fade out over last 4 bars
FADE_BARS  = 4
fade_start = int(bar_to_s(NBARS - FADE_BARS) * SR)
fade_end   = trim
fade_len   = fade_end - fade_start
if fade_len > 0:
    fade_curve = np.linspace(1.0, 0.0, fade_len) ** 2   # quadratic for natural feel
    mix[fade_start:fade_end, 0] *= fade_curve
    mix[fade_start:fade_end, 1] *= fade_curve
    print(f'  Fade out: last {FADE_BARS} bars ({fade_len/SR:.1f}s)')


# ===========================================================================
# STEP 12.5 — LUFS normalization (measure on non-faded region, then limit)
# ===========================================================================
print('Step 12.5: LUFS normalization ...')
meter = pyln.Meter(SR, block_size=0.400)
TARGET_LUFS = -14.0

# Measure LUFS on the non-faded portion only (exclude intro + fade-out)
# so the quiet sections don't skew the measurement
measure_start = int(bar_to_s(INTRO_E) * SR)
measure_end   = fade_start
measure_region = mix[measure_start:measure_end]

lufs_before = meter.integrated_loudness(measure_region)
print(f'  Pre-norm LUFS (hooks+verse): {lufs_before:.1f}')
if np.isfinite(lufs_before):
    gain_db = TARGET_LUFS - lufs_before
    mix = mix * (10 ** (gain_db / 20.0))
    print(f'  Applied {gain_db:+.1f} dB gain')

# Final true-peak limiter AFTER normalization — ceiling only, no loudness boost
limit_board = pb.Pedalboard([pb.Limiter(threshold_db=-1.0)])
mix = apply_pb(mix, limit_board)

lufs_after = meter.integrated_loudness(mix[measure_start:measure_end])
print(f'  Post-norm LUFS (hooks+verse): {lufs_after:.1f}  (target: {TARGET_LUFS})')


# ===========================================================================
# STEP 13 — Export
# ===========================================================================
print('Step 13: Exporting ...')

def export(buf, wav_path, mp3_path, title):
    out_i16 = (buf * 32767).clip(-32767, 32767).astype(np.int16)
    wavfile.write(wav_path, SR, out_i16)
    seg = AudioSegment.from_wav(wav_path)
    seg.export(mp3_path, format='mp3', bitrate='192k', tags={
        'title':  title,
        'artist': 'Claude Code',
        'album':  'Lil Uzi Vert Type Beat',
        'genre':  'Trap',
    })
    m, s = divmod(int(len(seg) / 1000), 60)
    print(f'  {os.path.basename(mp3_path)}: {os.path.getsize(mp3_path)/1e6:.1f} MB  |  {m}:{s:02d}')

export(mix, OUT_WAV, OUT_MP3, f'Lil Uzi Type Beat {_vstr}')

print(f'\nDone!  ->  {OUT_MP3}')


# ===========================================================================
# STEP 13.5 — Mix analysis + per-section loudness + artifact detection
# ===========================================================================
print('\n== Mix Analysis ==')

# --- Global metrics ---
y_mono = mix.mean(axis=1).astype(np.float32)
rms_val = np.sqrt(np.mean(y_mono ** 2))
_spec = np.abs(np.fft.rfft(y_mono))
_freqs = np.fft.rfftfreq(len(y_mono), 1.0 / SR)
_spec_sum = _spec.sum() + 1e-9
centroid_hz = np.sum(_freqs * _spec) / _spec_sum
bw_hz = np.sqrt(np.sum(((_freqs - centroid_hz) ** 2) * _spec) / _spec_sum)
final_lufs = meter.integrated_loudness(mix)
peak_db = 20 * np.log10(np.abs(mix).max() + 1e-9)
print(f'  Spectral centroid: {centroid_hz:.0f} Hz')
print(f'  Spectral bandwidth: {bw_hz:.0f} Hz')
print(f'  RMS: {rms_val:.4f}  ({20*np.log10(rms_val+1e-9):.1f} dB)')
print(f'  Integrated LUFS: {final_lufs:.1f}')
print(f'  True peak: {peak_db:.1f} dB')

# --- Per-section loudness ---
print('\n-- Per-Section Loudness --')
SECTIONS = [
    ('Intro',   INTRO_S,  INTRO_E),
    ('Hook A',  HOOKA_S,  HOOKA_E),
    ('Verse',   VERSE_S,  VERSE_E),
    ('Bridge',  BRIDGE_S, BRIDGE_E),
    ('Hook B',  HOOKB_S,  HOOKB_E),
]
section_warnings = []
for name, s_bar, e_bar in SECTIONS:
    s_samp = int(bar_to_s(s_bar) * SR)
    e_samp = min(int(bar_to_s(e_bar) * SR), len(mix))
    section = mix[s_samp:e_samp]
    if len(section) < SR:
        continue
    sec_lufs = meter.integrated_loudness(section)
    sec_peak = 20 * np.log10(np.abs(section).max() + 1e-9)
    sec_rms  = np.sqrt(np.mean(section.mean(axis=1) ** 2))
    sec_rms_db = 20 * np.log10(sec_rms + 1e-9)
    status = ''
    if np.isfinite(sec_lufs) and sec_lufs > TARGET_LUFS + 3:
        status = ' << TOO LOUD'
        section_warnings.append(f'{name} is {sec_lufs - TARGET_LUFS:+.1f} dB over target')
    if sec_peak > -0.5:
        status += ' << CLIPPING'
        section_warnings.append(f'{name} peak at {sec_peak:.1f} dB (near 0)')
    print(f'  {name:<10} LUFS: {sec_lufs:>6.1f}  peak: {sec_peak:>6.1f} dB  '
          f'RMS: {sec_rms_db:>6.1f} dB{status}')

# --- Artifact detection ---
print('\n-- Artifact Check --')
artifact_warnings = []

# Clipping: count samples near +/- 1.0
clip_threshold = 0.99
clip_count = np.sum(np.abs(mix) > clip_threshold)
if clip_count > 0:
    clip_ms = clip_count / SR / 2 * 1000  # /2 for stereo
    artifact_warnings.append(f'Clipping: {clip_count} samples ({clip_ms:.0f} ms) above {clip_threshold}')
    print(f'  CLIP: {clip_count} samples above {clip_threshold} ({clip_ms:.0f} ms)')
else:
    print(f'  Clipping: none')

# DC offset
dc_L = np.abs(np.mean(mix[:, 0]))
dc_R = np.abs(np.mean(mix[:, 1]))
if dc_L > 0.005 or dc_R > 0.005:
    artifact_warnings.append(f'DC offset detected: L={dc_L:.4f} R={dc_R:.4f}')
    print(f'  DC offset: L={dc_L:.4f} R={dc_R:.4f} << NEEDS HPF')
else:
    print(f'  DC offset: clean (L={dc_L:.4f} R={dc_R:.4f})')

# Phase cancellation: compare mono RMS vs stereo RMS
mono_rms = np.sqrt(np.mean(y_mono ** 2))
stereo_rms = np.sqrt(np.mean(mix ** 2))
mono_loss_db = 20 * np.log10(mono_rms / (stereo_rms + 1e-9) + 1e-9)
if mono_loss_db < -3.0:
    artifact_warnings.append(f'Phase cancellation: {mono_loss_db:.1f} dB mono loss')
    print(f'  Phase: {mono_loss_db:.1f} dB mono loss << CHECK STEREO WIDENING')
else:
    print(f'  Phase: {mono_loss_db:.1f} dB mono loss (ok)')

# Silent sections: check each section has audio
for name, s_bar, e_bar in SECTIONS:
    s_samp = int(bar_to_s(s_bar) * SR)
    e_samp = min(int(bar_to_s(e_bar) * SR), len(mix))
    section = mix[s_samp:e_samp]
    sec_peak_abs = np.abs(section).max()
    if sec_peak_abs < 0.01:
        artifact_warnings.append(f'{name} is nearly silent (peak {sec_peak_abs:.4f})')
        print(f'  SILENT: {name} peak={sec_peak_abs:.4f}')

# Summary
all_warnings = section_warnings + artifact_warnings
if all_warnings:
    print(f'\n  !! {len(all_warnings)} WARNING(S):')
    for w in all_warnings:
        print(f'     - {w}')
else:
    print('\n  All checks passed.')

# --- librosa analysis (subprocess — avoids dawdreamer/numba LLVM conflict) ---
_analysis = subprocess.run(
    ['python', '-c', f"""
import numpy as np, json, librosa
y, _ = librosa.load('{OUT_WAV}', sr={SR}, mono=True)
c = float(librosa.feature.spectral_centroid(y=y, sr={SR}).mean())
r = float(librosa.feature.rms(y=y).mean())
b = float(librosa.feature.spectral_bandwidth(y=y, sr={SR}).mean())
print(json.dumps({{"centroid": c, "rms": r, "bandwidth": b}}))
"""], capture_output=True, text=True)
if _analysis.returncode == 0:
    _a = json.loads(_analysis.stdout.strip())
    print(f'\n  librosa centroid: {_a["centroid"]:.0f} Hz')
    print(f'  librosa bandwidth: {_a["bandwidth"]:.0f} Hz')
    print(f'  librosa RMS: {_a["rms"]:.4f}  ({20*np.log10(_a["rms"]+1e-9):.1f} dB)')
print('====================')
