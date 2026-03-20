"""
Lil Uzi Vert Type Beat — Compose
Key: C minor | BPM: 140 | 64 bars (~1:50)

Research: YouTube tutorials (Lil Uzi Vert type beat production)
  - Lots of melody layers (8-12 sounds in tutorials)
  - Pluck: short, rhythmic, fast repetitive notes
  - Piano: with delay/echo effect
  - Brass: stuttering stab topline — key to "glow" sound
  - Bell: sparse tubular bell accents
  - 808: punchy, short release, "cut itself"
  - Drums: clap main backbeat, hi-hats with bounce + triplet rolls
  - Melody quiet and lowkey (vel 38-50)

Chord Progression (4-bar loop, C minor — i->VI->III->VII):
  Bar 0: Cm    (C3, Eb3, G3)   — i
  Bar 1: Ab    (Ab2, C3, Eb3)  — VI
  Bar 2: Eb    (Eb3, G3, Bb3)  — III
  Bar 3: Bb    (Bb2, D3, F3)   — VII

7 Sound Layers:
  1. Drums     — clap backbeat, hi-hats with bounce+triplets, crash, rim
  2. 808 bass  — punchy, cut-itself pattern
  3. Pad       — FAUST synth, sustained chords
  4. Pluck     — fast repetitive short notes (main melody)
  5. Brass     — stuttering stab topline (glow element)
  6. Piano     — echo-style arp following chord tones
  7. Bell      — sparse tubular bell accents

Song Structure:
  Intro     bars  0– 7: 808 + crash only (causes harder drop)
  Hook A    bars  8–23: Full arrangement
  Verse     bars 24–39: Stripped (no brass, simpler hats)
  Bridge    bars 40–47: Pad + piano + bell, half-time drums
  Hook B    bars 48–63: Full again

Kit: rap2 + Lex Luger crash
"""

import os
import random
import numpy as np
from music21 import stream, note, chord, tempo, meter
from mido import MidiFile, Message

random.seed(42)

OUTPUT_DIR = '/Users/ronantakizawa/Documents/LilUzi_Beat'
os.makedirs(OUTPUT_DIR, exist_ok=True)

BPM = 140
BPB = 4   # beats per bar

# Section boundaries (0-indexed bars)
INTRO_S,   INTRO_E   =  0,  8
HOOKA_S,   HOOKA_E   =  8, 24
VERSE_S,   VERSE_E   = 24, 40
BRIDGE_S,  BRIDGE_E  = 40, 48
HOOKB_S,   HOOKB_E   = 48, 64


def bb(bar, beat=0.0):
    """Absolute offset from bar (0-indexed) + beat (0-indexed)."""
    return float(bar * BPB + beat)


def shift_pitch(pitch_str, oct_offset):
    """Shift a pitch string by oct_offset octaves. e.g. shift_pitch('C4', 1) -> 'C5'."""
    if pitch_str is None or oct_offset == 0:
        return pitch_str
    n = note.Note(pitch_str)
    n.octave += oct_offset
    return n.nameWithOctave


# Octave pattern within each 16-bar hook (4 cycles of 4 bars):
# cycle 0: base, cycle 1: +1 oct, cycle 2: -1 oct, cycle 3: +1 oct
HOOK_OCT_PATTERN = [0, 0, 1, 1]


# --- Chord tables -------------------------------------------------------
# i->VI->III->VII in C minor
# Inversions chosen so adjacent chords share common tones
CHORDS = [
    ['C3',  'E-3', 'G3' ],   # 0: Cm  — i
    ['A-2', 'C3',  'E-3'],   # 1: Ab  — VI  (shares C3, Eb3)
    ['E-3', 'G3',  'B-3'],   # 2: Eb  — III (shares Eb3, G3)
    ['B-2', 'D3',  'F3' ],   # 3: Bb  — VII
]
BASS_ROOTS = ['C2', 'A-1', 'E-2', 'B-1']


# --- Pluck melody tables -------------------------------------------------
# PLUCK TIMBRE RULE: fast, repetitive short notes. Triangle+sine, fast decay.
# vel 38-50, rhythmic 1/8th note patterns. Never louder than drums.

# Hook: fast repetitive pluck — 2-bar motif over 4-bar chord cycle
PLUCK_HOOK = [
    # Bar 0 (Cm): C4-Eb4-G4 rapid arpeggiation
    [('C4', 0.5), ('E-4', 0.5), ('G4', 0.5), ('E-4', 0.5),
     ('C4', 0.5), ('G4', 0.5), ('E-4', 0.5), ('C4', 0.5)],
    # Bar 1 (Ab): Ab3-C4-Eb4
    [('A-3', 0.5), ('C4', 0.5), ('E-4', 0.5), ('C4', 0.5),
     ('A-3', 0.5), ('E-4', 0.5), ('C4', 0.5), ('A-3', 0.5)],
    # Bar 2 (Eb): Eb4-G4-Bb4
    [('E-4', 0.5), ('G4', 0.5), ('B-4', 0.5), ('G4', 0.5),
     ('E-4', 0.5), ('B-4', 0.5), ('G4', 0.5), ('E-4', 0.5)],
    # Bar 3 (Bb): Bb3-D4-F4, then rest
    [('B-3', 0.5), ('D4', 0.5), ('F4', 0.5), ('D4', 0.5),
     (None, 2.0)],
]

# Verse: sparser pluck — half the notes
PLUCK_VERSE = [
    [('C4', 1.0), ('E-4', 1.0), ('G4', 1.0), (None, 1.0)],
    [('A-3', 1.0), ('C4', 1.0), (None, 2.0)],
    [('E-4', 1.0), ('G4', 1.0), ('B-4', 1.0), (None, 1.0)],
    [(None, 4.0)],
]


# --- Brass stab tables ---------------------------------------------------
# BRASS TIMBRE RULE: stuttering stabs, bright saw, fast ADSR.
# Key "glow" element. Quick repeated hits at chord tones.
# vel 40-48. Never louder than drums/808.

BRASS_HOOK = [
    # Bar 0 (Cm): stuttering G4 stabs
    [('G4', 0.25), (None, 0.25), ('G4', 0.25), (None, 0.25),
     ('G4', 0.25), (None, 0.75), ('E-4', 0.5), (None, 1.5)],
    # Bar 1 (Ab): stuttering Eb4
    [('E-4', 0.25), (None, 0.25), ('E-4', 0.25), (None, 0.25),
     ('C4', 0.5), (None, 2.5)],
    # Bar 2 (Eb): stuttering Bb4
    [('B-4', 0.25), (None, 0.25), ('B-4', 0.25), (None, 0.25),
     ('B-4', 0.25), (None, 0.75), ('G4', 0.5), (None, 1.5)],
    # Bar 3 (Bb): rest (breath)
    [(None, 4.0)],
]


# --- Piano echo arp tables -----------------------------------------------
# PIANO TIMBRE RULE: echo-style arpeggiation following chord tones.
# Triangle+sine, short envelope. vel 38-46.

PIANO_ARP_HOOK = [
    # (chord_tone_index, octave_shift, duration)
    (0, 0, 0.75), (2, 0, 0.75), (1, 0, 0.75), (0, 1, 0.75), (2, 0, 1.0),
]
PIANO_ARP_VERSE = [
    (0, 0, 2.0), (1, 0, 2.0),
]


# --- Bell tables ----------------------------------------------------------
# BELL TIMBRE RULE: sparse tubular bell accents. FM synth.
# 4 hits per 4-bar cycle. vel 36-44.

BELL_HITS = [
    # (bar_offset, beat, pitch)
    (0, 0.0, 'G4'),    # beat 1 of bar 0
    (1, 2.0, 'E-4'),   # beat 3 of bar 1
    (2, 0.0, 'B-4'),   # beat 1 of bar 2
    (3, 3.0, 'F4'),    # beat 4 of bar 3
]


# --- DRUMS ----------------------------------------------------------------
# rap2 kit + Lex Luger crash
# GM mapping: 36=kick 37=rim 38=snare 39=clap 42=closed-HH 46=open-HH 49=crash

def create_drums():
    part = stream.Part()
    part.partName = 'Drums'
    part.insert(0, tempo.MetronomeMark(number=BPM))
    part.insert(0, meter.TimeSignature('4/4'))

    def hit(offset, note_num, vel=90):
        n = note.Note(note_num, quarterLength=0.25)
        n.volume.velocity = min(127, max(1, int(vel)))
        part.insert(offset, n)

    def uzi_bar(bar, triplet_hats=True, half_time=False, crash=False):
        """One bar of Uzi-style drums."""
        o = bb(bar)

        # Kick: beat 0 + syncopated beat 2.5
        hit(o + 0.0, 36, 100)
        if bar % 2 == 0:
            hit(o + 2.5, 36, 65)

        if half_time:
            # Bridge: clap on beat 3 only
            hit(o + 3.0, 39, 88)
        else:
            # Clap on 2 and 4 (main backbeat — Uzi style)
            hit(o + 1.0, 39, 90)
            hit(o + 3.0, 39, 94)
            # Snare accent on beat 2.75 every 4 bars
            if bar % 4 == 3:
                hit(o + 2.75, 38, 60)

        # Hi-hats: spaced with bounce + triplet rolls in hooks
        if triplet_hats:
            # Bounce pattern with triplet rolls
            hit(o + 0.0, 42, 50)
            hit(o + 0.5, 42, 38)
            # Triplet roll beat 1
            for t in range(3):
                hit(o + 1.0 + t * (1.0/3), 42, 42 + t * 4)
            hit(o + 2.0, 42, 50)
            hit(o + 2.5, 42, 38)
            # Triplet roll beat 3
            for t in range(3):
                hit(o + 3.0 + t * (1.0/3), 42, 42 + t * 4)
        else:
            # Verse/bridge: quarter note hats
            for i in range(4):
                hit(o + i * 1.0, 42, 32)

        # Open hat: beat 2 every other bar
        if bar % 2 == 1:
            hit(o + 2.0, 46, 55)

        # Rim: after beat 3 (beat 3.5)
        if bar % 2 == 0:
            hit(o + 3.5, 37, 48)

        # Crash on the one
        if crash:
            hit(o + 0.0, 49, 85)

    # Intro: NO drums (bars 0-7) — only crash+808 in intro
    # Place crash at bar 0 and bar 4
    hit(bb(0), 49, 80)
    hit(bb(4), 49, 75)

    # Hook A (bars 8-23): full with triplet hat rolls
    for bar in range(HOOKA_S, HOOKA_E):
        idx = bar - HOOKA_S
        uzi_bar(bar, triplet_hats=True, crash=(idx % 8 == 0))

    # Verse (bars 24-39): simpler hats
    for bar in range(VERSE_S, VERSE_E):
        idx = bar - VERSE_S
        uzi_bar(bar, triplet_hats=False, crash=(idx % 8 == 0))

    # Bridge (bars 40-47): half-time feel
    for bar in range(BRIDGE_S, BRIDGE_E):
        idx = bar - BRIDGE_S
        uzi_bar(bar, triplet_hats=False, half_time=True, crash=(idx == 0))

    # Hook B (bars 48-63): full with triplet hat rolls
    for bar in range(HOOKB_S, HOOKB_E):
        idx = bar - HOOKB_S
        uzi_bar(bar, triplet_hats=True, crash=(idx % 8 == 0))

    return part


# --- 808 BASS -------------------------------------------------------------

def create_808():
    """808: punchy, short release, cut-itself. Beat 1 (2 beats), ghost beat 3 (short)."""
    part = stream.Part()
    part.partName = '808 Bass'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def bass_bar(bar, vel=90, ghost=True):
        o    = bb(bar)
        root = BASS_ROOTS[bar % 4]
        # Main hit: 2 beats (punchy, short release)
        n1 = note.Note(root, quarterLength=2.0)
        n1.volume.velocity = vel
        part.insert(o, n1)
        # Ghost hit at beat 3 (short, 0.5 beats — "cut itself")
        if ghost:
            n2 = note.Note(root, quarterLength=0.5)
            n2.volume.velocity = int(vel * 0.30)
            part.insert(o + 3.0, n2)

    # Intro: 808 plays (this IS the intro — 808+crash)
    for bar in range(INTRO_S, INTRO_E):
        bass_bar(bar, vel=88, ghost=(bar % 2 == 1))

    # Hook A
    for bar in range(HOOKA_S, HOOKA_E):
        bass_bar(bar, vel=94, ghost=True)

    # Verse
    for bar in range(VERSE_S, VERSE_E):
        bass_bar(bar, vel=86, ghost=(bar % 2 == 1))

    # Bridge: just main hit, no ghost
    for bar in range(BRIDGE_S, BRIDGE_E):
        bass_bar(bar, vel=78, ghost=False)

    # Hook B
    for bar in range(HOOKB_S, HOOKB_E):
        bass_bar(bar, vel=96, ghost=True)

    return part


# --- PAD / CHORDS ---------------------------------------------------------

def create_pad():
    """Sustained pad chords. FAUST: 5x detuned saw, slow attack, long release."""
    part = stream.Part()
    part.partName = 'Pad'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def pad(bar, vel=50):
        c = chord.Chord(CHORDS[bar % 4], quarterLength=4.0)
        c.volume.velocity = vel
        part.insert(bb(bar), c)

    # No pad in intro (808+crash only)
    # Hook A
    for bar in range(HOOKA_S, HOOKA_E):    pad(bar, vel=50)
    # Verse
    for bar in range(VERSE_S, VERSE_E):    pad(bar, vel=44)
    # Bridge
    for bar in range(BRIDGE_S, BRIDGE_E):  pad(bar, vel=55)
    # Hook B
    for bar in range(HOOKB_S, HOOKB_E):    pad(bar, vel=50)

    return part


# --- PLUCK (main melody) -------------------------------------------------

def create_pluck():
    """Fast repetitive pluck — the main melodic layer.
    PLUCK TIMBRE RULE: triangle+sine, fast decay, vel 38-50. Rhythmic 1/8 notes."""
    part = stream.Part()
    part.partName = 'Pluck'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def write_phrase(phrase, start_bar, vel=44, oct_offset=0):
        for bar_off, motif in enumerate(phrase):
            o    = bb(start_bar + bar_off)
            beat = 0.0
            for pitch, dur in motif:
                if pitch is None:
                    part.insert(o + beat, note.Rest(quarterLength=dur))
                else:
                    p = shift_pitch(pitch, oct_offset)
                    nd = note.Note(p, quarterLength=dur)
                    nd.volume.velocity = int(np.clip(vel + random.randint(-3, 3), 1, 50))
                    part.insert(o + beat, nd)
                beat += dur

    # No pluck in intro

    # Hook A (bars 8-23) — octave shifts within hook
    for i, cycle in enumerate(range(HOOKA_S, HOOKA_E, 4)):
        write_phrase(PLUCK_HOOK, cycle, vel=random.randint(42, 48),
                     oct_offset=HOOK_OCT_PATTERN[i])

    # Verse (bars 24-39) — sparser, base octave
    for cycle in range(VERSE_S, VERSE_E, 4):
        write_phrase(PLUCK_VERSE, cycle, vel=random.randint(38, 44), oct_offset=0)

    # Bridge: no pluck (pad+piano+bell carry it)

    # Hook B (bars 48-63) — same octave pattern as Hook A
    for i, cycle in enumerate(range(HOOKB_S, HOOKB_E, 4)):
        write_phrase(PLUCK_HOOK, cycle, vel=random.randint(42, 48),
                     oct_offset=HOOK_OCT_PATTERN[i])

    return part


# --- BRASS (stuttering stabs) --------------------------------------------

def create_brass():
    """Stuttering brass stabs — key 'glow' element.
    BRASS TIMBRE RULE: bright saw, fast ADSR, vel 40-48. Quick repeated stabs."""
    part = stream.Part()
    part.partName = 'Brass'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def write_phrase(phrase, start_bar, vel=44, oct_offset=0):
        for bar_off, motif in enumerate(phrase):
            o    = bb(start_bar + bar_off)
            beat = 0.0
            for pitch, dur in motif:
                if pitch is None:
                    part.insert(o + beat, note.Rest(quarterLength=dur))
                else:
                    p = shift_pitch(pitch, oct_offset)
                    nd = note.Note(p, quarterLength=dur)
                    nd.volume.velocity = int(np.clip(vel + random.randint(-2, 2), 1, 48))
                    part.insert(o + beat, nd)
                beat += dur

    # Brass only in hooks (not verse, not bridge — it's the hook identity)
    # Hook A (bars 8-23) — octave shifts within hook
    for i, cycle in enumerate(range(HOOKA_S, HOOKA_E, 4)):
        write_phrase(BRASS_HOOK, cycle, vel=random.randint(42, 46),
                     oct_offset=HOOK_OCT_PATTERN[i])

    # Hook B (bars 48-63) — same octave pattern as Hook A
    for i, cycle in enumerate(range(HOOKB_S, HOOKB_E, 4)):
        write_phrase(BRASS_HOOK, cycle, vel=random.randint(42, 46),
                     oct_offset=HOOK_OCT_PATTERN[i])

    return part


# --- PIANO (echo arp) ----------------------------------------------------

def create_piano():
    """Piano echo-style arp following chord tones.
    PIANO TIMBRE RULE: triangle+sine, short envelope, vel 38-46."""
    part = stream.Part()
    part.partName = 'Piano'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def arp_bar(bar, pattern, vel=42, oct_offset=0):
        o = bb(bar)
        chord_tones = CHORDS[bar % 4]
        beat = 0.0
        for tone_idx, oct_shift, dur in pattern:
            idx = min(tone_idx, len(chord_tones) - 1)
            pitch_str = chord_tones[idx]
            total_shift = oct_shift + oct_offset
            if total_shift != 0:
                n_obj = note.Note(pitch_str)
                n_obj.octave += total_shift
                pitch_str = n_obj.nameWithOctave
            nd = note.Note(pitch_str, quarterLength=dur)
            nd.volume.velocity = int(np.clip(vel + random.randint(-3, 3), 1, 46))
            part.insert(o + beat, nd)
            beat += dur

    # No piano in intro
    # Hook A — octave shifts within hook (per 4-bar cycle)
    for bar in range(HOOKA_S, HOOKA_E):
        cycle_idx = (bar - HOOKA_S) // 4
        arp_bar(bar, PIANO_ARP_HOOK, vel=42,
                oct_offset=HOOK_OCT_PATTERN[cycle_idx])

    # Verse — base octave
    for bar in range(VERSE_S, VERSE_E):
        arp_bar(bar, PIANO_ARP_VERSE, vel=38, oct_offset=0)

    # Bridge: held root note, base octave
    for bar in range(BRIDGE_S, BRIDGE_E):
        chord_tones = CHORDS[bar % 4]
        nd = note.Note(chord_tones[0], quarterLength=4.0)
        nd.volume.velocity = 38
        part.insert(bb(bar), nd)

    # Hook B — same octave pattern as Hook A
    for bar in range(HOOKB_S, HOOKB_E):
        cycle_idx = (bar - HOOKB_S) // 4
        arp_bar(bar, PIANO_ARP_HOOK, vel=42,
                oct_offset=HOOK_OCT_PATTERN[cycle_idx])

    return part


# --- BELL (sparse accents) -----------------------------------------------

def create_bell():
    """Sparse tubular bell accents — 4 hits per 4-bar cycle.
    BELL TIMBRE RULE: FM synth, vel 36-44, ethereal. Never overpower melody."""
    part = stream.Part()
    part.partName = 'Bell'
    part.insert(0, tempo.MetronomeMark(number=BPM))

    def bell_cycle(start_bar, vel=40, oct_offset=0):
        for bar_off, beat, pitch in BELL_HITS:
            p = shift_pitch(pitch, oct_offset)
            nd = note.Note(p, quarterLength=1.0)
            nd.volume.velocity = int(np.clip(vel + random.randint(-2, 2), 1, 44))
            part.insert(bb(start_bar + bar_off, beat), nd)

    # No bell in intro
    # Hook A (bars 8-23) — octave shifts within hook
    for i, cycle_start in enumerate(range(HOOKA_S, HOOKA_E, 4)):
        bell_cycle(cycle_start, vel=random.randint(38, 42),
                   oct_offset=HOOK_OCT_PATTERN[i])

    # Verse — fewer bells, base octave
    for cycle_start in range(VERSE_S, VERSE_E, 8):
        bell_cycle(cycle_start, vel=random.randint(36, 40), oct_offset=0)

    # Bridge — base octave
    for cycle_start in range(BRIDGE_S, BRIDGE_E, 4):
        bell_cycle(cycle_start, vel=random.randint(38, 42), oct_offset=0)

    # Hook B — same octave pattern as Hook A
    for i, cycle_start in enumerate(range(HOOKB_S, HOOKB_E, 4)):
        bell_cycle(cycle_start, vel=random.randint(38, 42),
                   oct_offset=HOOK_OCT_PATTERN[i])

    return part


# --- MIDI HELPERS ---------------------------------------------------------

def insert_program(track, program):
    pos = 0
    for j, msg in enumerate(track):
        if msg.type == 'track_name':
            pos = j + 1
            break
    track.insert(pos, Message('program_change', program=program, time=0))


def fix_instruments(mid, part_names):
    for i, track in enumerate(mid.tracks):
        if i == 0:
            continue
        pidx = i - 1
        if pidx >= len(part_names):
            break
        name = part_names[pidx].lower()
        if 'drum' in name:
            for msg in track:
                if hasattr(msg, 'channel'):
                    msg.channel = 9
        elif '808' in name or 'bass' in name:
            insert_program(track, 38)    # Synth Bass 1
        elif 'pad' in name:
            insert_program(track, 89)    # Pad 2 (warm)
        elif 'pluck' in name:
            insert_program(track, 80)    # Lead 1 (square)
        elif 'brass' in name:
            insert_program(track, 62)    # Synth Brass 1
        elif 'piano' in name:
            insert_program(track, 0)     # Acoustic Grand Piano
        elif 'bell' in name:
            insert_program(track, 14)    # Tubular Bells


def save(score, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    score.write('midi', fp=path)
    mid  = MidiFile(path)
    names = [p.partName or '' for p in score.parts]
    fix_instruments(mid, names)
    mid.save(path)
    print(f'  {filename}')
    return path


def solo(part):
    s = stream.Score()
    s.append(part)
    return s


# --- COMPOSE & SAVE -------------------------------------------------------
print('Composing Lil Uzi Vert Type Beat ...')
print(f'  Key: C minor  |  BPM: {BPM}  |  64 bars (~1:50)')
print(f'  Layers: drums, 808, pad, pluck, brass, piano, bell')
print(f'  Kit: rap2 + Lex Luger crash\n')

drums  = create_drums()
bass   = create_808()
pad    = create_pad()
pluck  = create_pluck()
brass  = create_brass()
piano  = create_piano()
bell   = create_bell()

print('Saving individual stems ...')
save(solo(drums),  'LilUzi_drums.mid')
save(solo(bass),   'LilUzi_808.mid')
save(solo(pad),    'LilUzi_pad.mid')
save(solo(pluck),  'LilUzi_pluck.mid')
save(solo(brass),  'LilUzi_brass.mid')
save(solo(piano),  'LilUzi_piano.mid')
save(solo(bell),   'LilUzi_bell.mid')

print('\nSaving full arrangement ...')
full = stream.Score()
full.append(drums)
full.append(bass)
full.append(pad)
full.append(pluck)
full.append(brass)
full.append(piano)
full.append(bell)
save(full, 'LilUzi_FULL.mid')

print('\nDone! MIDI files saved to:')
print(f'  {OUTPUT_DIR}')
