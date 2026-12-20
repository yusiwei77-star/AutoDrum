# 🥁 AutoDrum

🌐 [简体中文](README.md) | English

A free, open-source local **drum transcription** tool that turns drum tracks in full songs into print-ready PDF/PNG sheet music, editable MuseScore/MusicXML projects, and tempo-aligned MIDI.

Everything **runs locally** with **no account required**, no file uploads, no limits on track length or count, and support for downloading audio from web links.

📖 Technical write-up: <https://www.siweiyu.com/posts/drumunet/>

🚀 Online demo: <https://autodrum.siweiyu.com/> (no install required; shared GPU so speed may vary, audio/video uploads only, outputs auto-deleted after 1 hour)

## Example Scores

All 5 scores below are raw AutoDrum outputs with zero manual edits. Click any thumbnail to view the full PDF:

<table>
  <tr>
    <td align="center" valign="top" width="20%">
      <a href="examples/chen-xing.pdf">
        <img src="images/examples/chen-xing.png" width="180" alt="Chen Xing (尘星) drum score"><br>
        <sub><b>尘星</b></sub>
      </a><br>
      <sub>Indie Rock · ♩=78 · 2p</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/stay-with-me.pdf">
        <img src="images/examples/stay-with-me.png" width="180" alt="Mayonaka no Door / Stay With Me drum score"><br>
        <sub><b>真夜中のドア Stay With Me</b></sub>
      </a><br>
      <sub>City Pop · ♩=108 · 3p</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/guang-yin-de-gu-shi.pdf">
        <img src="images/examples/guang-yin-de-gu-shi.png" width="180" alt="Guang Yin de Gu Shi (光阴的故事) drum score"><br>
        <sub><b>光阴的故事</b></sub>
      </a><br>
      <sub>Folk Rock · ♩=69 · 2p</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/man-in-the-mirror.pdf">
        <img src="images/examples/man-in-the-mirror.png" width="180" alt="Man in the Mirror drum score"><br>
        <sub><b>Man in the Mirror</b></sub>
      </a><br>
      <sub>Pop · ♩=100 · 3p</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/the-ghost-thats-haunting-you.pdf">
        <img src="images/examples/the-ghost-thats-haunting-you.png" width="180" alt="The Ghost That's Haunting You drum score"><br>
        <sub><b>The Ghost That's Haunting You</b></sub>
      </a><br>
      <sub>Metal · ♩=140 · 4p</sub>
    </td>
  </tr>
</table>

## What It Supports

| Feature | Supported | Not Supported | Status |
| --- | :---: | --- | :---: |
| Swing, compound meters, tempo changes | ✓ | Time signature changes | ✗ |
| Kick, snare, side stick, high/mid tom, floor tom, open/closed hi-hat, crash, ride | ✓ | Hi-hat pedal, cowbell, shaker | ✗ |
| Flams | ✓ | Ghost notes, accents | ✗ |

## Supported Inputs

- **Audio**: MP3, WAV, FLAC, M4A, AAC, OGG, Opus, AIFF, WMA, CAF
- **Video**: MP4, MOV, MKV, WebM (audio track only)
- **Links**: Bilibili and YouTube (Web UI)

## Outputs

- **Reading**: PDF, PNG
- **Editing**: MuseScore, MusicXML
- **Arranging**: MIDI
- **Development**: JSON

## Workflow

![Workflow](images/flow_en.png)

## Speed Reference

Measured on a ~4-minute track with default settings and warmed-up models (MusicXML + MIDI output):

| Hardware | Full Song | Drum Track (`--drums-only`) |
| --- | --- | --- |
| NVIDIA RTX 5090 D v2 (CUDA) | ~4.4 s | ~0.9 s |
| NVIDIA RTX 4090 (CUDA) | ~5.3 s | ~1.5 s |
| Apple M4 10-core GPU (MPS) | ~1m 51s | ~10 s |
| Intel Core Ultra 9 285K (24-core CPU) | ~2m 52s | ~13 s |

- Drum separation in AudioPrep accounts for nearly all full-song runtime, while the remaining four stages take only a few seconds across platforms. Use `--drums-only` to skip separation when the input is already an isolated drum stem.
- Rendering PDF/PNG sheets (`--pdf` or **Reading** in the Web UI) adds ~2–3 s for MuseScore 4 engraving; initial startup takes a few extra seconds to load models.

## Installation

1. Install `uv`.

   On macOS / Linux, open **Terminal** and run:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows, open **PowerShell** and run:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Close and reopen your terminal, then install AutoDrum:

   ```bash
   uv tool install --torch-backend=auto "autodrum[all] @ https://github.com/yusiwei77-star/AutoDrum/archive/refs/heads/main.zip"
   ```

   (`--torch-backend=auto` automatically installs CUDA-enabled PyTorch on NVIDIA GPUs and selects the matching build on macOS/CPU.)

3. Download the transcription model weights and portable MuseScore 4:

   ```bash
   autodrum --setup
   ```

Once installed, you can run `autodrum-web` and `autodrum` below.

## Usage

### Web UI (Recommended)

```bash
autodrum-web
```

![AutoDrum Web UI](images/web_en.png)

### Command Line

```bash
autodrum song.mp3
```

Results are saved to the `autodrum_output` folder by default, including MusicXML and MIDI. Common options:

| Option | Description |
| --- | --- |
| `-o <dir>` | Save outputs to the specified folder |
| `--pdf` | Also generate PDF, PNG, and a MuseScore project |
| `--drums-only` | Input is already an isolated drum track |
| `--offline` | Run without network access (models must already be downloaded) |

Run `autodrum --help` for all options.

PDF, PNG, and MuseScore files require MuseScore 4, which will be downloaded automatically if not found locally.

## Revising Scores

If an automatic transcription has minor errors or you want to refine the layout, click **Revise score** on a completed job in `autodrum-web` to open the built-in score editor with live MuseScore re-engraving:

![AutoDrum Score Revision Editor](images/revise_en.png)

- **Playback & navigation**: Switch between **Full mix** and **Drums** at `0.5× / 0.75× / 1×` speed. Playback highlights the current beat and active drums in real time; **double-click anywhere on the score** to start playing from that beat, and use zoom controls or **Overview** to inspect the full page layout.
- **Note editing**: Switch between `16th / Triplet / 32nd` grids, click a beat or **box-select / `Shift + click` / `Shift + ← / →`** to select multiple hits and nudge their timing along the grid to fix alignment, and use the top drum strip to toggle drums, **Flam**, or **Clear**. Edits re-engrave automatically with full **Undo / Redo** support.
  - Shortcuts: `Space` play/pause, `← / →` (or `,` / `.`) step by grid, `Ctrl/Cmd + ← / →` jump between hits, `Shift + click` multi-select hits, `Shift + ← / →` range-select hits, `Alt/Option + ← / →` nudge hits along the grid, `1–9 / 0` toggle drums, `F` flam, `Delete` clear, `Ctrl/Cmd + Z` undo.
- **Layout & header**: Click the dashed boxes at the top of page 1 to edit the **title and byline**. Edit the **dashed number box on the right of any line** to change how many bars appear on that line (`Enter` updates only that line while keeping subsequent breaks; `Shift + Enter` reflows following lines to 4 bars per line), or click **Auto breaks** to restore automatic line breaks.
- **Re-export**: Click **Export** in the top-right corner and choose any combination of **Reading** (PDF / PNG), **Editing** (MuseScore / MusicXML), **Arranging** (MIDI), or **Development** (JSON) to generate your updated local files.

If you would like to help improve AutoDrum's recognition models, you can also opt in to upload a contribution package when exporting—see [How to Contribute](#how-to-contribute) below.

## How to Contribute

Besides opening issues or pull requests, you can also share **manually corrected drum transcriptions** when exporting from the score editor to help make AutoDrum's recognition models more accurate:

After revising a score in the editor, click **Export** in the top-right corner, check **Also upload contribution to improve AutoDrum (online)** (and optionally **I confirm all bars have been reviewed and corrected**), optionally enter a **name or GitHub handle** for credit, then click **Export** to save your local files and upload the contribution package in one step.

<img src="images/export_en.png" width="480" alt="AutoDrum Export and Contribute Dialog">

Notes:

- Uploaded packages contain **only the isolated drum track audio and revised notation data**, sent directly to AutoDrum's private storage **solely for model improvement**. Original songs and personal data are never redistributed—only trained model weights are released publicly. Leaving the upload checkbox unchecked keeps everything 100% local.
- If you provide a **name or GitHub handle** (optional; leave blank to stay anonymous), once your corrected transcription is verified and used in model training, you will be credited in the project's **transcription contributor acknowledgments and release notes** for that release.

## License

MIT
