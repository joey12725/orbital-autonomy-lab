# The missing receipt · Cinematic replay

[Orbital Autonomy Lab](../../README.md) · [Camera and message timeline](window.json) · [Presentation plan](../../docs/presentation.md) · [Renderer](render.py)

A standalone, silent 60-second **illustration** of an orbital handoff. The camera follows original 3D spacecraft geometry above a textured Earth. A close shot shows a bus, radiator fins, cell wings and optical heads. A wide shot represents the same bodies as readable markers. It uses synthetic circular orbit segments with a common moving reference frame. The viewer can see information which has not reached the other spacecraft. Link animation and shot times are symbolic. The script is distinct from the two-hour acceptance test and provides no evidence of actual message delay or mission success.

## Where this fits

Cinematic export is one of the [four views](../../docs/presentation.md#one-recording-four-views). Today [window.json](window.json) supplies both the incident and the shot directions. With the integrated engine, the recorded event stream will supply the incident and a separate shot list will select cameras, overlays and time mapping. A changed camera must leave the event digest intact. Changing whether D receives the job requires a simulation fork.

The film follows only E, D and F. A gold pulse marks the input transfer, a broken red path marks the missing receipt and a later status reply confirms work is running. The after-action audience can see the missing receipt before E has enough evidence to act. Ground never confirms delivery in this cut. For the full synthetic case with deadlines and a stale command, use the [two-hour incident](../../docs/lost-receipt.md).

## Render only when requested

Use Python 3.12, the packages in [requirements.txt](requirements.txt), a desktop OpenGL 3.3 EGL device, Cairo, pkg-config, fonts for Liberation Sans and monospace, and FFmpeg with libx264. The first run fetches the two Earth maps into a local cache and checks their hashes. Supply an existing cache with `--textures DIRECTORY` for an offline run. No simulator or model process is required. From this directory with uv installed, try

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt render.py --start 19 --end 23 --width 1600 receipt.mp4
uv run --no-project --python 3.12 --with-requirements requirements.txt render.py --width 3840 full.mp4
```

Use a new output filename each time. Pick a different EGL adapter with `--device`, or disable multisampling with `--samples 0` if the driver lacks 4× support. The renderer derives a 2:1 frame from the width. `--start` and `--end` select a half-open range of presentation seconds. Existing local exports in `output/` are intentionally excluded from Git.

The JSON holds a synthetic ephemeris, along-track offsets in km, shot starts, camera offsets, vertical fields of view, link symbols and caption cues. Camera offsets are metres for close views and km for wide views. Positive local axes are along track, orbit normal and radial outward. Orbit and lighting here are for art direction. Solar aspect, shadows, attitude and actuator motion have not been validated. The current player supports this circular three-node example only. Production replay should read recorded states, attitudes and finite burn boundaries from the Rust event export. It should never choose a trajectory or invent a successful action.

**Render time and clip length.** The film lasts 60 seconds. The separate wall-time target is about one minute to export a selected incident. On 14 December 2026 at 24 fps, 1,440 frames with cached textures took 14.88 s at 1920 × 960 and 50.26 s at 3840 × 1920 on the Ryzen 9 7900X integrated Radeon via EGL and CPU video encoding. Timings include graphics initialization, map loading, frame generation and encoding. They exclude dependency installation and first download. One run per size, no guaranteed render deadline.

**Credits.** Earth Day Map and Earth Clouds from [Solar System Scope](https://www.solarsystemscope.com/textures/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The renderer projects and shades the maps, adds atmospheric lighting and combines them with original geometry and annotations. Credit also appears in the clip and MP4 metadata.
