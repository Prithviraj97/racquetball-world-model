# Blender simulation (layer L3)

Blender is only an image/depth generator. It runs with its own Python; `rwm` never imports it.
Trajectories come from the rwm closed-form solver (the .blend's own rigid-body sim is switched off).

Windows, Blender 5.2, CPU only (from the repo root, conda env active for steps 1 and 3):

    python scripts/make_sim_shots.py --out sim_out/shots.json --court 6.10 12.19 6.10 --after-first 4
    "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P sim/blender/render_court.py -- ^
        --blend path\to\racquetball_court.blend --shots sim_out/shots.json --out sim_out/data ^
        --camera-config sim/blender/cameras/zed2i_hd720_paper.json --motion-blur 0.5 --ball-crop 48
    python scripts/sim_experiment.py --data sim_out/data --out sim_out/results

`--court` must match the size the renderer prints as "measured W x L x H" for your .blend.
Useful options: `--res 1920x1080`, `--fx/--fy/--cx/--cy` (from your ZED's SN<serial>.conf; default
fx = 527 px is an approximate HD720 value), `--cam-pos x y z --cam-target x y z`, `--samples`,
`--exposure` (stops, default -3 for this scene), `--motion-blur 0.5`, `--only corner`, `--save-blend`.
`--ball-crop 48` renders ball frames only in a 96 x 96 px box around the ball (about 1 s per frame on CPU
instead of 25-60 s); the calibration frame is always full. Drop it to get full frames.

The ZED 2i is modeled as two ideal pinhole cameras 12 cm apart (no lens distortion, no rolling
shutter, global exposure). Depth is the exact rendered depth of the left camera; ZED-style depth noise
is added in `sim_experiment.py` with an assumed disparity noise of 0.25 px.
